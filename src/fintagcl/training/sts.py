"""STS adapter training with weighted multi-positive InfoNCE and GradCache.

The module imports its Python dependencies explicitly. Shared experiment state
(configuration values and artifacts produced by earlier stages) is supplied by
``fintagcl.runtime.run_stage``. Importing this module performs no computation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from IPython.display import display
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from ..runtime import free_gpu_pools, log_train

_FINTAGCL_IMPORT_NAMES = ("np", "pd", "torch", "F", "display", "tqdm", "get_linear_schedule_with_warmup", "free_gpu_pools", "log_train")


def prepare_stage() -> None:
    global STS_ALPHA, STS_ANCHORS_PER_BATCH, STS_DROPOUT, STS_EPOCHS, STS_EVAL_EVERY_STEPS, STS_LR, STS_MAX_BATCH_DOCS, STS_MAX_STEPS, STS_MICRO_BATCH_DOCS, STS_RANK, STS_TEMPERATURE, STS_VALIDATION_MAX_BATCHES, STS_WARMUP_RATIO, _get_sts_rng_state, _set_sts_rng_state, evaluate_lora_sts, make_sts_batches, sts_allowed_negative_mask, sts_directed_neighbor_mask, sts_gradcache_backward, sts_in_batch_negative_ids, sts_multi_positive_infonce, sts_relation_metrics, train_lora_sts
    # STS training configuration.
    STS_RANK = 32
    STS_ALPHA = 32
    STS_DROPOUT = 0.05
    STS_LR = 5e-5
    STS_ANCHORS_PER_BATCH = 4
    STS_MAX_BATCH_DOCS = 24
    STS_MICRO_BATCH_DOCS = 4
    STS_EPOCHS = 1
    STS_MAX_STEPS = 25_000
    STS_TEMPERATURE = 0.05
    STS_WARMUP_RATIO = 0.05
    STS_EVAL_EVERY_STEPS = 500
    STS_VALIDATION_MAX_BATCHES = 128


    def make_sts_batches(
        groups: dict,
        anchors_per_batch: int,
        max_batch_docs: int,
        rng: np.random.Generator,
        shuffle: bool = True,
    ):
        anchor_ids = np.asarray(sorted(groups.keys()), dtype=np.int64)
        if shuffle:
            anchor_ids = rng.permutation(anchor_ids)

        batches = []
        for start in range(0, len(anchor_ids) - anchors_per_batch + 1, anchors_per_batch):
            batch_anchors = [int(value) for value in anchor_ids[start:start + anchors_per_batch]]
            positive_ids = [groups[anchor]["positive_ids"] for anchor in batch_anchors]
            positive_weights = [groups[anchor]["weights"] for anchor in batch_anchors]

            candidate_ids, seen = [], set()

            for doc_id in batch_anchors:
                if doc_id not in seen:
                    seen.add(doc_id)
                    candidate_ids.append(doc_id)

            for positives in positive_ids:
                for doc_id in positives:
                    doc_id = int(doc_id)
                    if doc_id not in seen:
                        seen.add(doc_id)
                        candidate_ids.append(doc_id)

            if len(candidate_ids) > max_batch_docs:
                raise RuntimeError(
                    f"STS batch has {len(candidate_ids)} docs; "
                    f"max_batch_docs={max_batch_docs}."
                )

            batches.append({
                "anchor_ids": batch_anchors,
                "positive_ids": positive_ids,
                "positive_weights": positive_weights,
                "candidate_ids": candidate_ids,
            })

        if not batches:
            raise RuntimeError(
                "No STS batches were created; inspect positive thresholds and batch settings."
            )

        return batches


    def sts_directed_neighbor_mask(
        anchor_id: int,
        candidate_ids: np.ndarray,
    ) -> np.ndarray:
        """True when candidate is in anchor->candidate OR candidate->anchor directed top-K."""
        candidate_ids = np.asarray(candidate_ids, dtype=np.int64)

        outgoing = np.asarray(knn_ids[int(anchor_id)], dtype=np.int64)
        outgoing = outgoing[outgoing >= 0]

        is_outgoing = np.isin(candidate_ids, outgoing)

        reverse_rows = np.asarray(knn_ids[candidate_ids], dtype=np.int64)
        is_incoming = np.any(reverse_rows == int(anchor_id), axis=1)

        return is_outgoing | is_incoming


    def sts_allowed_negative_mask(
        anchor_ids,
        candidate_ids,
        positive_ids,
    ) -> np.ndarray:
        anchor_ids = np.asarray(anchor_ids, dtype=np.int64)
        candidate_ids = np.asarray(candidate_ids, dtype=np.int64)

        allowed = np.ones((len(anchor_ids), len(candidate_ids)), dtype=bool)

        for row, anchor_id in enumerate(anchor_ids):
            allowed[row] &= ~sts_directed_neighbor_mask(
                int(anchor_id), candidate_ids
            )
            allowed[row, candidate_ids == int(anchor_id)] = False
            allowed[row, np.isin(
                candidate_ids,
                np.asarray(positive_ids[row], dtype=np.int64),
            )] = True

        return allowed


    def sts_multi_positive_infonce(
        embeddings: torch.Tensor,
        anchor_ids,
        candidate_ids,
        positive_ids,
        positive_weights,
    ) -> torch.Tensor:
        candidate_to_row = {
            int(doc_id): row
            for row, doc_id in enumerate(candidate_ids)
        }

        anchor_rows = torch.as_tensor(
            [candidate_to_row[int(doc_id)] for doc_id in anchor_ids],
            dtype=torch.long,
            device=embeddings.device,
        )

        logits = (embeddings[anchor_rows] @ embeddings.T) / STS_TEMPERATURE

        allowed = torch.as_tensor(
            sts_allowed_negative_mask(
                anchor_ids,
                candidate_ids,
                positive_ids,
            ),
            dtype=torch.bool,
            device=embeddings.device,
        )

        anchor_losses = []

        for row, (anchor_id, positives, weights) in enumerate(
            zip(anchor_ids, positive_ids, positive_weights)
        ):
            positive_rows = [
                candidate_to_row[int(doc_id)]
                for doc_id in positives
            ]

            negative_count = int(allowed[row].sum().item()) - len(positive_rows)

            if negative_count < 1:
                raise RuntimeError(
                    f"STS anchor {anchor_id} has no eligible in-batch negatives; "
                    "increase batch diversity or review graph density."
                )

            row_logits = logits[row].masked_fill(
                ~allowed[row],
                torch.finfo(logits.dtype).min,
            )

            log_probabilities = F.log_softmax(row_logits, dim=0)

            weights_tensor = torch.as_tensor(
                weights,
                dtype=torch.float32,
                device=embeddings.device,
            )
            weights_tensor = weights_tensor / weights_tensor.sum().clamp_min(1e-8)

            positive_rows_tensor = torch.as_tensor(
                positive_rows,
                dtype=torch.long,
                device=embeddings.device,
            )

            anchor_losses.append(
                -(weights_tensor * log_probabilities[positive_rows_tensor]).sum()
            )

        return torch.stack(anchor_losses).mean()


    def sts_in_batch_negative_ids(
        anchor_id,
        own_positive_ids,
        candidate_ids,
    ):
        forbidden = set(int(value) for value in own_positive_ids)
        forbidden.add(int(anchor_id))

        neighbor_mask = sts_directed_neighbor_mask(anchor_id, candidate_ids)

        return [
            int(doc_id)
            for doc_id, is_neighbor in zip(candidate_ids, neighbor_mask)
            if not is_neighbor and int(doc_id) not in forbidden
        ]


    def sts_relation_metrics(
        embeddings,
        candidate_ids,
        anchor_ids,
        positive_ids,
        positive_weights,
    ):
        candidate_to_row = {
            int(doc_id): row
            for row, doc_id in enumerate(candidate_ids)
        }

        metric_rows = {
            "positive_cosine": [],
            "negative_cosine": [],
            "hard_negative_cosine": [],
            "positive_negative_gap": [],
            "positive_hard_negative_gap": [],
            "pairwise_accuracy": [],
            "positive_beats_hard_negative": [],
            "in_batch_negative_count": [],
        }

        for anchor_id, positives, weights in zip(
            anchor_ids,
            positive_ids,
            positive_weights,
        ):
            anchor_row = candidate_to_row[int(anchor_id)]

            negative_ids = sts_in_batch_negative_ids(
                anchor_id,
                positives,
                candidate_ids,
            )

            if not negative_ids:
                raise RuntimeError(
                    f"STS anchor {anchor_id} has no eligible in-batch negatives."
                )

            positive_rows = torch.as_tensor(
                [candidate_to_row[int(doc_id)] for doc_id in positives],
                dtype=torch.long,
                device=embeddings.device,
            )

            negative_rows = torch.as_tensor(
                [candidate_to_row[int(doc_id)] for doc_id in negative_ids],
                dtype=torch.long,
                device=embeddings.device,
            )

            weights_tensor = torch.as_tensor(
                weights,
                dtype=torch.float32,
                device=embeddings.device,
            )
            weights_tensor = weights_tensor / weights_tensor.sum().clamp_min(1e-8)

            positive_scores = embeddings[anchor_row] @ embeddings[positive_rows].T
            negative_scores = embeddings[anchor_row] @ embeddings[negative_rows].T

            weighted_positive = (weights_tensor * positive_scores).sum()
            mean_negative = negative_scores.mean()
            hardest_negative = negative_scores.max()

            pairwise_per_positive = (
                positive_scores[:, None] > negative_scores[None, :]
            ).float().mean(dim=1)

            pairwise_accuracy = (
                weights_tensor * pairwise_per_positive
            ).sum()

            metric_rows["positive_cosine"].append(
                float(weighted_positive.item())
            )
            metric_rows["negative_cosine"].append(
                float(mean_negative.item())
            )
            metric_rows["hard_negative_cosine"].append(
                float(hardest_negative.item())
            )
            metric_rows["positive_negative_gap"].append(
                float((weighted_positive - mean_negative).item())
            )
            metric_rows["positive_hard_negative_gap"].append(
                float((weighted_positive - hardest_negative).item())
            )
            metric_rows["pairwise_accuracy"].append(
                float(pairwise_accuracy.item())
            )
            metric_rows["positive_beats_hard_negative"].append(
                float((weighted_positive > hardest_negative).float().item())
            )
            metric_rows["in_batch_negative_count"].append(
                float(len(negative_ids))
            )

        return {
            name: float(np.mean(values))
            for name, values in metric_rows.items()
        }


    # ---------------------------------------------------------------------
    # GradCache
    # ---------------------------------------------------------------------

    def _get_sts_rng_state(device):
        return (
            torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        )


    def _set_sts_rng_state(state, device):
        cpu_state, cuda_state = state

        torch.set_rng_state(cpu_state)

        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)


    def sts_gradcache_backward(
        model,
        candidate_texts,
        anchor_ids,
        candidate_ids,
        positive_ids,
        positive_weights,
        micro_batch_docs: int = 4,
    ) -> float:
        """
        GradCache for multi-positive InfoNCE.

        1. Computes embeddings without retaining encoder computation graphs.
        2. Calculates the complete contrastive loss and embedding gradients.
        3. Recomputes embeddings in micro-batches.
        4. Propagates embedding gradients through the encoder.

        Reproduces dropout RNG states during gradient recomputation.
        """
        if micro_batch_docs < 1:
            raise ValueError("micro_batch_docs must be >= 1.")

        device = next(model.parameters()).device

        chunks = []
        rng_states = []
        chunk_ranges = []

        # 1. Initial forward: encode all candidates without gradients.
        with torch.no_grad():
            for start in range(0, len(candidate_texts), micro_batch_docs):
                end = min(start + micro_batch_docs, len(candidate_texts))

                rng_states.append(_get_sts_rng_state(device))

                chunk_embeddings = encode_texts(
                    model,
                    candidate_texts[start:end],
                    TRAIN_MAX_LENGTH,
                )

                chunks.append(chunk_embeddings)
                chunk_ranges.append((start, end))

        rng_after_forward = _get_sts_rng_state(device)

        # 2. Full-batch InfoNCE and gradients with respect to embeddings.
        embeddings = torch.cat(chunks, dim=0).detach().requires_grad_(True)
        del chunks

        loss = sts_multi_positive_infonce(
            embeddings,
            anchor_ids,
            candidate_ids,
            positive_ids,
            positive_weights,
        )

        loss_value = float(loss.detach().item())

        loss.backward()

        embedding_grads = embeddings.grad.detach()

        del embeddings, loss

        # 3. Recompute chunks and propagate their embedding gradients.
        try:
            for (start, end), rng_state in zip(chunk_ranges, rng_states):
                _set_sts_rng_state(rng_state, device)

                chunk_embeddings = encode_texts(
                    model,
                    candidate_texts[start:end],
                    TRAIN_MAX_LENGTH,
                )

                torch.autograd.backward(
                    chunk_embeddings,
                    grad_tensors=embedding_grads[start:end],
                )

                del chunk_embeddings

        finally:
            # Restore the RNG state after the original forward pass.
            _set_sts_rng_state(rng_after_forward, device)

        del embedding_grads

        return loss_value


    # ---------------------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------------------

    @torch.inference_mode()
    def evaluate_lora_sts(model, validation_batches) -> dict:
        model.eval()

        current_metrics, baseline_metrics, metric_weights = {}, {}, {}

        for batch in validation_batches[:STS_VALIDATION_MAX_BATCHES]:
            candidate_ids = batch["candidate_ids"]

            candidate_texts = [
                CORPUS_FULL_DOCS[int(doc_id)]
                for doc_id in candidate_ids
            ]

            current_embeddings = encode_texts(
                model,
                candidate_texts,
                TRAIN_MAX_LENGTH,
            )

            baseline_array = np.asarray(
                raw_dapt_embeddings[candidate_ids],
                dtype=np.float32,
            )

            baseline_embeddings = torch.as_tensor(
                baseline_array,
                dtype=torch.float32,
                device=current_embeddings.device,
            )

            baseline_embeddings = F.normalize(
                baseline_embeddings,
                p=2,
                dim=1,
            )

            current_loss = sts_multi_positive_infonce(
                current_embeddings,
                batch["anchor_ids"],
                candidate_ids,
                batch["positive_ids"],
                batch["positive_weights"],
            )

            baseline_loss = sts_multi_positive_infonce(
                baseline_embeddings,
                batch["anchor_ids"],
                candidate_ids,
                batch["positive_ids"],
                batch["positive_weights"],
            )

            current_batch_metrics = sts_relation_metrics(
                current_embeddings,
                candidate_ids,
                batch["anchor_ids"],
                batch["positive_ids"],
                batch["positive_weights"],
            )

            baseline_batch_metrics = sts_relation_metrics(
                baseline_embeddings,
                candidate_ids,
                batch["anchor_ids"],
                batch["positive_ids"],
                batch["positive_weights"],
            )

            current_batch_metrics["val_loss"] = float(current_loss.item())
            baseline_batch_metrics["val_loss"] = float(baseline_loss.item())

            retention = float(
                (current_embeddings * baseline_embeddings)
                .sum(dim=1)
                .mean()
                .item()
            )

            current_batch_metrics["dapt_retention_cosine"] = retention
            current_batch_metrics["embedding_drift"] = 1.0 - retention

            batch_weight = len(batch["anchor_ids"])

            for key, value in current_batch_metrics.items():
                name = f"fintagcl_{key}"
                current_metrics.setdefault(name, []).append(value)
                metric_weights.setdefault(name, []).append(batch_weight)

            for key, value in baseline_batch_metrics.items():
                name = f"dapt_{key}"
                baseline_metrics.setdefault(name, []).append(value)
                metric_weights.setdefault(name, []).append(batch_weight)

            del current_embeddings, baseline_embeddings, baseline_array

        if not current_metrics:
            raise RuntimeError("STS validation produced no batches.")

        result = {
            name: float(
                np.average(
                    values,
                    weights=np.asarray(metric_weights[name], dtype=np.float64),
                )
            )
            for name, values in {**current_metrics, **baseline_metrics}.items()
        }

        for metric_name in (
            "val_loss",
            "positive_cosine",
            "negative_cosine",
            "hard_negative_cosine",
            "positive_negative_gap",
            "positive_hard_negative_gap",
            "pairwise_accuracy",
            "positive_beats_hard_negative",
        ):
            result[f"delta_{metric_name}"] = (
                result[f"fintagcl_{metric_name}"]
                - result[f"dapt_{metric_name}"]
            )

        result["primary_score"] = -result["fintagcl_val_loss"]
        result["valid_sts_loss"] = result["fintagcl_val_loss"]

        return result


    # ---------------------------------------------------------------------
    # Training
    # ---------------------------------------------------------------------

    def train_lora_sts() -> dict:
        adapter_name = "lora_sts"

        checkpoint_dir = CHECKPOINTS_DIR / adapter_name
        adapter_dir = ADAPTERS_DIR / adapter_name

        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        adapter_dir.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(
            SEED + sum(ord(char) for char in adapter_name)
        )

        log_train(
            adapter_name,
            f"start | epochs={STS_EPOCHS} | "
            f"learning_rate={STS_LR:.2e} | "
            f"context={TRAIN_MAX_LENGTH} | "
            f"micro_batch_docs={STS_MICRO_BATCH_DOCS}",
        )

        train_batches_probe = make_sts_batches(
            train_sts_groups,
            STS_ANCHORS_PER_BATCH,
            STS_MAX_BATCH_DOCS,
            rng,
            shuffle=True,
        )

        validation_batches = make_sts_batches(
            valid_sts_groups,
            STS_ANCHORS_PER_BATCH,
            STS_MAX_BATCH_DOCS,
            np.random.default_rng(SEED + 901),
            shuffle=True,
        )

        steps_per_epoch = len(train_batches_probe)

        total_steps = steps_per_epoch * STS_EPOCHS

        if STS_MAX_STEPS is not None:
            total_steps = min(total_steps, STS_MAX_STEPS)

        log_train(
            adapter_name,
            f"data ready | "
            f"train_anchors={len(train_sts_groups):,} | "
            f"valid_anchors={len(valid_sts_groups):,} | "
            f"steps_per_epoch={steps_per_epoch:,} | "
            f"context={TRAIN_MAX_LENGTH} | "
            f"micro_batch_docs={STS_MICRO_BATCH_DOCS} | "
            f"random_negatives=False",
        )

        model = create_lora_model(
            STS_RANK,
            STS_ALPHA,
            STS_DROPOUT,
        )

        trainable = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ]

        optimizer = torch.optim.AdamW(
            trainable,
            lr=STS_LR,
            weight_decay=WEIGHT_DECAY,
        )

        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * STS_WARMUP_RATIO),
            num_training_steps=total_steps,
        )

        history = []

        initial_metrics = evaluate_lora_sts(
            model,
            validation_batches,
        )

        history.append({
            "step": 0,
            "loss": np.nan,
            **initial_metrics,
        })

        best_score = initial_metrics["primary_score"]
        best_metrics = initial_metrics.copy()

        model.save_pretrained(
            checkpoint_dir,
            safe_serialization=True,
        )

        table = display(
            pd.DataFrame(history),
            display_id=True,
        )

        global_step = 0
        stop_training = False

        for epoch in range(STS_EPOCHS):
            model.train()
            loss_window = []

            epoch_batches = make_sts_batches(
                train_sts_groups,
                STS_ANCHORS_PER_BATCH,
                STS_MAX_BATCH_DOCS,
                rng,
                shuffle=True,
            )

            for batch in tqdm(
                epoch_batches,
                desc=f"[TRAIN][lora_sts] epoch {epoch + 1}/{STS_EPOCHS}",
            ):
                optimizer.zero_grad(set_to_none=True)

                candidate_ids = batch["candidate_ids"]

                candidate_texts = [
                    CORPUS_FULL_DOCS[int(doc_id)]
                    for doc_id in candidate_ids
                ]

                # GradCache: full logical batch, smaller encoder micro-batches.
                loss_value = sts_gradcache_backward(
                    model=model,
                    candidate_texts=candidate_texts,
                    anchor_ids=batch["anchor_ids"],
                    candidate_ids=candidate_ids,
                    positive_ids=batch["positive_ids"],
                    positive_weights=batch["positive_weights"],
                    micro_batch_docs=STS_MICRO_BATCH_DOCS,
                )

                torch.nn.utils.clip_grad_norm_(
                    trainable,
                    GRAD_CLIP_NORM,
                )

                optimizer.step()
                scheduler.step()

                global_step += 1
                loss_window.append(loss_value)

                if global_step % STS_EVAL_EVERY_STEPS == 0:
                    metrics = evaluate_lora_sts(
                        model,
                        validation_batches,
                    )

                    history.append({
                        "step": global_step,
                        "loss": float(np.mean(loss_window)),
                        **metrics,
                    })

                    loss_window.clear()

                    table.update(pd.DataFrame(history))

                    if metrics["primary_score"] > best_score:
                        best_score = metrics["primary_score"]
                        best_metrics = metrics.copy()

                        model.save_pretrained(
                            checkpoint_dir,
                            safe_serialization=True,
                        )

                    pd.DataFrame(history).to_csv(
                        checkpoint_dir / "train_metrics.csv",
                        index=False,
                    )

                    model.train()

                if STS_MAX_STEPS is not None and global_step >= STS_MAX_STEPS:
                    stop_training = True
                    break

            if stop_training:
                break

        # Final evaluation.
        final_metrics = evaluate_lora_sts(
            model,
            validation_batches,
        )

        history.append({
            "step": global_step,
            "loss": float(np.mean(loss_window)) if loss_window else np.nan,
            **final_metrics,
        })

        if final_metrics["primary_score"] > best_score:
            best_score = final_metrics["primary_score"]
            best_metrics = final_metrics.copy()

            model.save_pretrained(
                checkpoint_dir,
                safe_serialization=True,
            )

        pd.DataFrame(history).to_csv(
            checkpoint_dir / "train_metrics.csv",
            index=False,
        )

        del model, optimizer, scheduler, train_batches_probe

        free_gpu_pools()

        export_best_adapter(
            adapter_name,
            checkpoint_dir,
            adapter_dir,
            "FinTAGCL weighted multi-positive InfoNCE over mutual positives "
            "from the shared 512-token graph, with directed-neighbor masking "
            "and no random negatives. Optimized using GradCache.",
            best_score,
        )

        summary = {
            "adapter": adapter_name,
            **best_metrics,
        }

        log_train(
            adapter_name,
            f"finished | best_validation_score={best_score:.6f}",
        )

        return summary

_FINTAGCL_DEFINED_NAMES = ['STS_ALPHA', 'STS_ANCHORS_PER_BATCH', 'STS_DROPOUT', 'STS_EPOCHS', 'STS_EVAL_EVERY_STEPS', 'STS_LR', 'STS_MAX_BATCH_DOCS', 'STS_MAX_STEPS', 'STS_MICRO_BATCH_DOCS', 'STS_RANK', 'STS_TEMPERATURE', 'STS_VALIDATION_MAX_BATCHES', 'STS_WARMUP_RATIO', '_get_sts_rng_state', '_set_sts_rng_state', 'evaluate_lora_sts', 'make_sts_batches', 'sts_allowed_negative_mask', 'sts_directed_neighbor_mask', 'sts_gradcache_backward', 'sts_in_batch_negative_ids', 'sts_multi_positive_infonce', 'sts_relation_metrics', 'train_lora_sts']
