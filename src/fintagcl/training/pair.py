"""PairClassification adapter training with boundary-weighted CoSENT and score calibration.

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
from transformers import get_cosine_schedule_with_warmup

from ..runtime import free_gpu_pools, log_train

_FINTAGCL_IMPORT_NAMES = ("np", "pd", "torch", "F", "display", "tqdm", "get_cosine_schedule_with_warmup", "free_gpu_pools", "log_train")


def prepare_stage() -> None:
    global PAIR_ALPHA, PAIR_BATCH_SIZE, PAIR_BOUNDARY_BOOST, PAIR_BOUNDARY_CENTER, PAIR_CAL_WEIGHT_END, PAIR_CAL_WEIGHT_START, PAIR_COSENT_SCALE, PAIR_DROPOUT, PAIR_EPOCHS, PAIR_LR, PAIR_MAX_STEPS, PAIR_MIN_TEACHER_GAP, PAIR_RANK, PAIR_WARMUP_RATIO, evaluate_lora_pair, pair_boundary_cosent_loss, pair_calibrated_cosent_loss, pair_sample_indices, pair_sentence_texts, train_lora_pair
    # PairClassification training configuration.
    PAIR_RANK = 32
    PAIR_ALPHA = 32
    PAIR_DROPOUT = 0.05
    PAIR_LR = 1e-4
    PAIR_BATCH_SIZE = 64
    PAIR_EPOCHS = 1
    PAIR_MAX_STEPS = 15_000
    PAIR_COSENT_SCALE = 20.0
    PAIR_MIN_TEACHER_GAP = 0.005
    PAIR_BOUNDARY_CENTER = 0.60
    PAIR_BOUNDARY_BOOST = 3.0
    PAIR_CAL_WEIGHT_START = 0.30
    PAIR_CAL_WEIGHT_END = 0.05
    PAIR_WARMUP_RATIO = 0.05

    def pair_sample_indices(pair_pool: dict, batch_size: int, rng: np.random.Generator):
        pairs = pair_pool["pairs"]
        if len(pairs) == 0:
            raise RuntimeError("Pair training pool is empty.")
        return rng.choice(len(pairs), size=batch_size, replace=(batch_size > len(pairs)))


    def pair_sentence_texts(sentence_ids):
        return [sent_texts_all[int(sentence_id)] for sentence_id in sentence_ids]


    def pair_boundary_cosent_loss(
        student_scores: torch.Tensor,
        teacher_scores: torch.Tensor,
        scale: float = PAIR_COSENT_SCALE,
        min_gap: float = PAIR_MIN_TEACHER_GAP,
        boundary_center: float = PAIR_BOUNDARY_CENTER,
        boundary_boost: float = PAIR_BOUNDARY_BOOST,
    ) -> torch.Tensor:
        s = student_scores.float()
        t = teacher_scores.to(s.device, dtype=torch.float32)
        valid = (t[:, None] - t[None, :]) > min_gap
        if not bool(valid.any()):
            return torch.zeros((), dtype=torch.float32, device=s.device)

        # Emphasize ranking accuracy near/above the precision-recall boundary without shifting overall loss scale
        raw_w = 1.0 + boundary_boost * torch.sigmoid((t[:, None] - boundary_center) / 0.10)
        mean_w = raw_w.masked_fill(~valid, 0.0).sum() / valid.float().sum().clamp_min(1.0)
        norm_w = raw_w / mean_w.clamp_min(1e-8)

        logits = scale * (s[None, :] - s[:, None]) + torch.log(norm_w.clamp_min(1e-8))
        logits = logits.masked_fill(~valid, -1e9)
        return F.softplus(torch.logsumexp(logits.reshape(-1), dim=0))


    def pair_calibrated_cosent_loss(
        left_embeddings,
        right_embeddings,
        teacher_scores,
        calibration_weight: float,
    ):
        student_scores = (left_embeddings * right_embeddings).sum(dim=1)
        rank_loss = pair_boundary_cosent_loss(
            student_scores,
            teacher_scores,
            scale=PAIR_COSENT_SCALE,
            min_gap=PAIR_MIN_TEACHER_GAP,
        )
        calibration_loss = F.smooth_l1_loss(
            student_scores,
            teacher_scores.to(student_scores.device, dtype=torch.float32),
            beta=0.05,
        )
        return rank_loss + calibration_weight * calibration_loss


    @torch.inference_mode()
    def evaluate_lora_pair(model) -> dict:
        model.eval()
        rng_eval = np.random.default_rng(SEED + 99)
        spearman, pearson, _ = evaluate_similarity_pool(
            model,
            valid_nat_sent_pool,
            pair_sentence_texts,
            SENT_MAX_LENGTH,
            EVAL_COSENT_PAIRS,
            rng_eval,
        )
        return {
            "primary_score": 0.5 * (spearman + pearson),
            "valid_sent_spearman": spearman,
            "valid_sent_pearson": pearson,
        }


    def train_lora_pair() -> dict:
        adapter_name = "lora_pair"
        checkpoint_dir = CHECKPOINTS_DIR / adapter_name
        adapter_dir = ADAPTERS_DIR / adapter_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        adapter_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(SEED + sum(ord(char) for char in adapter_name))
        log_train(adapter_name, f"start | epochs={PAIR_EPOCHS} | max_steps={PAIR_MAX_STEPS} | lr={PAIR_LR:.2e} | batch={PAIR_BATCH_SIZE}")

        model = create_lora_model(PAIR_RANK, PAIR_ALPHA, PAIR_DROPOUT)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=PAIR_LR, weight_decay=WEIGHT_DECAY)
        steps_per_epoch = PAIR_MAX_STEPS
        total_steps = steps_per_epoch * PAIR_EPOCHS
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, int(total_steps * PAIR_WARMUP_RATIO), total_steps
        )

        history = []
        initial_metrics = evaluate_lora_pair(model)
        history.append({"step": 0, "loss": np.nan, **initial_metrics})
        best_score = initial_metrics["primary_score"]
        best_metrics = initial_metrics.copy()
        model.save_pretrained(checkpoint_dir, safe_serialization=True)
        table = display(pd.DataFrame(history), display_id=True)
        global_step = 0

        for epoch in range(PAIR_EPOCHS):
            model.train()
            loss_window = []
            for _ in tqdm(range(steps_per_epoch), desc=f"[TRAIN][lora_pair] epoch {epoch + 1}/{PAIR_EPOCHS}"):
                optimizer.zero_grad(set_to_none=True)
                pair_indices = pair_sample_indices(train_pair_sent_pool, PAIR_BATCH_SIZE, rng)
                pairs = train_pair_sent_pool["pairs"][pair_indices]
                teacher_scores = torch.as_tensor(
                    train_pair_sent_pool["scores"][pair_indices], dtype=torch.float32, device=DEVICE
                )
                unique_sentence_ids = np.unique(pairs.reshape(-1))
                id_to_row = {int(sentence_id): row for row, sentence_id in enumerate(unique_sentence_ids)}
                embeddings = encode_texts(
                    model, pair_sentence_texts(unique_sentence_ids), SENT_MAX_LENGTH
                )
                left = torch.tensor([id_to_row[int(value)] for value in pairs[:, 0]], device=DEVICE)
                right = torch.tensor([id_to_row[int(value)] for value in pairs[:, 1]], device=DEVICE)

                progress = (global_step + 1) / total_steps
                calibration_weight = (
                    PAIR_CAL_WEIGHT_START
                    + progress * (PAIR_CAL_WEIGHT_END - PAIR_CAL_WEIGHT_START)
                )
                loss = pair_calibrated_cosent_loss(
                    embeddings[left], embeddings[right], teacher_scores, calibration_weight
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP_NORM)
                optimizer.step()
                scheduler.step()
                global_step += 1
                loss_window.append(float(loss.detach().item()))

                if global_step % EVAL_EVERY_STEPS == 0:
                    metrics = evaluate_lora_pair(model)
                    history.append({"step": global_step, "loss": float(np.mean(loss_window)), **metrics})
                    loss_window.clear()
                    table.update(pd.DataFrame(history))
                    if metrics["primary_score"] > best_score:
                        best_score = metrics["primary_score"]
                        best_metrics = metrics.copy()
                        model.save_pretrained(checkpoint_dir, safe_serialization=True)
                    pd.DataFrame(history).to_csv(checkpoint_dir / "train_metrics.csv", index=False)
                    model.train()

        final_metrics = evaluate_lora_pair(model)
        history.append({"step": global_step, "loss": float(np.mean(loss_window)) if loss_window else np.nan, **final_metrics})
        if final_metrics["primary_score"] > best_score:
            best_score = final_metrics["primary_score"]
            best_metrics = final_metrics.copy()
            model.save_pretrained(checkpoint_dir, safe_serialization=True)
        pd.DataFrame(history).to_csv(checkpoint_dir / "train_metrics.csv", index=False)
        del model, optimizer, scheduler
        free_gpu_pools()


        export_best_adapter(
            adapter_name,
            checkpoint_dir,
            adapter_dir,
            "Sentence-level teacher-guided PairClassification with boundary-weighted CoSENT ranking and SmoothL1 score calibration.",
            best_score,
        )
        summary = {"adapter": adapter_name, **best_metrics}
        log_train(adapter_name, f"finished | best_validation_score={best_score:.6f}")
        return summary

_FINTAGCL_DEFINED_NAMES = ['PAIR_ALPHA', 'PAIR_BATCH_SIZE', 'PAIR_BOUNDARY_BOOST', 'PAIR_BOUNDARY_CENTER', 'PAIR_CAL_WEIGHT_END', 'PAIR_CAL_WEIGHT_START', 'PAIR_COSENT_SCALE', 'PAIR_DROPOUT', 'PAIR_EPOCHS', 'PAIR_LR', 'PAIR_MAX_STEPS', 'PAIR_MIN_TEACHER_GAP', 'PAIR_RANK', 'PAIR_WARMUP_RATIO', 'evaluate_lora_pair', 'pair_boundary_cosent_loss', 'pair_calibrated_cosent_loss', 'pair_sample_indices', 'pair_sentence_texts', 'train_lora_pair']
