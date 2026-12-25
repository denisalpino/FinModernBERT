"""Hierarchical Clustering adapter training with spherical prototypes, M3 self-distillation, and graph-safe negatives.

The module imports its Python dependencies explicitly. Shared experiment state
(configuration values and artifacts produced by earlier stages) is supplied by
``fintagcl.runtime.run_stage``. Importing this module performs no computation.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from IPython.display import display
from sklearn.metrics import v_measure_score
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

from ..runtime import free_gpu_pools, log_train

_FINTAGCL_IMPORT_NAMES = ("math", "np", "pd", "torch", "F", "display", "v_measure_score", "tqdm", "get_cosine_schedule_with_warmup", "free_gpu_pools", "log_train")


def prepare_stage() -> None:
    global CLUST_ALPHA, CLUST_ANCHOR_CLUSTERS, CLUST_DROPOUT, CLUST_EVAL_EVERY_STEPS, CLUST_LOCAL_CROP_CHARS, CLUST_LR, CLUST_M3_KD_TEMP, CLUST_M3_KD_WEIGHT, CLUST_MAX_STEPS, CLUST_PROTO_TEMP, CLUST_RANK, CLUST_SUPCON_TEMP, CLUST_SUPCON_WEIGHT, CLUST_UNIFORM_T, CLUST_UNIFORM_WEIGHT, CLUST_WARMUP_RATIO, _build_batch_graph_edge_mask, _clust_encode_batched, _clust_gradcache_pass1, _clust_gradcache_pass2, _sample_hard_aware_clusters, _sample_local_passage_views, _set_act_checkpointing, clustering_m3_uniformity_loss, evaluate_lora_clustering, train_lora_clustering
    # Clustering training configuration
    CLUST_RANK = 32
    CLUST_ALPHA = 32
    CLUST_DROPOUT = 0.05
    CLUST_LR = 5e-5
    CLUST_ANCHOR_CLUSTERS = 4
    CLUST_MAX_STEPS = 10_000

    CLUST_PROTO_TEMP = 0.07
    CLUST_SUPCON_TEMP = 0.07
    CLUST_SUPCON_WEIGHT = 0.50

    CLUST_M3_KD_TEMP = 0.07
    CLUST_M3_KD_WEIGHT = 0.35
    CLUST_LOCAL_CROP_CHARS = 1800

    CLUST_UNIFORM_T = 2.0
    CLUST_UNIFORM_WEIGHT = 0.15

    CLUST_WARMUP_RATIO = 0.05
    CLUST_EVAL_EVERY_STEPS = 500


    def _build_batch_graph_edge_mask(
        batch_doc_ids: np.ndarray,
        neighbor_map: dict[int, set[int]],
        device: torch.device,
    ) -> torch.Tensor:
        """Build symmetric (B, B) boolean mask indicating mutual kNN edges between documents in the batch."""
        bsz = len(batch_doc_ids)
        mask_np = np.zeros((bsz, bsz), dtype=bool)
        for i in range(bsz):
            nbrs = neighbor_map.get(int(batch_doc_ids[i]))
            if not nbrs:
                continue
            for j in range(i + 1, bsz):
                if int(batch_doc_ids[j]) in nbrs:
                    mask_np[i, j] = True
                    mask_np[j, i] = True
        return torch.as_tensor(mask_np, dtype=torch.bool, device=device)

    def _sample_hard_aware_clusters(
        eligible_clusters: np.ndarray,
        hard_neg_clusters: dict,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample anchor clusters + TopK-PercPos (sampled) hard-safe neighbor clusters for each batch."""
        n_anchors = min(CLUST_ANCHOR_CLUSTERS, len(eligible_clusters))
        anchors = rng.choice(eligible_clusters, size=n_anchors, replace=False)
        chosen = [int(c) for c in anchors]
        chosen_set = set(chosen)
        per_anchor = max((CLUST_CLUSTERS_PER_BATCH - n_anchors) // max(n_anchors, 1), 0)

        for anchor in anchors:
            pool = [int(c) for c in hard_neg_clusters.get(int(anchor), ()) if int(c) not in chosen_set]
            if pool and per_anchor > 0:
                take = min(per_anchor, len(pool))
                picked = rng.choice(pool, size=take, replace=False)
                for c in picked:
                    chosen.append(int(c))
                    chosen_set.add(int(c))

        if len(chosen) < CLUST_CLUSTERS_PER_BATCH:
            rem = [int(c) for c in eligible_clusters if int(c) not in chosen_set]
            need = CLUST_CLUSTERS_PER_BATCH - len(chosen)
            chosen.extend(int(c) for c in rng.choice(rem, size=need, replace=False))

        return np.asarray(chosen[:CLUST_CLUSTERS_PER_BATCH], dtype=np.int64)


    def _sample_local_passage_views(
        texts: list[str],
        rng: np.random.Generator,
        max_chars: int = CLUST_LOCAL_CROP_CHARS,
    ) -> list[str]:
        """Sample local passage views from long financial documents for M3 multi-granularity Self-KD."""
        views = []
        for text in texts:
            n = len(text)
            if n <= max_chars:
                views.append(text)
            else:
                start = int(rng.integers(0, n - max_chars + 1))
                views.append(text[start:start + max_chars])
        return views




    def clustering_m3_uniformity_loss(
        embeddings: torch.Tensor,
        local_embeddings: torch.Tensor,
        teacher_batch_embs: torch.Tensor,
        fine_labels: torch.Tensor,
        coarse_labels: torch.Tensor,
        in_graph_edge: torch.Tensor,
        proto_fine: torch.Tensor,
        proto_coarse: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        z = F.normalize(embeddings.float(), p=2, dim=1)
        z_local = F.normalize(local_embeddings.detach().float(), p=2, dim=1)
        t_emb = F.normalize(teacher_batch_embs.detach().float(), p=2, dim=1)
        p_fine = F.normalize(proto_fine.float(), p=2, dim=1)
        p_coarse = F.normalize(proto_coarse.float(), p=2, dim=1)

        bsz = z.size(0)
        eye = torch.eye(bsz, dtype=torch.bool, device=z.device)
        sim = z @ z.T
        t_sim = t_emb @ t_emb.T
        t_sim_01 = 0.5 * (t_sim + 1.0)

        # 1. Spherical prototype alignment at both fine and coarse granularities
        loss_proto_fine = F.cross_entropy((z @ p_fine.T) / CLUST_PROTO_TEMP, fine_labels, label_smoothing=0.05)
        loss_proto_coarse = F.cross_entropy((z @ p_coarse.T) / CLUST_PROTO_TEMP, coarse_labels, label_smoothing=0.05)
        loss_proto = 0.5 * (loss_proto_fine + loss_proto_coarse)

        # 2. Hierarchy-aware SupCon + NV-Retriever TopK-PercPos (95%) + Method 2 Mutual kNN Graph Edge Mask
        same_fine = (fine_labels[:, None] == fine_labels[None, :]) & ~eye
        diff_coarse = coarse_labels[:, None] != coarse_labels[None, :]
        not_graph_neighbor = ~in_graph_edge
        pos_counts = same_fine.float().sum(dim=1, keepdim=True).clamp_min(1.0)

        pos_ref_01 = (t_sim_01 * same_fine.float()).sum(dim=1, keepdim=True) / pos_counts
        safe_neg_mask = diff_coarse & not_graph_neighbor & (t_sim_01 < (CLUST_POS_AWARE_PERC * pos_ref_01))
        graph_safe_diff_coarse = diff_coarse & not_graph_neighbor

        has_safe_neg = safe_neg_mask.any(dim=1, keepdim=True)
        has_graph_safe = graph_safe_diff_coarse.any(dim=1, keepdim=True)
        valid_neg = torch.where(
            has_safe_neg,
            safe_neg_mask,
            torch.where(has_graph_safe, graph_safe_diff_coarse, diff_coarse),
        )

        allowed = same_fine | valid_neg
        supcon_logits = (sim / CLUST_SUPCON_TEMP).masked_fill(~allowed, torch.finfo(sim.dtype).min)
        log_prob = (sim / CLUST_SUPCON_TEMP) - torch.logsumexp(supcon_logits, dim=1, keepdim=True)
        loss_supcon = -(log_prob.masked_fill(~same_fine, 0.0).sum(dim=1) / pos_counts.squeeze(1)).mean()

        # 3. M3 Multi-Granularity Self-KD: distill M3 teacher + local passage affinity into long-doc embedding
        m3_target_sim = 0.5 * t_sim + 0.5 * (z_local @ z_local.T)
        target_logits = (m3_target_sim / CLUST_M3_KD_TEMP).masked_fill(eye, torch.finfo(sim.dtype).min)
        student_logits = (sim / CLUST_M3_KD_TEMP).masked_fill(eye, torch.finfo(sim.dtype).min)
        target_probs = F.softmax(target_logits, dim=-1)
        student_log_probs = F.log_softmax(student_logits, dim=-1)
        loss_m3_kd = F.kl_div(student_log_probs, target_probs, reduction="batchmean")

        # 4. Graph-protected & Positive-aware Inter-Cluster Wang & Isola hyperspherical uniformity
        uniform_mask = valid_neg if bool(valid_neg.any()) else (~eye & not_graph_neighbor)
        if not bool(uniform_mask.any()):
            uniform_mask = ~eye
        sq_dist = 2.0 * (1.0 - sim[uniform_mask])
        n_pairs = float(uniform_mask.sum().item())
        loss_uniform = torch.logsumexp(-CLUST_UNIFORM_T * sq_dist, dim=0) - math.log(max(n_pairs, 1.0))

        total_loss = (
            loss_proto
            + CLUST_SUPCON_WEIGHT * loss_supcon
            + CLUST_M3_KD_WEIGHT * loss_m3_kd
            + CLUST_UNIFORM_WEIGHT * loss_uniform
        )
        stats = {
            "intra_fine_cos": float(sim[same_fine].mean().item()) if bool(same_fine.any()) else 0.0,
            "inter_safe_cos": float(sim[valid_neg].mean().item()) if bool(valid_neg.any()) else 0.0,
            "graph_masked_pairs": int((diff_coarse & in_graph_edge).sum().item()),
            "uniform_loss": float(loss_uniform.detach().item()),
        }
        return total_loss, stats


    def _set_act_checkpointing(model, enabled: bool) -> None:
        if enabled:
            if hasattr(model, "activation_checkpointing_enable"):
                model.activation_checkpointing_enable()
            elif hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
        else:
            if hasattr(model, "activation_checkpointing_disable"):
                model.activation_checkpointing_disable()
            elif hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()


    def _clust_encode_batched(
        model,
        texts: list[str],
        max_length: int,
        chunk_size: int = 16,
        use_bf16: bool = True,
    ) -> torch.Tensor:
        """Length-sorted chunked encoding in BF16 for no-grad/evaluation passes."""
        if not texts:
            raise ValueError("texts must not be empty")

        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        emb_all = None

        for start in range(0, len(order), chunk_size):
            orig_indices = order[start : start + chunk_size]
            chunk_texts = [texts[i] for i in orig_indices]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                emb_c = encode_texts(model, chunk_texts, max_length)
            if emb_all is None:
                emb_all = torch.empty((len(texts), emb_c.size(-1)), dtype=torch.float32, device=emb_c.device)
            orig_t = torch.as_tensor(orig_indices, dtype=torch.long, device=emb_c.device)
            emb_all[orig_t] = emb_c.float()
            del emb_c

        return emb_all


    def _clust_gradcache_pass1(
        model,
        texts: list[str],
        max_length: int,
        micro_batch_size: int,
        use_bf16: bool,
    ) -> tuple[torch.Tensor, list]:
        """Pass 1 (no_grad): collect dense embeddings from length-sorted micro-batches and save RNG state."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        emb_all = None
        chunks_meta = []

        for start in range(0, len(order), micro_batch_size):
            orig_indices = order[start : start + micro_batch_size]
            chunk_texts = [texts[i] for i in orig_indices]
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state()

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                emb_c = encode_texts(model, chunk_texts, max_length)

            if emb_all is None:
                emb_all = torch.empty((len(texts), emb_c.size(-1)), dtype=torch.float32, device=emb_c.device)

            orig_t = torch.as_tensor(orig_indices, dtype=torch.long, device=emb_c.device)
            emb_all[orig_t] = emb_c.float()
            chunks_meta.append((orig_t, chunk_texts, cpu_rng, cuda_rng))
            del emb_c

        return emb_all, chunks_meta


    def _clust_gradcache_pass2(
        model,
        chunks_meta: list,
        max_length: int,
        grad_embeddings: torch.Tensor,
        use_bf16: bool,
    ) -> None:
        """Pass 2 (autograd): run backward one micro-batch at a time."""
        saved_cpu_rng = torch.get_rng_state()
        saved_cuda_rng = torch.cuda.get_rng_state()

        try:
            for orig_t, chunk_texts, cpu_rng, cuda_rng in chunks_meta:
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(cuda_rng)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    emb_c = encode_texts(model, chunk_texts, max_length)

                surrogate = (emb_c.float() * grad_embeddings[orig_t]).sum()
                surrogate.backward()
                del emb_c, surrogate
        finally:
            torch.set_rng_state(saved_cpu_rng)
            torch.cuda.set_rng_state(saved_cuda_rng)


    @torch.inference_mode()
    def evaluate_lora_clustering(model, valid_cluster_data: dict) -> dict:
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        _set_act_checkpointing(model, False)
        model.eval()

        doc_ids = valid_cluster_data["doc_ids"]
        texts = [CORPUS_FULL_DOCS[int(did)] for did in doc_ids]
        eval_chunk = 16 if TRAIN_MAX_LENGTH <= 1024 else 8
        embs = _clust_encode_batched(model, texts, TRAIN_MAX_LENGTH, chunk_size=eval_chunk, use_bf16=use_bf16)
        embs_np = F.normalize(embs, p=2, dim=1).cpu().numpy()
        del embs

        fine_true = valid_cluster_data["fine_labels"]
        coarse_true = valid_cluster_data["coarse_labels"]
        k_fine = int(valid_cluster_data["fine_centers"].shape[0])
        k_coarse = int(valid_cluster_data["coarse_centers"].shape[0])

        fine_pred, _ = _fit_spherical_kmeans(embs_np, n_clusters=k_fine, seed=SEED + 303, n_init=5, max_iter=300)
        coarse_pred, _ = _fit_spherical_kmeans(embs_np, n_clusters=k_coarse, seed=SEED + 404, n_init=5, max_iter=300)

        v_fine = float(v_measure_score(fine_true, fine_pred))
        v_coarse = float(v_measure_score(coarse_true, coarse_pred))

        sim_mat = embs_np @ embs_np.T
        same_fine = fine_true[:, None] == fine_true[None, :]
        np.fill_diagonal(same_fine, False)
        diff_coarse = coarse_true[:, None] != coarse_true[None, :]
        intra_cos = float(sim_mat[same_fine].mean()) if np.any(same_fine) else 0.0
        inter_cos = float(sim_mat[diff_coarse].mean()) if np.any(diff_coarse) else 0.0

        if np.any(diff_coarse):
            sq_dist = 2.0 * (1.0 - sim_mat[diff_coarse])
            scaled = -CLUST_UNIFORM_T * sq_dist
            max_val = float(np.max(scaled))
            valid_uniformity = float(max_val + np.log(np.mean(np.exp(scaled - max_val))))
        else:
            valid_uniformity = 0.0

        base_embs = np.asarray(raw_dapt_embeddings[doc_ids], dtype=np.float32)
        base_embs = base_embs / np.maximum(np.linalg.norm(base_embs, axis=1, keepdims=True), 1e-12)
        dapt_retention = float(np.sum(embs_np * base_embs, axis=1).mean())

        primary = 0.5 * (v_fine + v_coarse)
        return {
            "primary_score": primary,
            "valid_v_measure_mean": primary,
            "valid_v_measure_fine": v_fine,
            "valid_v_measure_coarse": v_coarse,
            "valid_cluster_gap": intra_cos - inter_cos,
            "valid_uniformity": valid_uniformity,
            "dapt_retention_cosine": dapt_retention,
        }


    def train_lora_clustering() -> dict:
        adapter_name = "lora_clustering"
        checkpoint_dir = CHECKPOINTS_DIR / adapter_name
        adapter_dir = ADAPTERS_DIR / adapter_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        adapter_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(SEED + sum(ord(char) for char in adapter_name))

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

        # Select micro-batch sizes separately for short (512-token) and long-context steps.
        short_micro_bs = 16
        if TRAIN_MAX_LENGTH <= 512:
            long_micro_bs, long_act_ckpt = 16, False
        elif TRAIN_MAX_LENGTH <= 1024:
            long_micro_bs, long_act_ckpt = 8, True
        elif TRAIN_MAX_LENGTH <= 2048:
            long_micro_bs, long_act_ckpt = 4, True
        else:
            long_micro_bs, long_act_ckpt = 2, True

        log_train(
            adapter_name,
            f"start | steps={CLUST_MAX_STEPS} | lr={CLUST_LR:.2e} "
            f"| bf16={use_bf16} | short_mb={short_micro_bs} | long_mb={long_micro_bs} | long_ckpt={long_act_ckpt}",
        )

        model = create_lora_model(CLUST_RANK, CLUST_ALPHA, CLUST_DROPOUT)
        if long_act_ckpt and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        proto_fine = torch.nn.Parameter(
            torch.as_tensor(train_cluster_data["fine_centers"], dtype=torch.float32, device=DEVICE)
        )
        proto_coarse = torch.nn.Parameter(
            torch.as_tensor(train_cluster_data["coarse_centers"], dtype=torch.float32, device=DEVICE)
        )

        lora_params = [p for p in model.parameters() if p.requires_grad]
        param_groups = [
            {"params": lora_params, "lr": CLUST_LR, "weight_decay": WEIGHT_DECAY},
            {"params": [proto_fine, proto_coarse], "lr": CLUST_LR * 2.0, "weight_decay": 0.0},
        ]
        try:
            optimizer = torch.optim.AdamW(param_groups, fused=torch.cuda.is_available())
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(param_groups)

        total_steps = CLUST_MAX_STEPS
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, int(total_steps * CLUST_WARMUP_RATIO), total_steps
        )

        history = []
        initial_metrics = evaluate_lora_clustering(model, valid_cluster_data)
        history.append({"step": 0, "loss": np.nan, **initial_metrics})
        best_score = initial_metrics["primary_score"]
        best_metrics = initial_metrics.copy()
        model.save_pretrained(checkpoint_dir, safe_serialization=True)
        table = display(pd.DataFrame(history), display_id=True)

        eligible_clusters = train_cluster_data["eligible_clusters"]
        hard_neg_clusters = train_cluster_data["hard_neg_clusters"]
        cluster_to_positions = train_cluster_data["cluster_to_positions"]
        train_doc_ids = train_cluster_data["doc_ids"]
        train_fine_labels = train_cluster_data["fine_labels"]
        train_coarse_labels = train_cluster_data["coarse_labels"]

        loss_window = []
        model.train()
        for step in tqdm(range(1, total_steps + 1), desc="[TRAIN][lora_clustering]"):
            optimizer.zero_grad(set_to_none=True)
            chosen_clusters = _sample_hard_aware_clusters(eligible_clusters, hard_neg_clusters, rng)
            batch_positions = np.concatenate(
                [
                    rng.choice(cluster_to_positions[int(cid)], size=CLUST_DOCS_PER_CLUSTER, replace=False)
                    for cid in chosen_clusters
                ]
            )
            batch_doc_ids = train_doc_ids[batch_positions]
            batch_texts = [CORPUS_FULL_DOCS[int(did)] for did in batch_doc_ids]

            is_short = (step % 2 == 1)
            step_max_len = min(512, TRAIN_MAX_LENGTH) if is_short else TRAIN_MAX_LENGTH
            step_micro_bs = short_micro_bs if is_short else long_micro_bs
            step_act_ckpt = False if is_short else long_act_ckpt

            # Pass 1 (no_grad): encode local views and cache document embeddings without activation checkpointing.
            _set_act_checkpointing(model, False)
            local_texts = _sample_local_passage_views(batch_texts, rng, CLUST_LOCAL_CROP_CHARS)
            with torch.no_grad():
                local_embeddings = _clust_encode_batched(
                    model, local_texts, min(512, TRAIN_MAX_LENGTH), chunk_size=short_micro_bs, use_bf16=use_bf16
                )

            emb_detached, chunks_meta = _clust_gradcache_pass1(
                model, batch_texts, step_max_len, step_micro_bs, use_bf16=use_bf16
            )

            # Compute the full-batch loss and gradients for prototypes and embedding leaf tensors.
            embeddings = emb_detached.detach().requires_grad_(True)
            in_graph_edge = _build_batch_graph_edge_mask(batch_doc_ids, graph_neighbor_map, DEVICE)
            teacher_batch = torch.as_tensor(teacher_embs[batch_doc_ids], dtype=torch.float32, device=DEVICE)
            fine_t = torch.as_tensor(train_fine_labels[batch_positions], dtype=torch.long, device=DEVICE)
            coarse_t = torch.as_tensor(train_coarse_labels[batch_positions], dtype=torch.long, device=DEVICE)

            loss, _ = clustering_m3_uniformity_loss(
                embeddings,
                local_embeddings,
                teacher_batch,
                fine_t,
                coarse_t,
                in_graph_edge,
                proto_fine,
                proto_coarse,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step={step}")

            loss.backward()
            loss_val = float(loss.detach().item())
            grad_embeddings = embeddings.grad
            del embeddings, emb_detached, local_embeddings, teacher_batch, in_graph_edge, fine_t, coarse_t, loss

            # Pass 2 (autograd): backpropagate one micro-batch at a time.
            _set_act_checkpointing(model, step_act_ckpt)
            _clust_gradcache_pass2(model, chunks_meta, step_max_len, grad_embeddings, use_bf16=use_bf16)
            del chunks_meta, grad_embeddings

            grad_norm = torch.nn.utils.clip_grad_norm_(lora_params + [proto_fine, proto_coarse], GRAD_CLIP_NORM)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad_norm={grad_norm} at step={step}")

            optimizer.step()
            scheduler.step()
            loss_window.append(loss_val)

            if step % CLUST_EVAL_EVERY_STEPS == 0 or step == total_steps:
                torch.cuda.empty_cache()
                metrics = evaluate_lora_clustering(model, valid_cluster_data)
                history.append({"step": step, "loss": float(np.mean(loss_window)), **metrics})
                loss_window.clear()
                table.update(pd.DataFrame(history))
                if metrics["primary_score"] > best_score:
                    best_score = metrics["primary_score"]
                    best_metrics = metrics.copy()
                    model.save_pretrained(checkpoint_dir, safe_serialization=True)
                pd.DataFrame(history).to_csv(checkpoint_dir / "train_metrics.csv", index=False)
                model.train()

        del model, optimizer, scheduler, proto_fine, proto_coarse
        free_gpu_pools()

        export_best_adapter(
            adapter_name,
            checkpoint_dir,
            adapter_dir,
            "Dedicated Clustering with fine/coarse spherical prototypes, hierarchy-aware SupCon, M3 self-distillation, hyperspherical uniformity and mutual-kNN false-negative masking.",
            best_score,
        )
        summary = {"adapter": adapter_name, **best_metrics}
        log_train(adapter_name, f"finished | best_validation_score={best_score:.6f}")
        return summary

_FINTAGCL_DEFINED_NAMES = ['CLUST_ALPHA', 'CLUST_ANCHOR_CLUSTERS', 'CLUST_DROPOUT', 'CLUST_EVAL_EVERY_STEPS', 'CLUST_LOCAL_CROP_CHARS', 'CLUST_LR', 'CLUST_M3_KD_TEMP', 'CLUST_M3_KD_WEIGHT', 'CLUST_MAX_STEPS', 'CLUST_PROTO_TEMP', 'CLUST_RANK', 'CLUST_SUPCON_TEMP', 'CLUST_SUPCON_WEIGHT', 'CLUST_UNIFORM_T', 'CLUST_UNIFORM_WEIGHT', 'CLUST_WARMUP_RATIO', '_build_batch_graph_edge_mask', '_clust_encode_batched', '_clust_gradcache_pass1', '_clust_gradcache_pass2', '_sample_hard_aware_clusters', '_sample_local_passage_views', '_set_act_checkpointing', 'clustering_m3_uniformity_loss', 'evaluate_lora_clustering', 'train_lora_clustering']
