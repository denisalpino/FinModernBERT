"""Asymmetric Retrieval adapter training with multi-view teacher distillation and GradCache.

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
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

from ..runtime import free_gpu_pools, get_encoder, log_train

_FINTAGCL_IMPORT_NAMES = ("math", "np", "pd", "torch", "F", "display", "tqdm", "get_cosine_schedule_with_warmup", "free_gpu_pools", "get_encoder", "log_train")


def prepare_stage() -> None:
    global RETRIEVAL_ALPHA, RETRIEVAL_BATCH_SIZE, RETRIEVAL_DROPOUT, RETRIEVAL_EPOCHS, RETRIEVAL_FEAT_ALIGN_WEIGHT, RETRIEVAL_KD_TEMP, RETRIEVAL_LEX_L1_WEIGHT, RETRIEVAL_LEX_NCE_WEIGHT, RETRIEVAL_LR, RETRIEVAL_M3_SELF_KD_WEIGHT, RETRIEVAL_MARGIN_MSE_WEIGHT, RETRIEVAL_MASK_VAL, RETRIEVAL_MAX_STEPS, RETRIEVAL_PROJ_LR, RETRIEVAL_Q2D_KD_WEIGHT, RETRIEVAL_RANK, RETRIEVAL_REL_KD_WEIGHT, RETRIEVAL_SPECIFIC_VIEW_PROB, RETRIEVAL_TEMPERATURE, RETRIEVAL_TITLE_VIEW_PROB, RETRIEVAL_WARMUP_RATIO, _fit_retrieval_ridge_head, _gradcache_backward_pass2, _gradcache_encode_pass1, _m3_self_kd_cached, _safe_l2_normalize, _safe_masked_kl_div, _set_act_checkpointing, _valid_tok_mask, evaluate_lora_retrieval, retrieval_allowed_negative_mask, retrieval_sample_hard_negatives, train_lora_retrieval
    # Retrieval-specific training configuration.
    # Fixed retrieval recipe: live text views, M3 Self-KD and two-level chunked mining
    RETRIEVAL_RANK = 32
    RETRIEVAL_ALPHA = 32
    RETRIEVAL_DROPOUT = 0.05
    RETRIEVAL_LR = 5e-5
    RETRIEVAL_PROJ_LR = 3e-4
    RETRIEVAL_BATCH_SIZE = 32
    RETRIEVAL_EPOCHS = 1              # Strict 1 epoch (~337 steps on 1%, 1 full pass on 100%)
    RETRIEVAL_MAX_STEPS = None
    RETRIEVAL_TEMPERATURE = 0.03
    RETRIEVAL_KD_TEMP = 0.05
    RETRIEVAL_MASK_VAL = -1e9

    # View probabilities & balanced loss weights
    RETRIEVAL_TITLE_VIEW_PROB = 0.45
    RETRIEVAL_SPECIFIC_VIEW_PROB = 0.20  # Live extracted Concept or Metric+Period phrase (falls back to ICT)
    RETRIEVAL_FEAT_ALIGN_WEIGHT = 0.25
    RETRIEVAL_REL_KD_WEIGHT = 0.70
    RETRIEVAL_Q2D_KD_WEIGHT = 0.90
    RETRIEVAL_MARGIN_MSE_WEIGHT = 1.50
    RETRIEVAL_M3_SELF_KD_WEIGHT = 0.40
    RETRIEVAL_LEX_NCE_WEIGHT = 0.15
    RETRIEVAL_LEX_L1_WEIGHT = 5e-5

    RETRIEVAL_WARMUP_RATIO = 0.05

    def _safe_l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)


    def _safe_masked_kl_div(s_logits: torch.Tensor, t_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        p_t = torch.where(mask, F.softmax(t_logits.masked_fill(~mask, RETRIEVAL_MASK_VAL), dim=-1), 0.0)
        log_p_s = torch.where(mask, F.log_softmax(s_logits.masked_fill(~mask, RETRIEVAL_MASK_VAL), dim=-1), 0.0)
        return -(p_t * log_p_s).sum(dim=-1).mean()

    # ------------------------------------------------------------------
    # 3. Masking, Hard-Negative Sampling & M3 Self-KD
    # ------------------------------------------------------------------
    def retrieval_allowed_negative_mask(anchor_ids, candidate_ids, explicit_hn_cols: np.ndarray | None = None) -> np.ndarray:
        anchor_ids, candidate_ids = np.asarray(anchor_ids, dtype=np.int32), np.asarray(candidate_ids, dtype=np.int32)
        allowed = np.ones((len(anchor_ids), len(candidate_ids)), dtype=bool)
        cand_times, cand_nbrs = doc_ts[candidate_ids], np.asarray(knn_ids[candidate_ids, :MASK_TOP_NEIGHBORS])
        same_event_sec = SAME_EVENT_HOURS * 3600

        for row, anc_val in enumerate(anchor_ids):
            anc = int(anc_val)
            out = np.asarray(knn_ids[anc, :MASK_TOP_NEIGHBORS])
            out = out[out >= 0]
            anc_time = int(doc_ts[anc])
            same_t = (
                (cand_times >= 0) & (np.abs(cand_times - anc_time) <= same_event_sec)
                if anc_time >= 0
                else np.zeros(len(candidate_ids), dtype=bool)
            )
            allowed[row] &= ~(np.isin(candidate_ids, out) | np.any(cand_nbrs == anc, axis=1) | same_t | (candidate_ids == anc))

        if explicit_hn_cols is not None:
            for row, col in enumerate(explicit_hn_cols):
                if 0 <= int(col) < len(candidate_ids) and int(candidate_ids[int(col)]) != int(anchor_ids[row]):
                    allowed[row, int(col)] = True
        diag = min(len(anchor_ids), len(candidate_ids))
        allowed[np.arange(diag), np.arange(diag)] = True
        return allowed


    def retrieval_sample_hard_negatives(anchor_ids, rng: np.random.Generator) -> np.ndarray:
        anchor_set = set(int(v) for v in anchor_ids)
        jasper_map = retrieval_data["jasper_hard_negs"]
        hard_negs = []
        for anc_val in anchor_ids:
            anc = int(anc_val)
            j_cands = [int(v) for v in jasper_map.get(anc, ()) if int(v) not in anchor_set]
            t_cands = [int(v) for v in temporal_hard_negs[anc] if int(v) not in anchor_set]
            pool = (j_cands if rng.random() < 0.65 else t_cands) if (j_cands and t_cands) else (j_cands or t_cands)
            if pool:
                hard_negs.append(int(rng.choice(pool)))
            else:
                cands = [int(c) for c in rng.choice(train_ids, size=min(40, len(train_ids)), replace=False) if int(c) not in anchor_set]
                hard_negs.append(cands[0] if cands else int(train_ids[0]))
        return np.asarray(hard_negs, dtype=np.int64)


    # ------------------------------------------------------------------
    # 4. Ridge Projection Init & Mixed-Pool Validation
    # ------------------------------------------------------------------
    def _fit_retrieval_ridge_head(model, doc_ids: np.ndarray, teacher_embs: np.ndarray, s_dim: int, t_dim: int) -> torch.nn.Linear:
        fit_ids = np.random.default_rng(SEED + 55).choice(doc_ids, size=min(12_000, len(doc_ids)), replace=False)
        model.eval()
        with torch.inference_mode():
            x = encode_texts_batched(model, retrieval_documents(fit_ids), TRAIN_MAX_LENGTH, batch_size=EVAL_ENCODE_BATCH_SIZE).float()
            y = torch.as_tensor(teacher_embs[fit_ids], dtype=torch.float32, device=DEVICE)
            w_t = torch.linalg.solve(x.T @ x + 10.0 * torch.eye(s_dim, dtype=torch.float32, device=DEVICE), x.T @ y).T
            del x, y
        head = torch.nn.Linear(s_dim, t_dim, bias=False, device=DEVICE, dtype=torch.float32)
        with torch.no_grad():
            head.weight.copy_(w_t)
        del w_t
        free_gpu_pools()
        return head


    @torch.inference_mode()
    def evaluate_lora_retrieval(model) -> dict:
        was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
        if was_gc and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.eval()

        rng_eval = np.random.default_rng(SEED + 99)
        cand_ids = rng_eval.choice(valid_ids, size=min(2048, len(valid_ids)), replace=False)
        q_count = min(512, len(cand_ids))
        q_ids = cand_ids[:q_count]
        half_q = q_count // 2

        t_q, t_b = retrieval_title_dedup_body_views(q_ids[:half_q])
        i_q = [retrieval_data["ict_queries"][int(i)] for i in q_ids[half_q:]]
        i_b = [retrieval_data["mid_passages"][int(i)] for i in q_ids[half_q:]]

        q_emb = encode_texts_batched(model, t_q + i_q, RETRIEVAL_TITLE_MAX_LENGTH).float()
        c_emb = encode_texts_batched(model, t_b + i_b + retrieval_documents(cand_ids[q_count:]), TRAIN_MAX_LENGTH).float()
        if not (torch.isfinite(q_emb).all() and torch.isfinite(c_emb).all()):
            raise RuntimeError("Non-finite embeddings detected during evaluate_lora_retrieval.")

        sims = (q_emb @ c_emb.T).masked_fill(
            torch.as_tensor(q_ids[:, None] == cand_ids[None, :], device=DEVICE) & (~torch.eye(q_count, len(cand_ids), dtype=torch.bool, device=DEVICE)),
            -torch.inf,
        )
        ranks = (1 + (sims > sims.diagonal()[:q_count].unsqueeze(1)).sum(dim=1)).cpu().numpy()
        gram = (c_emb @ c_emb.T).cpu().numpy()

        ndcg10 = float(np.mean((1.0 / np.log2(ranks + 1.0)) * (ranks <= 10)))
        mrr10 = float(np.mean((1.0 / ranks) * (ranks <= 10)))
        if was_gc and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        return {
            "primary_score": 0.70 * ndcg10 + 0.30 * mrr10,
            "valid_ndcg_at_10": ndcg10,
            "valid_mrr_at_10": mrr10,
            "valid_recall_at_1": float(np.mean(ranks <= 1)),
            "valid_offdiag_cos": float(np.mean(gram[~np.eye(len(c_emb), dtype=bool)])),
        }

    # ------------------------------------------------------------------
    # 3b. GradCache Helpers & Ragged M3 Self-KD (No Padded Hidden States)
    # ------------------------------------------------------------------
    def _set_act_checkpointing(model, enabled: bool) -> None:
        """Toggle activation/gradient checkpointing without Transformers deprecation warnings."""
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


    def _valid_tok_mask(mask: torch.Tensor) -> torch.Tensor:
        v = mask.bool().clone()
        v[:, 0] = False
        v[torch.arange(v.size(0), device=v.device), mask.long().sum(dim=1).clamp(min=1) - 1] = False
        v[~v.any(dim=1), 0] = True
        return v


    def _gradcache_encode_pass1(
        model,
        texts: list[str],
        max_length: int,
        micro_batch_size: int,
        lex_head: torch.nn.Linear,
        use_bf16: bool,
    ) -> dict:
        """Pass 1 (no_grad): collect dense embeddings, flattened lexical weights, and unpadded BF16 ColBERT tokens."""
        if not texts:
            raise ValueError("texts must not be empty")

        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        encoder = get_encoder(model)

        holder = {}

        def _pre_hook(_module, args, kwargs):
            holder["ids"] = kwargs.get("input_ids") if kwargs.get("input_ids") is not None else args[0]
            holder["mask"] = kwargs.get("attention_mask") if kwargs.get("attention_mask") is not None else args[1]

        def _post_hook(_module, _args, output):
            holder["hid"] = output[0] if isinstance(output, tuple) else output.last_hidden_state

        h1 = encoder.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        h2 = encoder.register_forward_hook(_post_hook)

        dense_all = None
        w_list, row_list, tok_list, tn_list, chunks_meta = [], [], [], [], []
        w_offset = 0

        try:
            for start in range(0, len(order), micro_batch_size):
                orig_indices = order[start : start + micro_batch_size]
                chunk_texts = [texts[i] for i in orig_indices]

                # Save RNG state so Pass 2 reproduces the exact dropout masks.
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state()
                holder.clear()

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    dense_c = encode_texts(model, chunk_texts, max_length)

                ids_c, mask_c, hid_c = holder["ids"], holder["mask"], holder["hid"]
                if dense_all is None:
                    dense_all = torch.empty((len(texts), dense_c.size(-1)), dtype=torch.float32, device=dense_c.device)

                orig_t = torch.as_tensor(orig_indices, dtype=torch.long, device=dense_c.device)
                dense_all[orig_t] = dense_c.float()

                val_c = _valid_tok_mask(mask_c)
                local_rows, _ = val_c.nonzero(as_tuple=True)
                hid_val_c = hid_c[val_c].float()

                with torch.no_grad():
                    w_c = F.relu(lex_head(hid_val_c)).squeeze(-1)
                    tn_c = F.normalize(hid_val_c, p=2, dim=-1, eps=1e-6).to(amp_dtype)

                n_tok = w_c.numel()
                w_list.append(w_c)
                row_list.append(orig_t[local_rows])
                tok_list.append(ids_c[val_c])
                tn_list.append(tn_c)
                chunks_meta.append((orig_t, chunk_texts, cpu_rng, cuda_rng, w_offset, w_offset + n_tok))
                w_offset += n_tok

                holder.clear()
                del dense_c, ids_c, mask_c, hid_c, val_c, hid_val_c
        finally:
            h1.remove()
            h2.remove()

        return {
            "dense": dense_all,
            "w": torch.cat(w_list, dim=0),
            "row_idx": torch.cat(row_list, dim=0),
            "tok_ids": torch.cat(tok_list, dim=0),
            "tn_flat": torch.cat(tn_list, dim=0),
            "chunks_meta": chunks_meta,
        }


    def _gradcache_backward_pass2(
        model,
        chunks_meta: list,
        max_length: int,
        lex_head: torch.nn.Linear,
        grad_dense: torch.Tensor,
        grad_w: torch.Tensor | None,
        use_bf16: bool,
    ) -> None:
        """Pass 2 (autograd): backpropagate and release the graph one micro-batch at a time."""
        saved_cpu_rng = torch.get_rng_state()
        saved_cuda_rng = torch.cuda.get_rng_state()
        encoder = get_encoder(model)

        holder = {}

        def _pre_hook(_module, args, kwargs):
            holder["mask"] = kwargs.get("attention_mask") if kwargs.get("attention_mask") is not None else args[1]

        def _post_hook(_module, _args, output):
            holder["hid"] = output[0] if isinstance(output, tuple) else output.last_hidden_state

        h1 = encoder.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        h2 = encoder.register_forward_hook(_post_hook)

        try:
            for orig_t, chunk_texts, cpu_rng, cuda_rng, w_s, w_e in chunks_meta:
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(cuda_rng)
                holder.clear()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    dense_c = encode_texts(model, chunk_texts, max_length)

                mask_c, hid_c = holder["mask"], holder["hid"]
                val_c = _valid_tok_mask(mask_c)
                w_c = F.relu(lex_head(hid_c[val_c].float())).squeeze(-1)

                surrogate = (dense_c.float() * grad_dense[orig_t]).sum()
                if grad_w is not None and w_e > w_s:
                    surrogate = surrogate + (w_c * grad_w[w_s:w_e]).sum()
                surrogate.backward()

                holder.clear()
                del dense_c, mask_c, hid_c, val_c, w_c, surrogate
        finally:
            h1.remove()
            h2.remove()
            torch.set_rng_state(saved_cpu_rng)
            torch.cuda.set_rng_state(saved_cuda_rng)


    def _m3_self_kd_cached(
        q_dense: torch.Tensor, d_dense: torch.Tensor,
        q_w: torch.Tensor, q_row_idx: torch.Tensor, q_tok_ids: torch.Tensor, q_tn_flat: torch.Tensor,
        d_w: torch.Tensor, d_row_idx: torch.Tensor, d_tok_ids: torch.Tensor, d_tn_flat: torch.Tensor,
        allowed_batch: torch.Tensor, t_q2d_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bq, bd = q_dense.size(0), d_dense.size(0)
        lex_l1 = 0.5 * (q_w.sum() / bq + d_w.sum() / bd)

        # 1. Lexical branch over flattened valid tokens.
        all_toks = torch.cat([q_tok_ids, d_tok_ids], dim=0)
        if all_toks.numel() > 0:
            uniq, inv = torch.unique(all_toks, return_inverse=True)
            q_col_idx, d_col_idx = inv.split([q_tok_ids.numel(), d_tok_ids.numel()])
            nv = uniq.size(0)
            q_bow = torch.zeros((bq, nv), dtype=torch.float32, device=q_dense.device)
            d_bow = torch.zeros((bd, nv), dtype=torch.float32, device=d_dense.device)
            q_bow.index_put_((q_row_idx, q_col_idx), q_w, accumulate=True)
            d_bow.index_put_((d_row_idx, d_col_idx), d_w, accumulate=True)
            lex_sim = _safe_l2_normalize(q_bow) @ _safe_l2_normalize(d_bow).T
        else:
            lex_sim = torch.zeros((bq, bd), dtype=torch.float32, device=q_dense.device)

        lex_logits = lex_sim / RETRIEVAL_KD_TEMP
        loss_lex_nce = F.cross_entropy(
            lex_logits.masked_fill(~allowed_batch, RETRIEVAL_MASK_VAL),
            torch.arange(bq, device=q_dense.device),
        )

        # 2. Ragged ColBERT MaxSim without padding or 4D tensors (low VRAM footprint).
        with torch.no_grad():
            cb_sum = torch.zeros((bq, bd), dtype=torch.float32, device=q_dense.device)
            q_counts = torch.bincount(q_row_idx, minlength=bq).clamp(min=1).float().unsqueeze(1)
            d_idx_exp = d_row_idx.unsqueeze(0)
            d_tn_t = d_tn_flat.T

            for s in range(0, q_tn_flat.size(0), 128):
                e = min(q_tn_flat.size(0), s + 128)
                sims = (q_tn_flat[s:e] @ d_tn_t).float()
                max_per_doc = torch.full((e - s, bd), -1e4, dtype=torch.float32, device=q_dense.device)
                max_per_doc.scatter_reduce_(1, d_idx_exp.expand(e - s, -1), sims, reduce="amax", include_self=True)
                cb_sum.index_add_(0, q_row_idx[s:e], max_per_doc)

            cb_sim = cb_sum / q_counts
            cb_logits = (cb_sim - cb_sim.mean(dim=-1, keepdim=True)) / RETRIEVAL_KD_TEMP

        s_logits = (q_dense.float() @ d_dense.float().T) / RETRIEVAL_KD_TEMP
        m3_teacher = 0.55 * t_q2d_logits.detach() + 0.25 * lex_logits.detach() + 0.20 * cb_logits
        return _safe_masked_kl_div(s_logits, m3_teacher, allowed_batch), loss_lex_nce, lex_l1


    # ------------------------------------------------------------------
    # 5. Modernized Training Loop (GradCache + BF16/TF32 + Fused AdamW)
    # ------------------------------------------------------------------
    def train_lora_retrieval() -> dict:
        adapter_name = "lora_retrieval"
        checkpoint_dir, adapter_dir = CHECKPOINTS_DIR / adapter_name, ADAPTERS_DIR / adapter_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        adapter_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(SEED + sum(ord(c) for c in adapter_name))

        # Hardware acceleration settings for modern NVIDIA architectures.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

        # Select micro-batch size and activation checkpointing for TRAIN_MAX_LENGTH.
        q_micro_bs = 16
        if TRAIN_MAX_LENGTH <= 512:
            d_micro_bs = 32
            use_act_ckpt = False
        elif TRAIN_MAX_LENGTH <= 1024:
            d_micro_bs = 32
            use_act_ckpt = False
        elif TRAIN_MAX_LENGTH <= 2048:
            d_micro_bs = 16
            use_act_ckpt = True
        else:
            d_micro_bs = 8
            use_act_ckpt = True

        model = create_lora_model(RETRIEVAL_RANK, RETRIEVAL_ALPHA, RETRIEVAL_DROPOUT)
        s_dim = int(get_encoder(model).config.hidden_size)
        t_dim = int(retrieval_data["doc_teacher_embs"].shape[1])

        proj_head = _fit_retrieval_ridge_head(model, train_ids, retrieval_data["doc_teacher_embs"], s_dim, t_dim)
        lex_head = torch.nn.Linear(s_dim, 1, bias=False, device=DEVICE, dtype=torch.float32)
        torch.nn.init.normal_(lex_head.weight, mean=0.0, std=0.02)

        if use_act_ckpt:
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            _set_act_checkpointing(model, True)
        else:
            _set_act_checkpointing(model, False)

        lora_params = [p for p in model.parameters() if p.requires_grad]
        aux_params = list(proj_head.parameters()) + list(lex_head.parameters())
        param_groups = [
            {"params": lora_params, "lr": RETRIEVAL_LR, "weight_decay": WEIGHT_DECAY},
            {"params": aux_params, "lr": RETRIEVAL_PROJ_LR, "weight_decay": 1e-2},
        ]
        try:
            optimizer = torch.optim.AdamW(param_groups, fused=torch.cuda.is_available())
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(param_groups)

        steps_per_epoch = max(1, math.ceil(len(train_ids) / RETRIEVAL_BATCH_SIZE))
        raw_steps = steps_per_epoch * RETRIEVAL_EPOCHS
        total_steps = min(raw_steps, RETRIEVAL_MAX_STEPS) if RETRIEVAL_MAX_STEPS is not None else raw_steps
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * RETRIEVAL_WARMUP_RATIO), total_steps)

        log_train(
            adapter_name,
            f"start | epochs={RETRIEVAL_EPOCHS} | steps={total_steps} | lr={RETRIEVAL_LR:.2e} "
            f"| batch={RETRIEVAL_BATCH_SIZE} | q_mb={q_micro_bs} | d_mb={d_micro_bs} "
            f"| bf16={use_bf16} | act_ckpt={use_act_ckpt}",
        )

        doc_t, mid_t = retrieval_data["doc_teacher_embs"], retrieval_data["mid_doc_teacher_embs"]
        title_t = retrieval_data["title_teacher_embs"]
        ict_t = retrieval_data["ict_q_teacher_embs"]
        spec_t = retrieval_data["spec_q_teacher_embs"]
        has_spec = retrieval_data["has_specific"]

        initial_metrics = evaluate_lora_retrieval(model)
        history = [{"step": 0, "loss": np.nan, **initial_metrics}]
        best_score = initial_metrics["primary_score"]
        best_metrics = initial_metrics.copy()
        model.save_pretrained(checkpoint_dir, safe_serialization=True)
        table = display(pd.DataFrame(history), display_id=True)
        global_step = 0

        for epoch in range(RETRIEVAL_EPOCHS):
            model.train()
            proj_head.train()
            lex_head.train()
            epoch_ids = rng.permutation(train_ids)
            batches = [epoch_ids[s : s + RETRIEVAL_BATCH_SIZE] for s in range(0, len(epoch_ids), RETRIEVAL_BATCH_SIZE)]
            loss_win = []

            for anchor_ids in tqdm(batches, desc=f"[TRAIN][lora_retrieval] epoch {epoch + 1}/{RETRIEVAL_EPOCHS}"):
                if len(anchor_ids) < 2:
                    continue
                optimizer.zero_grad(set_to_none=True)

                hn_ids = retrieval_sample_hard_negatives(anchor_ids, rng)
                bsz = len(anchor_ids)
                allowed_t = torch.as_tensor(
                    retrieval_allowed_negative_mask(
                        anchor_ids,
                        np.concatenate([anchor_ids, hn_ids]),
                        np.arange(bsz, 2 * bsz),
                    ),
                    dtype=torch.bool,
                    device=DEVICE,
                )

                v = rng.random()
                if v < RETRIEVAL_TITLE_VIEW_PROB:
                    q_texts, pos_p = retrieval_title_dedup_body_views(anchor_ids)
                    q_len, t_q_np, t_p_np = RETRIEVAL_TITLE_MAX_LENGTH, title_t[anchor_ids], doc_t[anchor_ids]
                elif v < RETRIEVAL_TITLE_VIEW_PROB + RETRIEVAL_SPECIFIC_VIEW_PROB:
                    q_texts = [
                        retrieval_data["specific_queries"][int(i)] if has_spec[int(i)] else retrieval_data["ict_queries"][int(i)]
                        for i in anchor_ids
                    ]
                    t_q_np = np.asarray(
                        [spec_t[int(i)] if has_spec[int(i)] else ict_t[int(i)] for i in anchor_ids],
                        dtype=np.float32,
                    )
                    pos_p = [retrieval_data["mid_passages"][int(i)] for i in anchor_ids]
                    q_len, t_p_np = SENT_MAX_LENGTH, mid_t[anchor_ids]
                else:
                    q_texts = [retrieval_data["ict_queries"][int(i)] for i in anchor_ids]
                    pos_p = [retrieval_data["mid_passages"][int(i)] for i in anchor_ids]
                    q_len, t_q_np, t_p_np = SENT_MAX_LENGTH, ict_t[anchor_ids], mid_t[anchor_ids]

                d_texts = pos_p + retrieval_documents(hn_ids)

                # Pass 1 (no_grad): cache representations without activation checkpointing or padded hidden states.
                if use_act_ckpt:
                    _set_act_checkpointing(model, False)
                q_cache = _gradcache_encode_pass1(model, q_texts, q_len, q_micro_bs, lex_head, use_bf16)
                d_cache = _gradcache_encode_pass1(model, d_texts, TRAIN_MAX_LENGTH, d_micro_bs, lex_head, use_bf16)
                if use_act_ckpt:
                    _set_act_checkpointing(model, True)

                # Leaf tensors used to compute the full-batch loss.
                q_dense = q_cache["dense"].detach().requires_grad_(True)
                d_dense = d_cache["dense"].detach().requires_grad_(True)
                q_w = q_cache["w"].detach().requires_grad_(True)
                d_w = d_cache["w"].detach().requires_grad_(True)

                t_q = torch.as_tensor(t_q_np, dtype=torch.float32, device=DEVICE)
                t_p = torch.cat(
                    [
                        torch.as_tensor(t_p_np, dtype=torch.float32, device=DEVICE),
                        torch.as_tensor(doc_t[hn_ids], dtype=torch.float32, device=DEVICE),
                    ],
                    dim=0,
                )
                labels = torch.arange(bsz, device=DEVICE)

                loss_q2d = F.cross_entropy(
                    ((q_dense @ d_dense.T) / RETRIEVAL_TEMPERATURE).masked_fill(~allowed_t, RETRIEVAL_MASK_VAL),
                    labels,
                )
                loss_d2q = F.cross_entropy(
                    ((d_dense[:bsz] @ q_dense.T) / RETRIEVAL_TEMPERATURE).masked_fill(~allowed_t[:, :bsz].T, RETRIEVAL_MASK_VAL),
                    labels,
                )
                loss_ttcl = 0.75 * loss_q2d + 0.25 * loss_d2q

                loss_align = (1.0 - (_safe_l2_normalize(proj_head(d_dense)) * t_p).sum(dim=-1)).mean()
                off_diag = ~torch.eye(d_dense.size(0), dtype=torch.bool, device=DEVICE)
                loss_rel_kd = _safe_masked_kl_div((d_dense @ d_dense.T) / 0.05, (t_p @ t_p.T) / 0.08, off_diag)

                s_kd = (q_dense @ d_dense.T) / RETRIEVAL_KD_TEMP
                t_kd = (t_q @ t_p.T) / RETRIEVAL_KD_TEMP
                loss_q2d_kd = _safe_masked_kl_div(s_kd, t_kd, allowed_t)

                idx = torch.arange(bsz, device=DEVICE)
                neg_idx = bsz + idx
                loss_margin = F.mse_loss(
                    (q_dense * d_dense[idx]).sum(-1) - (q_dense * d_dense[neg_idx]).sum(-1),
                    (t_q * t_p[idx]).sum(-1) - (t_q * t_p[neg_idx]).sum(-1),
                )

                loss_m3_kd, loss_lex_nce, lex_l1 = _m3_self_kd_cached(
                    q_dense, d_dense,
                    q_w, q_cache["row_idx"], q_cache["tok_ids"], q_cache["tn_flat"],
                    d_w, d_cache["row_idx"], d_cache["tok_ids"], d_cache["tn_flat"],
                    allowed_t, t_kd,
                )

                loss = (
                    loss_ttcl
                    + RETRIEVAL_FEAT_ALIGN_WEIGHT * loss_align
                    + RETRIEVAL_REL_KD_WEIGHT * loss_rel_kd
                    + RETRIEVAL_Q2D_KD_WEIGHT * loss_q2d_kd
                    + RETRIEVAL_MARGIN_MSE_WEIGHT * loss_margin
                    + RETRIEVAL_M3_SELF_KD_WEIGHT * loss_m3_kd
                    + RETRIEVAL_LEX_NCE_WEIGHT * loss_lex_nce
                    + RETRIEVAL_LEX_L1_WEIGHT * lex_l1
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at global_step={global_step}")

                # Gradients for proj_head and the query/document leaf tensors.
                loss.backward()
                loss_val = float(loss.detach().item())
                grad_q_dense, grad_d_dense = q_dense.grad, d_dense.grad
                grad_q_w, grad_d_w = q_w.grad, d_w.grad

                q_meta, d_meta = q_cache["chunks_meta"], d_cache["chunks_meta"]
                del (
                    q_cache, d_cache, q_dense, d_dense, q_w, d_w,
                    t_q, t_p, s_kd, t_kd, allowed_t, off_diag, loss,
                    loss_q2d, loss_d2q, loss_ttcl, loss_align, loss_rel_kd,
                    loss_q2d_kd, loss_margin, loss_m3_kd, loss_lex_nce, lex_l1,
                )

                # Pass 2: backpropagate one micro-batch at a time to keep VRAM usage bounded.
                _gradcache_backward_pass2(model, q_meta, q_len, lex_head, grad_q_dense, grad_q_w, use_bf16)
                _gradcache_backward_pass2(model, d_meta, TRAIN_MAX_LENGTH, lex_head, grad_d_dense, grad_d_w, use_bf16)
                del q_meta, d_meta, grad_q_dense, grad_d_dense, grad_q_w, grad_d_w

                grad_norm = torch.nn.utils.clip_grad_norm_(lora_params + aux_params, GRAD_CLIP_NORM)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite grad_norm={grad_norm} at global_step={global_step}")

                optimizer.step()
                scheduler.step()
                global_step += 1
                loss_win.append(loss_val)

                if global_step % EVAL_EVERY_STEPS == 0:
                    torch.cuda.empty_cache()
                    metrics = evaluate_lora_retrieval(model)
                    history.append({"step": global_step, "loss": float(np.mean(loss_win)), **metrics})
                    loss_win.clear()
                    table.update(pd.DataFrame(history))
                    if metrics["primary_score"] > best_score:
                        best_score = metrics["primary_score"]
                        best_metrics = metrics.copy()
                        model.save_pretrained(checkpoint_dir, safe_serialization=True)
                    pd.DataFrame(history).to_csv(checkpoint_dir / "train_metrics.csv", index=False)
                    model.train()
                    proj_head.train()
                    lex_head.train()
                    _set_act_checkpointing(model, use_act_ckpt)

                if global_step >= total_steps:
                    break
            if global_step >= total_steps:
                break

        torch.cuda.empty_cache()
        final_metrics = evaluate_lora_retrieval(model)
        history.append({"step": global_step, "loss": float(np.mean(loss_win)) if loss_win else np.nan, **final_metrics})
        if final_metrics["primary_score"] > best_score:
            best_score = final_metrics["primary_score"]
            best_metrics = final_metrics.copy()
            model.save_pretrained(checkpoint_dir, safe_serialization=True)
        pd.DataFrame(history).to_csv(checkpoint_dir / "train_metrics.csv", index=False)

        del model, proj_head, lex_head, optimizer, scheduler
        free_gpu_pools()

        export_best_adapter(
            adapter_name,
            checkpoint_dir,
            adapter_dir,
            "Asymmetric financial retrieval with multi-view query/passage distillation, relational KD, query-to-document KD, margin matching and M3 self-distillation.",
            best_score,
        )
        summary = {"adapter": adapter_name, **best_metrics}
        log_train(adapter_name, f"finished | best_validation_score={best_score:.6f}")
        return summary

_FINTAGCL_DEFINED_NAMES = ['RETRIEVAL_ALPHA', 'RETRIEVAL_BATCH_SIZE', 'RETRIEVAL_DROPOUT', 'RETRIEVAL_EPOCHS', 'RETRIEVAL_FEAT_ALIGN_WEIGHT', 'RETRIEVAL_KD_TEMP', 'RETRIEVAL_LEX_L1_WEIGHT', 'RETRIEVAL_LEX_NCE_WEIGHT', 'RETRIEVAL_LR', 'RETRIEVAL_M3_SELF_KD_WEIGHT', 'RETRIEVAL_MARGIN_MSE_WEIGHT', 'RETRIEVAL_MASK_VAL', 'RETRIEVAL_MAX_STEPS', 'RETRIEVAL_PROJ_LR', 'RETRIEVAL_Q2D_KD_WEIGHT', 'RETRIEVAL_RANK', 'RETRIEVAL_REL_KD_WEIGHT', 'RETRIEVAL_SPECIFIC_VIEW_PROB', 'RETRIEVAL_TEMPERATURE', 'RETRIEVAL_TITLE_VIEW_PROB', 'RETRIEVAL_WARMUP_RATIO', '_fit_retrieval_ridge_head', '_gradcache_backward_pass2', '_gradcache_encode_pass1', '_m3_self_kd_cached', '_safe_l2_normalize', '_safe_masked_kl_div', '_set_act_checkpointing', '_valid_tok_mask', 'evaluate_lora_retrieval', 'retrieval_allowed_negative_mask', 'retrieval_sample_hard_negatives', 'train_lora_retrieval']
