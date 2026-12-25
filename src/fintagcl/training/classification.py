"""Unsupervised Classification adapter training with Ridge alignment, relational KD, and contrastive objectives.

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
from scipy.stats import spearmanr
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

from ..runtime import free_gpu_pools, log_train

_FINTAGCL_IMPORT_NAMES = ("np", "pd", "torch", "F", "display", "spearmanr", "tqdm", "get_cosine_schedule_with_warmup", "free_gpu_pools", "log_train")


def prepare_stage() -> None:
    global CLS_ALPHA, CLS_CLUSTERS_PER_BATCH, CLS_CONTRAST_MARGIN, CLS_CONTRAST_PAIRS_PER_BATCH, CLS_CONTRAST_WEIGHT, CLS_DIFF_DIR_WEIGHT, CLS_DROPOUT, CLS_EPOCHS, CLS_FEAT_ALIGN_WEIGHT, CLS_LORA_LR, CLS_MAX_STEPS, CLS_PROJ_LR, CLS_RANK, CLS_REL_KD_WEIGHT, CLS_SUPCON_WEIGHT, CLS_WARMUP_RATIO, _ridge_linear_probe_accuracy, cls_relational_kd_loss, cls_supervised_contrastive_loss, evaluate_lora_classification, fit_ridge_projection_head, train_lora_classification
    # Classification training configuration
    CLS_RANK = 32
    CLS_ALPHA = 32
    CLS_DROPOUT = 0.05
    CLS_LORA_LR = 7.5e-5
    CLS_PROJ_LR = 5e-4
    CLS_EPOCHS = 1
    CLS_MAX_STEPS = 10_000

    CLS_CLUSTERS_PER_BATCH = 16
    CLS_CONTRAST_PAIRS_PER_BATCH = 40

    CLS_FEAT_ALIGN_WEIGHT = 1.50
    CLS_REL_KD_WEIGHT = 1.00
    CLS_SUPCON_WEIGHT = 1.00
    CLS_DIFF_DIR_WEIGHT = 1.35
    CLS_CONTRAST_WEIGHT = 1.15
    CLS_CONTRAST_MARGIN = 0.84

    CLS_WARMUP_RATIO = 0.05


    def fit_ridge_projection_head(
        model,
        texts: list[str],
        teacher_embs: np.ndarray,
        student_dim: int,
        teacher_dim: int,
        max_fit: int = 20_000,
        reg_lambda: float = 10.0,
    ) -> torch.nn.Linear:
        """Solves W = (X^T X + lambda I)^(-1) X^T Y on GPU so subspace alignment starts ~0.80 at step 0."""
        n = len(texts)
        if n > max_fit:
            rng_fit = np.random.default_rng(SEED + 77)
            idx = rng_fit.choice(n, size=max_fit, replace=False)
            fit_texts = [texts[int(i)] for i in idx]
            y_np = teacher_embs[idx]
        else:
            fit_texts = texts
            y_np = teacher_embs

        model.eval()
        with torch.inference_mode():
            x = encode_texts_batched(
                model, fit_texts, SENT_MAX_LENGTH, batch_size=EVAL_ENCODE_BATCH_SIZE * 2
            ).float()
            y = torch.as_tensor(y_np, dtype=torch.float32, device=DEVICE)

            gram = x.T @ x + reg_lambda * torch.eye(student_dim, dtype=torch.float32, device=DEVICE)
            w_t = torch.linalg.solve(gram, x.T @ y).T
            del x, y, gram

        w_init = w_t.clone()
        del w_t
        proj_head = torch.nn.Linear(student_dim, teacher_dim, bias=False, device=DEVICE, dtype=torch.float32)
        with torch.no_grad():
            proj_head.weight.copy_(w_init)
        del w_init
        free_gpu_pools()
        return proj_head


    def cls_supervised_contrastive_loss(
        z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.07
    ) -> torch.Tensor:
        n = z.size(0)
        logits = (z @ z.T) / temperature
        self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
        logits = logits.masked_fill(self_mask, torch.finfo(logits.dtype).min)

        pos_mask = (labels[:, None] == labels[None, :]) & (~self_mask)
        pos_counts = pos_mask.sum(dim=1)
        valid = pos_counts > 0
        if not torch.any(valid):
            return z.sum() * 0.0

        log_probs = F.log_softmax(logits, dim=1)
        mean_log_prob_pos = (log_probs * pos_mask.float()).sum(dim=1)[valid] / pos_counts[valid].float()
        return -mean_log_prob_pos.mean()


    def cls_relational_kd_loss(
        student_z: torch.Tensor,
        teacher_z: torch.Tensor,
        student_temp: float = 0.07,
        teacher_temp: float = 0.10,
    ) -> torch.Tensor:
        n = student_z.size(0)
        diag = torch.eye(n, dtype=torch.bool, device=student_z.device)
        s_sim = (student_z @ student_z.T) / student_temp
        t_sim = (teacher_z @ teacher_z.T) / teacher_temp
        s_sim = s_sim.masked_fill(diag, torch.finfo(s_sim.dtype).min)
        t_sim = t_sim.masked_fill(diag, torch.finfo(t_sim.dtype).min)
        return F.kl_div(
            F.log_softmax(s_sim, dim=-1),
            F.softmax(t_sim, dim=-1),
            reduction="batchmean",
        )


    def _ridge_linear_probe_accuracy(
        embeddings: np.ndarray, labels: np.ndarray, reg_lambda: float = 1.0
    ) -> float:
        n = len(labels)
        split = int(n * 0.70)
        rng_lp = np.random.default_rng(SEED + 17)
        perm = rng_lp.permutation(n)
        tr_idx, te_idx = perm[:split], perm[split:]

        x_tr, y_tr = embeddings[tr_idx].astype(np.float64), labels[tr_idx]
        x_te, y_te = embeddings[te_idx].astype(np.float64), labels[te_idx]

        classes = np.unique(y_tr)
        class_to_col = {int(c): i for i, c in enumerate(classes)}
        y_onehot = np.zeros((len(y_tr), len(classes)), dtype=np.float64)
        for row, c in enumerate(y_tr):
            y_onehot[row, class_to_col[int(c)]] = 1.0

        d = x_tr.shape[1]
        gram = x_tr.T @ x_tr + reg_lambda * np.eye(d, dtype=np.float64)
        weights = np.linalg.solve(gram, x_tr.T @ y_onehot)
        preds = classes[np.argmax(x_te @ weights, axis=1)]
        return float(np.mean(preds == y_te))


    @torch.inference_mode()
    def evaluate_lora_classification(model, proj_head: torch.nn.Module | None = None) -> dict:
        model.eval()
        valid_sids = cls_data["valid_base_ids"]
        valid_texts = [sent_texts_all[int(sid)] for sid in valid_sids]
        valid_embs = encode_texts_batched(
            model, valid_texts, SENT_MAX_LENGTH, batch_size=EVAL_ENCODE_BATCH_SIZE * 2
        )

        lp_acc = _ridge_linear_probe_accuracy(
            valid_embs.cpu().numpy(), cls_data["valid_pseudo_labels"], reg_lambda=1.0
        )

        c_pairs = cls_data["valid_contrast_pairs"]
        anc_embs = encode_texts_batched(
            model, [p[0] for p in c_pairs], SENT_MAX_LENGTH, batch_size=EVAL_ENCODE_BATCH_SIZE * 2
        )
        neg_embs = encode_texts_batched(
            model, [p[1] for p in c_pairs], SENT_MAX_LENGTH, batch_size=EVAL_ENCODE_BATCH_SIZE * 2
        )
        contrast_cos = float((anc_embs * neg_embs).sum(dim=-1).mean().item())
        # Gaussian band-pass peaking at the empirical FinMTEB sweet spot (~0.88)
        contrast_band = float(np.exp(-((contrast_cos - 0.88) / 0.065) ** 2))

        if proj_head is not None:
            pred_t = F.normalize(proj_head(valid_embs.float()), p=2, dim=-1)
            true_t = torch.as_tensor(
                cls_data["base_teacher_embs"][valid_sids], dtype=torch.float32, device=DEVICE
            )
            subspace_align = float((pred_t * true_t).sum(dim=-1).mean().item())
        else:
            rng_ev = np.random.default_rng(SEED + 99)
            idx_a = rng_ev.choice(len(valid_sids), size=1024, replace=True)
            idx_b = rng_ev.choice(len(valid_sids), size=1024, replace=True)
            s_scores = (valid_embs[idx_a] * valid_embs[idx_b]).sum(dim=-1).cpu().numpy()
            t_arr = np.asarray(cls_data["base_teacher_embs"][valid_sids], dtype=np.float32)
            t_scores = np.sum(t_arr[idx_a] * t_arr[idx_b], axis=1)
            subspace_align = float(spearmanr(t_scores, s_scores).statistic)

        primary = 0.50 * lp_acc + 0.25 * contrast_band + 0.25 * subspace_align
        return {
            "primary_score": primary,
            "valid_linear_probe_acc": lp_acc,
            "valid_contrast_cos": contrast_cos,
            "valid_subspace_align": subspace_align,
        }


    # ------------------------------------------------------------------
    # 4. Training loop
    # ------------------------------------------------------------------
    def train_lora_classification() -> dict:
        adapter_name = "lora_classification"
        checkpoint_dir = CHECKPOINTS_DIR / adapter_name
        adapter_dir = ADAPTERS_DIR / adapter_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        adapter_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(SEED + 1497)  # Preserve the established classification sampling sequence.
        log_train(adapter_name, f"start | epochs={CLS_EPOCHS} | max_steps={CLS_MAX_STEPS} | lora_lr={CLS_LORA_LR:.2e}")

        model = create_lora_model(CLS_RANK, CLS_ALPHA, CLS_DROPOUT)
        student_dim = int(get_encoder(model).config.hidden_size)
        teacher_dim = int(cls_data["base_teacher_embs"].shape[1])

        log_train(adapter_name, "fitting closed-form Ridge projection head on GPU")
        train_sids = cls_data["train_base_ids"]
        proj_head = fit_ridge_projection_head(
            model,
            [sent_texts_all[int(i)] for i in train_sids],
            cls_data["base_teacher_embs"][train_sids],
            student_dim=student_dim,
            teacher_dim=teacher_dim,
            max_fit=20_000,
            reg_lambda=10.0,
        )

        lora_params = [p for p in model.parameters() if p.requires_grad]
        proj_params = list(proj_head.parameters())
        optimizer = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": CLS_LORA_LR, "weight_decay": WEIGHT_DECAY},
                {"params": proj_params, "lr": CLS_PROJ_LR, "weight_decay": 1e-2},
            ]
        )
        total_steps = CLS_MAX_STEPS * CLS_EPOCHS
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, int(total_steps * CLS_WARMUP_RATIO), total_steps
        )

        avail_cids = np.asarray(sorted(cls_data["cluster_to_sent_ids"].keys()), dtype=np.int64)
        contrast_pool = cls_data["train_contrast_pairs"]
        contrast_t_anc = cls_data["train_contrast_t_anc"]
        contrast_t_neg = cls_data["train_contrast_t_neg"]
        base_teacher = cls_data["base_teacher_embs"]

        history = []
        initial_metrics = evaluate_lora_classification(model, proj_head=proj_head)
        history.append({"step": 0, "loss": np.nan, **initial_metrics})
        best_score = initial_metrics["primary_score"]
        best_metrics = initial_metrics.copy()
        model.save_pretrained(checkpoint_dir, safe_serialization=True)
        table = display(pd.DataFrame(history), display_id=True)
        global_step = 0

        for epoch in range(CLS_EPOCHS):
            model.train()
            proj_head.train()
            loss_window = []

            for _ in tqdm(range(CLS_MAX_STEPS), desc=f"[TRAIN][lora_classification] epoch {epoch + 1}/{CLS_EPOCHS}"):
                optimizer.zero_grad(set_to_none=True)

                # Part A: 8 pragmatic pseudo-clusters x 6 sentences = 48 sentences
                chosen_cids = rng.choice(avail_cids, size=min(CLS_CLUSTERS_PER_BATCH, len(avail_cids)), replace=False)
                batch_sids, batch_labels = [], []
                for cid in chosen_cids:
                    members = cls_data["cluster_to_sent_ids"][int(cid)]
                    picked = rng.choice(members, size=CLS_SENTS_PER_CLUSTER, replace=len(members) < CLS_SENTS_PER_CLUSTER)
                    batch_sids.extend(picked.tolist())
                    batch_labels.extend([int(cid)] * CLS_SENTS_PER_CLUSTER)

                batch_sids_arr = np.asarray(batch_sids, dtype=np.int64)
                clust_texts = [sent_texts_all[int(i)] for i in batch_sids_arr]
                t_clust = torch.as_tensor(base_teacher[batch_sids_arr], dtype=torch.float32, device=DEVICE)
                labels_t = torch.as_tensor(batch_labels, dtype=torch.long, device=DEVICE)

                # Part B: 24 teacher-verified minimal/negation contrast pairs = 48 sentences
                c_idx = rng.choice(
                    len(contrast_pool),
                    size=CLS_CONTRAST_PAIRS_PER_BATCH,
                    replace=len(contrast_pool) < CLS_CONTRAST_PAIRS_PER_BATCH,
                )
                anc_texts = [contrast_pool[int(i)][0] for i in c_idx]
                neg_texts = [contrast_pool[int(i)][1] for i in c_idx]
                t_anc = torch.as_tensor(contrast_t_anc[c_idx], dtype=torch.float32, device=DEVICE)
                t_neg = torch.as_tensor(contrast_t_neg[c_idx], dtype=torch.float32, device=DEVICE)

                # Single joint forward pass over 96 short sentences
                z_all = encode_texts(model, clust_texts + anc_texts + neg_texts, SENT_MAX_LENGTH)
                n_cl = len(clust_texts)
                n_cp = CLS_CONTRAST_PAIRS_PER_BATCH
                z_clust = z_all[:n_cl]
                z_anc = z_all[n_cl : n_cl + n_cp]
                z_neg = z_all[n_cl + n_cp :]

                # Natural sentences only (72 texts: 48 cluster + 24 anchors)
                z_nat = torch.cat([z_clust, z_anc], dim=0)
                t_nat = torch.cat([t_clust, t_anc], dim=0)

                # 1) Unconstrained Ridge subspace alignment on natural sentences
                pred_t_nat = F.normalize(proj_head(z_nat.float()), p=2, dim=-1)
                loss_feat = (1.0 - (pred_t_nat * t_nat).sum(dim=-1)).mean()

                # 2) Clean full-Jasper relational KD on natural sentences
                loss_rel = cls_relational_kd_loss(z_nat, t_nat, student_temp=0.07, teacher_temp=0.10)

                # 3) Mid-PCA pragmatic SupCon
                loss_supcon = cls_supervised_contrastive_loss(z_clust, labels_t, temperature=0.07)

                # 4) Smooth teacher-guided difference vector direction alignment (dz || dt)
                dz_proj = F.normalize(proj_head((z_anc - z_neg).float()), p=2, dim=-1, eps=1e-4)
                dt_true = F.normalize((t_anc - t_neg).float(), p=2, dim=-1, eps=1e-4)
                loss_diff_dir = (1.0 - (dz_proj * dt_true).sum(dim=-1)).mean()

                # 5) Controlled angular separation targeting ~0.85-0.90
                loss_contrast = F.relu((z_anc * z_neg).sum(dim=-1) - CLS_CONTRAST_MARGIN).mean()

                loss = (
                    CLS_FEAT_ALIGN_WEIGHT * loss_feat
                    + CLS_REL_KD_WEIGHT * loss_rel
                    + CLS_SUPCON_WEIGHT * loss_supcon
                    + CLS_DIFF_DIR_WEIGHT * loss_diff_dir
                    + CLS_CONTRAST_WEIGHT * loss_contrast
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params + proj_params, GRAD_CLIP_NORM)
                optimizer.step()
                scheduler.step()
                global_step += 1
                loss_window.append(float(loss.detach().item()))

                if global_step % EVAL_EVERY_STEPS == 0:
                    metrics = evaluate_lora_classification(model, proj_head=proj_head)
                    history.append({"step": global_step, "loss": float(np.mean(loss_window)), **metrics})
                    loss_window.clear()
                    table.update(pd.DataFrame(history))
                    if metrics["primary_score"] > best_score:
                        best_score = metrics["primary_score"]
                        best_metrics = metrics.copy()
                        model.save_pretrained(checkpoint_dir, safe_serialization=True)
                    pd.DataFrame(history).to_csv(checkpoint_dir / "train_metrics.csv", index=False)
                    model.train()
                    proj_head.train()

        final_metrics = evaluate_lora_classification(model, proj_head=proj_head)
        history.append({"step": global_step, "loss": float(np.mean(loss_window)) if loss_window else np.nan, **final_metrics})
        if final_metrics["primary_score"] > best_score:
            best_score = final_metrics["primary_score"]
            best_metrics = final_metrics.copy()
            model.save_pretrained(checkpoint_dir, safe_serialization=True)
        pd.DataFrame(history).to_csv(checkpoint_dir / "train_metrics.csv", index=False)
        del model, proj_head, optimizer, scheduler
        free_gpu_pools()


        export_best_adapter(
            adapter_name,
            checkpoint_dir,
            adapter_dir,
            "Unsupervised Classification with Jasper feature alignment, relational distillation, mid-spectrum pseudo-cluster SupCon, difference-direction alignment and controlled angular contrast.",
            best_score,
        )
        summary = {"adapter": adapter_name, **best_metrics}
        log_train(adapter_name, f"finished | best_validation_score={best_score:.6f}")
        return summary

_FINTAGCL_DEFINED_NAMES = ['CLS_ALPHA', 'CLS_CLUSTERS_PER_BATCH', 'CLS_CONTRAST_MARGIN', 'CLS_CONTRAST_PAIRS_PER_BATCH', 'CLS_CONTRAST_WEIGHT', 'CLS_DIFF_DIR_WEIGHT', 'CLS_DROPOUT', 'CLS_EPOCHS', 'CLS_FEAT_ALIGN_WEIGHT', 'CLS_LORA_LR', 'CLS_MAX_STEPS', 'CLS_PROJ_LR', 'CLS_RANK', 'CLS_REL_KD_WEIGHT', 'CLS_SUPCON_WEIGHT', 'CLS_WARMUP_RATIO', '_ridge_linear_probe_accuracy', 'cls_relational_kd_loss', 'cls_supervised_contrastive_loss', 'evaluate_lora_classification', 'fit_ridge_projection_head', 'train_lora_classification']
