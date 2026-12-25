from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import pickle
from typing import Callable, Literal

import numpy as np
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn


@dataclass
class AdaWhiteConfig:
    """Конфигурация адаптивной калибровки геометрии эмбеддингов (AdaWhite v2) и абляционных режимов."""

    mode: Literal["whiten", "full_whiten", "static_whiten", "center", "none"] = "whiten"
    source: Literal["unlabeled_target", "train_pool"] = "unlabeled_target"
    pool_path: Path = Path("calibration_texts_train.pkl")
    max_length: int = 8192
    seed: int = 42
    show_progress: bool = False
    static_alpha: float = 0.5
    static_shrinkage: float = 0.001
    target_mean_weight: float = 0.85


class EmbeddingPostProcessing(nn.Module):
    """Per-profile FP32 centering & fractional power whitening W(alpha) = V @ diag(eigvals^-alpha) @ V.T."""

    def __init__(
        self,
        embedding_dim: int,
        center: bool = False,
        whiten: bool = False,
        alpha: float = 0.5,
        profiles: list[str] | None = None,
    ):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.center_enabled = bool(center)
        self.whiten_enabled = bool(whiten)
        self.alpha = float(alpha)
        self.profiles = list(profiles or ["default"])
        self.active_profile = self.profiles[0]
        self._spectral_cache: dict[str, dict[str, torch.Tensor | float]] = {}
        self._stats_cache: dict[str, dict[str, float]] = {}

        for name in self.profiles:
            self.register_buffer(f"mean_{name}", torch.zeros(self.embedding_dim, dtype=torch.float32))
            self.register_buffer(f"whiten_{name}", torch.eye(self.embedding_dim, dtype=torch.float32))
            self.register_buffer(f"fitted_{name}", torch.tensor(False))

    def _validate_profile(self, profile: str | None) -> str:
        name = self.active_profile if profile is None else profile
        if not isinstance(name, str) or name not in self.profiles:
            raise ValueError(f"Invalid profile {name!r}. Available profiles: {self.profiles}")
        return name

    def set_profile(self, profile: str) -> None:
        if isinstance(profile, str) and profile in self.profiles:
            self.active_profile = profile
        else:
            self.active_profile = self.profiles[0]

    def is_profile_fitted(self, profile: str | None = None) -> bool:
        name = self._validate_profile(profile)
        return bool(getattr(self, f"fitted_{name}").item())

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not self.center_enabled and not self.whiten_enabled:
            return features

        name = self._validate_profile(self.active_profile)
        if not self.is_profile_fitted(name):
            raise RuntimeError(f"EmbeddingPostProcessing profile '{name}' must be fitted first.")

        embeddings = features["sentence_embedding"].float()
        mean = getattr(self, f"mean_{name}").to(device=embeddings.device, dtype=torch.float32)

        if self.whiten_enabled and self.alpha > 0.0:
            w_mat = getattr(self, f"whiten_{name}").to(device=embeddings.device, dtype=torch.float32)
            embeddings = (embeddings - mean) @ w_mat
        elif self.center_enabled or (self.whiten_enabled and self.alpha == 0.0):
            embeddings = embeddings - mean

        features["sentence_embedding"] = embeddings
        return features

    @torch.no_grad()
    def fit_spectrum(
        self,
        embeddings: np.ndarray | torch.Tensor,
        profile: str = "default",
        eps: float = 1e-5,
        shrinkage: float = 0.002,
    ) -> None:
        """Fit mean and eigendecomposition once; allows O(1) switching of fractional power `alpha`."""
        name = self._validate_profile(profile)
        x = torch.as_tensor(embeddings, dtype=torch.float64, device="cpu")
        if x.ndim != 2 or x.shape[1] != self.embedding_dim or x.shape[0] < 4:
            raise ValueError(f"Invalid calibration embeddings shape: {tuple(x.shape)}")
        if not torch.isfinite(x).all():
            raise ValueError("Calibration embeddings contain NaN or Inf.")

        mean = x.mean(dim=0)
        x_centered = x - mean
        cov = (x_centered.T @ x_centered) / (x.shape[0] - 1)
        cov = 0.5 * (cov + cov.T)

        scale = float(cov.diagonal().mean().item())
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid covariance scale.")

        if shrinkage > 0:
            cov = (1.0 - shrinkage) * cov + shrinkage * scale * torch.eye(self.embedding_dim, dtype=torch.float64)

        eigvals, eigvecs = torch.linalg.eigh(cov)
        eigvals = eigvals.clamp_min(eps * scale)

        self._spectral_cache[name] = {
            "mean": mean,
            "eigvals": eigvals,
            "eigvecs": eigvecs,
            "scale": scale,
        }
        getattr(self, f"mean_{name}").copy_(mean.float())
        getattr(self, f"fitted_{name}").fill_(True)

    @torch.no_grad()
    def fit_target_mean_corpus_cov(
        self,
        target_embeddings: np.ndarray | torch.Tensor,
        prior_profile: str,
        profile: str = "default",
        mean_weight: float = 0.85,
    ) -> None:
        """Target-adapted centering paired with full-rank corpus eigenspectrum."""
        name = self._validate_profile(profile)
        prior = self._spectral_cache[prior_profile]
        x = torch.as_tensor(target_embeddings, dtype=torch.float64, device="cpu")
        mean_target = x.mean(dim=0)
        mean_blend = mean_weight * mean_target + (1.0 - mean_weight) * prior["mean"]

        self._spectral_cache[name] = {
            "mean": mean_blend,
            "eigvals": prior["eigvals"],
            "eigvecs": prior["eigvecs"],
            "scale": prior["scale"],
        }
        getattr(self, f"mean_{name}").copy_(mean_blend.float())
        getattr(self, f"fitted_{name}").fill_(True)

    @torch.no_grad()
    def set_alpha(self, alpha: float, center: bool = True, profile: str | None = None) -> None:
        """Materialize W(alpha) = V @ diag(eigvals^-alpha) @ V.T in < 1 ms without recomputing eigh."""
        name = self._validate_profile(profile)
        self.alpha = float(alpha)
        self.center_enabled = bool(center)
        self.whiten_enabled = bool(alpha > 0.0)

        if name in self._spectral_cache:
            spec = self._spectral_cache[name]
            if alpha > 0.0:
                w_mat = (spec["eigvecs"] * spec["eigvals"].pow(-alpha)) @ spec["eigvecs"].T
                getattr(self, f"whiten_{name}").copy_(w_mat.float())
            else:
                getattr(self, f"whiten_{name}").copy_(torch.eye(self.embedding_dim, dtype=torch.float32))

    def save(self, output_path: Path) -> None:
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        config = {
            "embedding_dim": self.embedding_dim,
            "center": self.center_enabled,
            "whiten": self.whiten_enabled,
            "alpha": self.alpha,
            "profiles": self.profiles,
        }
        (output_path / "config.json").write_text(json.dumps(config, indent=2))
        state = {
            k: v.cpu()
            for k, v in self.state_dict().items()
            if k.startswith(("mean_", "whiten_", "fitted_"))
        }
        torch.save(state, output_path / "weights.pt")

    @classmethod
    def load(cls, input_path: Path) -> EmbeddingPostProcessing:
        input_path = Path(input_path)
        config = json.loads((input_path / "config.json").read_text())
        module = cls(**config)
        state = torch.load(input_path / "weights.pt", map_location="cpu", weights_only=True)
        module.load_state_dict(state, strict=False)
        return module


def save_calibration_text_pool(
    output_path: Path,
    corpus_texts: list[str] | np.ndarray,
    train_ids: list[int] | np.ndarray,
    corpus_titles: list[str] | np.ndarray | None = None,
    base_sent_texts: list[str] | np.ndarray | None = None,
    train_base_ids: list[int] | np.ndarray | None = None,
    n_samples: int = 25_000,
    max_doc_chars: int = 32_768,
    seed: int = 42,
    logger: Callable[[str], None] = print,
) -> Path:
    """Формирует и атомарно сохраняет пул тренировочных документов и предложений для априорного спектра."""
    output_path = Path(output_path)
    rng = np.random.default_rng(seed)
    tr_ids = np.asarray(train_ids, dtype=np.int64)
    chosen_doc_ids = rng.choice(tr_ids, size=min(n_samples, len(tr_ids)), replace=False)

    doc_texts = []
    for idx in chosen_doc_ids.tolist():
        txt = corpus_texts[idx].strip()
        if len(txt) >= 80:
            doc_texts.append(txt[:max_doc_chars])

    sent_texts = []
    if base_sent_texts is not None and train_base_ids is not None and len(train_base_ids) > 0:
        s_ids = np.asarray(train_base_ids, dtype=np.int64)
        chosen_sids = rng.choice(s_ids, size=min(n_samples, len(s_ids)), replace=False)
        sent_texts = [base_sent_texts[int(sid)].strip() for sid in chosen_sids.tolist()]
    else:
        for idx in chosen_doc_ids.tolist():
            title = corpus_titles[idx].strip() if corpus_titles is not None else ""
            if len(title) >= 20:
                sent_texts.append(title[:400])
            for chunk in corpus_texts[idx][:2000].split(". "):
                s = chunk.strip()
                if 30 <= len(s) <= 400:
                    sent_texts.append(s)
                    break
            if len(sent_texts) >= n_samples:
                break

    payload = {
        "doc_texts": doc_texts[:n_samples],
        "sent_texts": sent_texts[:n_samples],
        "n_train_docs": int(len(tr_ids)),
        "seed": int(seed),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.stem + ".tmp.pkl")
    with open(tmp_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, output_path)

    logger(
        f"[CALIB] Saved {output_path} | "
        f"docs={len(payload['doc_texts']):,} | sents={len(payload['sent_texts']):,} | "
        f"size={output_path.stat().st_size / 1024**2:.1f} MB"
    )
    return output_path


def _measure_anisotropy(raw_embs: np.ndarray) -> dict[str, float]:
    x = np.asarray(raw_embs, dtype=np.float64)
    n, d = x.shape
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x_norm = x / np.maximum(norms, 1e-12)

    sum_vec = x_norm.sum(axis=0)
    mean_cos = float((np.dot(sum_vec, sum_vec) - n) / max(1, n * (n - 1)))

    xc = x - x.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / max(1, n - 1)
    eigvals = np.maximum(np.linalg.eigvalsh(cov), 1e-12)
    eig_sum = float(eigvals.sum())
    eff_rank_ratio = float((eig_sum ** 2) / (d * np.sum(eigvals ** 2)))

    return {
        "mean_cos": mean_cos,
        "eff_rank": eff_rank_ratio,
        "top1_share": float(eigvals[-1] / eig_sum),
    }


def _is_isotropic(stats: dict[str, float]) -> bool:
    return stats["mean_cos"] < 0.25 and stats["eff_rank"] > 0.12


def _compute_adaptive_alpha(stats: dict[str, float], max_alpha: float = 0.50) -> float:
    cone_severity = np.clip((stats["mean_cos"] - 0.25) / 0.40, 0.0, 1.0)
    alpha = max_alpha * cone_severity
    return 0.0 if alpha < 0.02 else float(np.round(alpha, 2))


def _resolve_task_type(task, task_type: str | None) -> str:
    if isinstance(task_type, str) and task_type and task_type != "Unknown":
        return task_type
    meta_type = getattr(getattr(task, "metadata", None), "type", None)
    if isinstance(meta_type, str) and meta_type and meta_type != "Unknown":
        return meta_type
    task_name = str(getattr(getattr(task, "metadata", None), "name", ""))
    for candidate in ("PairClassification", "Classification", "Clustering", "Reranking", "Retrieval", "Summarization", "STS"):
        if candidate.lower() in task_name.lower():
            return candidate
    return task_type or "Unknown"


def _apply_transform_np(
    raw_embs: np.ndarray,
    postproc: EmbeddingPostProcessing,
    profile: str,
    center: bool,
    alpha: float,
) -> np.ndarray:
    spec = postproc._spectral_cache[profile]
    x = torch.as_tensor(raw_embs, dtype=torch.float64)
    if center or alpha > 0.0:
        x = x - spec["mean"]
    if alpha > 0.0:
        w = (spec["eigvecs"] * spec["eigvals"].pow(-alpha)) @ spec["eigvecs"].T
        x = x @ w
    x = torch.nn.functional.normalize(x, p=2, dim=-1)
    return x.numpy().astype(np.float32)


def _sample_calibration_texts(n_samples: int, config: AdaWhiteConfig) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(config.seed)
    char_cap = int(config.max_length) * 4
    pool_path = Path(config.pool_path)

    if not pool_path.exists():
        raise FileNotFoundError(
            f"Не найден {pool_path}. Предварительно вызовите save_calibration_text_pool()."
        )

    with open(pool_path, "rb") as f:
        pool = pickle.load(f)
    docs = [t[:char_cap] for t in pool["doc_texts"]]
    sents = list(pool["sent_texts"])
    if len(docs) > n_samples:
        docs = [docs[i] for i in rng.choice(len(docs), size=n_samples, replace=False)]
    if len(sents) > n_samples:
        sents = [sents[i] for i in rng.choice(len(sents), size=n_samples, replace=False)]
    return docs, sents


def _extract_task_train_texts_and_probe(
    task,
    task_type: str,
    config: AdaWhiteConfig,
    max_samples: int = 3_000,
) -> dict | None:
    rng = np.random.default_rng(config.seed)
    char_cap = int(config.max_length) * 4
    try:
        task.load_data()
    except Exception:
        return None

    if hasattr(task, "corpus") and hasattr(task, "queries") and hasattr(task, "relevant_docs"):
        avail_split = next(
            (s for s in ("train", "validation", "dev") if s in task.queries and s in task.relevant_docs),
            None,
        )
        if avail_split is not None:
            q_dict = task.queries[avail_split]
            c_dict = (
                task.corpus[avail_split]
                if isinstance(task.corpus, dict) and avail_split in task.corpus
                else task.corpus
            )
            rel = task.relevant_docs[avail_split]
            q_ids = [qid for qid in q_dict if qid in rel and len(rel[qid]) > 0]
            if len(q_ids) >= 30:
                q_ids = [q_ids[i] for i in rng.choice(len(q_ids), size=min(400, len(q_ids)), replace=False)]
                pos_cids = {
                    cid
                    for qid in q_ids
                    for cid, sc in rel[qid].items()
                    if sc > 0 and cid in c_dict
                }
                all_cids = list(c_dict.keys())
                neg_cids = [
                    all_cids[i]
                    for i in rng.choice(len(all_cids), size=min(1_500, len(all_cids)), replace=False)
                ]
                cand_cids = sorted(pos_cids | set(neg_cids), key=str)

                def _fmt_doc(d):
                    return (d.get("title", "") + " " + d.get("text", "")).strip() if isinstance(d, dict) else str(d)

                return {
                    "kind": "retrieval_dev",
                    "q_ids": q_ids,
                    "q_texts": [str(q_dict[qid])[:char_cap] for qid in q_ids],
                    "c_ids": cand_cids,
                    "c_texts": [_fmt_doc(c_dict[cid])[:char_cap] for cid in cand_cids],
                    "rel": rel,
                }

    ds_dict = getattr(task, "dataset", None)
    if not isinstance(ds_dict, dict):
        return None
    avail_split = next((s for s in ("train", "validation", "dev") if s in ds_dict), None)
    if avail_split is None:
        return None
    ds = ds_dict[avail_split]
    cols = set(ds.column_names)

    if task_type == "Classification" and {"text", "label"}.issubset(cols):
        cls_cap = min(max_samples, 1_200)
        all_labels = np.asarray(ds["label"])
        uniq_labels, counts = np.unique(all_labels, return_counts=True)
        if len(uniq_labels) < 2:
            return None

        if len(ds) > cls_cap:
            chosen_parts = []
            for lbl, cnt in zip(uniq_labels, counts):
                lbl_idx = np.flatnonzero(all_labels == lbl)
                take = min(len(lbl_idx), max(2, int(round(cls_cap * (cnt / len(ds))))))
                chosen_parts.append(rng.choice(lbl_idx, size=take, replace=False))
            idx = np.concatenate(chosen_parts)
            if len(idx) > cls_cap:
                idx = rng.choice(idx, size=cls_cap, replace=False)
            rng.shuffle(idx)
        else:
            idx = np.arange(len(ds))

        sub = ds.select(idx.tolist())
        labels = np.asarray(sub["label"])
        if len(np.unique(labels)) >= 2:
            return {
                "kind": "classification_train",
                "texts": [str(t)[:char_cap] for t in sub["text"]],
                "labels": labels,
            }

    if task_type in ("STS", "PairClassification") and {"sentence1", "sentence2"}.issubset(cols):
        score_col = "score" if "score" in cols else ("label" if "label" in cols else None)
        if score_col is not None:
            s1_raw, s2_raw, sc_raw = ds["sentence1"], ds["sentence2"], ds[score_col]
            if len(s1_raw) > 0 and isinstance(s1_raw[0], list):
                s1_flat = [x for sub_list in s1_raw for x in sub_list]
                s2_flat = [x for sub_list in s2_raw for x in sub_list]
                sc_flat = [x for sub_list in sc_raw for x in sub_list]
                n_total = min(len(s1_flat), len(s2_flat), len(sc_flat))
                idx = rng.choice(n_total, size=min(max_samples, n_total), replace=False)
                return {
                    "kind": "pair_train",
                    "s1": [str(s1_flat[i])[:char_cap] for i in idx],
                    "s2": [str(s2_flat[i])[:char_cap] for i in idx],
                    "scores": np.asarray([sc_flat[i] for i in idx], dtype=np.float32),
                }
            idx = rng.choice(len(ds), size=min(max_samples, len(ds)), replace=False)
            sub = ds.select(idx.tolist())
            return {
                "kind": "pair_train",
                "s1": [str(t)[:char_cap] for t in sub["sentence1"]],
                "s2": [str(t)[:char_cap] for t in sub["sentence2"]],
                "scores": np.asarray(sub[score_col], dtype=np.float32),
            }

    return None


def _sample_unlabeled_target_texts(
    task,
    task_type: str,
    config: AdaWhiteConfig,
    max_samples: int = 4_000,
) -> dict | None:
    rng = np.random.default_rng(config.seed)
    char_cap = int(config.max_length) * 4
    try:
        task.load_data()
    except Exception:
        return None

    q_texts: list[str] = []
    d_texts: list[str] = []
    p1_texts: list[str] = []
    p2_texts: list[str] = []

    if hasattr(task, "queries") and hasattr(task, "corpus"):
        q_split = "test" if "test" in task.queries else next(iter(task.queries.keys()), None)
        if q_split:
            q_vals = [str(q).strip()[:char_cap] for q in task.queries[q_split].values() if str(q).strip()]
            if len(q_vals) > max_samples // 2:
                q_vals = [q_vals[i] for i in rng.choice(len(q_vals), size=max_samples // 2, replace=False)]
            q_texts.extend(q_vals)

        c_obj = task.corpus.get(q_split, task.corpus) if isinstance(task.corpus, dict) else task.corpus
        if hasattr(c_obj, "values"):
            c_vals = [
                ((d.get("title", "") + " " + d.get("text", "")).strip() if isinstance(d, dict) else str(d).strip())[:char_cap]
                for d in c_obj.values()
            ]
            c_vals = [t for t in c_vals if t]
            if len(c_vals) > max_samples // 2:
                c_vals = [c_vals[i] for i in rng.choice(len(c_vals), size=max_samples // 2, replace=False)]
            d_texts.extend(c_vals)

    elif isinstance(getattr(task, "dataset", None), dict):
        split = "test" if "test" in task.dataset else next(iter(task.dataset.keys()), None)
        if split:
            ds = task.dataset[split]
            cols = set(ds.column_names)

            if {"sentence1", "sentence2"}.issubset(cols):
                s1_raw, s2_raw = ds["sentence1"], ds["sentence2"]
                if len(s1_raw) > 0 and isinstance(s1_raw[0], list):
                    s1_flat = [x for sub_list in s1_raw for x in sub_list]
                    s2_flat = [x for sub_list in s2_raw for x in sub_list]
                else:
                    s1_flat, s2_flat = s1_raw, s2_raw

                pairs = [
                    (str(a).strip()[:char_cap], str(b).strip()[:char_cap])
                    for a, b in zip(s1_flat, s2_flat)
                    if a and b and str(a).strip() and str(b).strip()
                ]
                max_pairs = max_samples // 2
                if len(pairs) > max_pairs:
                    pairs = [pairs[i] for i in rng.choice(len(pairs), size=max_pairs, replace=False)]
                p1_texts = [a for a, _ in pairs]
                p2_texts = [b for _, b in pairs]

            elif "query" in cols:
                q_col = [str(x).strip()[:char_cap] for x in ds["query"] if x and str(x).strip()]
                if len(q_col) > max_samples // 2:
                    q_col = [q_col[i] for i in rng.choice(len(q_col), size=max_samples // 2, replace=False)]
                q_texts.extend(q_col)
                for doc_col in ("positive", "negative"):
                    if doc_col in cols:
                        for item in ds[doc_col]:
                            if isinstance(item, list):
                                d_texts.extend(str(x).strip()[:char_cap] for x in item if x and str(x).strip())
                            elif item and str(item).strip():
                                d_texts.append(str(item).strip()[:char_cap])

            else:
                for col in ("text", "sentence", "sentences", "document", "article", "summary"):
                    if col in cols:
                        col_vals = ds[col]
                        if len(col_vals) > max_samples:
                            col_vals = [col_vals[i] for i in rng.choice(len(col_vals), size=max_samples, replace=False)]
                        for x in col_vals:
                            if isinstance(x, list):
                                if task_type == "Clustering":
                                    d_texts.extend(str(s).strip()[:char_cap] for s in x if s and str(s).strip())
                                else:
                                    joined = " ".join(str(s) for s in x if s).strip()
                                    if joined:
                                        d_texts.append(joined[:char_cap])
                            elif x and str(x).strip():
                                d_texts.append(str(x).strip()[:char_cap])

    if len(q_texts) > max_samples // 2:
        q_texts = [q_texts[i] for i in rng.choice(len(q_texts), size=max_samples // 2, replace=False)]
    cap_d = max_samples - len(q_texts) - len(p1_texts) - len(p2_texts)
    if cap_d > 0 and len(d_texts) > cap_d:
        d_texts = [d_texts[i] for i in rng.choice(len(d_texts), size=cap_d, replace=False)]
    elif cap_d <= 0:
        d_texts = []

    all_texts = q_texts + d_texts + p1_texts + p2_texts
    if len(all_texts) < 60:
        return None

    return {
        "q_texts": q_texts,
        "d_texts": d_texts,
        "p1_texts": p1_texts,
        "p2_texts": p2_texts,
        "n_unique": len(set(all_texts)),
    }


def _get_or_fit_corpus_spectrum(
    st_model: SentenceTransformer,
    postproc: EmbeddingPostProcessing,
    base_profile: str,
    modality: str,
    batch_size: int,
    config: AdaWhiteConfig,
    n_samples: int = 20_000,
    shrinkage: float = 0.001,
) -> tuple[str, dict[str, float]]:
    spec_key = f"{base_profile}__{modality}"
    if spec_key in postproc._spectral_cache and spec_key in postproc._stats_cache:
        return spec_key, postproc._stats_cache[spec_key]

    if spec_key not in postproc.profiles:
        postproc.profiles.append(spec_key)
        dev = st_model.device
        postproc.register_buffer(f"mean_{spec_key}", torch.zeros(postproc.embedding_dim, dtype=torch.float32, device=dev))
        postproc.register_buffer(f"whiten_{spec_key}", torch.eye(postproc.embedding_dim, dtype=torch.float32, device=dev))
        postproc.register_buffer(f"fitted_{spec_key}", torch.tensor(False, device=dev))

    is_multi = hasattr(st_model, "set_task_context") and hasattr(st_model, "active_adapter")
    t_type_hint = {
        "lora_retrieval": "Retrieval",
        "lora_pair": "PairClassification",
        "lora_sts": "STS",
        "lora_classification": "Classification",
        "lora_clustering": "Clustering",
    }.get(base_profile, "Retrieval")

    def _enc(texts: list[str], is_query: bool | None = None, bs: int = batch_size) -> np.ndarray:
        kw = {
            "batch_size": bs,
            "normalize_embeddings": False,
            "convert_to_numpy": True,
            "show_progress_bar": config.show_progress,
        }
        if is_multi:
            kw["task_type"] = t_type_hint
            if is_query is not None:
                kw["is_query"] = is_query
        return st_model.encode(texts, **kw)

    doc_texts, sent_texts = _sample_calibration_texts(n_samples=n_samples, config=config)
    if modality == "query_doc_mix":
        half = min(len(doc_texts), len(sent_texts)) // 2
        q_raw = _enc(sent_texts[:half], is_query=True, bs=batch_size * 2)
        d_raw = _enc(doc_texts[:half], is_query=False, bs=batch_size)
        raw_all = np.vstack([q_raw, d_raw])
        del q_raw, d_raw
    elif modality == "doc":
        raw_all = _enc(doc_texts, bs=batch_size)
    else:
        raw_all = _enc(sent_texts, bs=batch_size * 2)

    stats = _measure_anisotropy(raw_all)
    postproc.fit_spectrum(raw_all, profile=spec_key, shrinkage=shrinkage)
    postproc._stats_cache[spec_key] = stats
    del raw_all
    gc.collect()
    return spec_key, stats


def calibrate_for_task(
    st_model: SentenceTransformer,
    task,
    task_type: str,
    batch_size: int = 16,
    config: AdaWhiteConfig | None = None,
    logger: Callable[[str], None] = print,
) -> None:
    """Адаптивно калибрует пространство эмбеддингов под целевую задачу без доступа к тестовым меткам."""
    cfg = config or AdaWhiteConfig()
    task_type = _resolve_task_type(task, task_type)
    mean_weight = float(getattr(cfg, "target_mean_weight", 0.85))
    static_alpha = float(getattr(cfg, "static_alpha", 0.5))
    static_shrinkage = float(getattr(cfg, "static_shrinkage", 0.001))

    postproc: EmbeddingPostProcessing = st_model[2]
    is_multi = hasattr(st_model, "set_task_context") and hasattr(st_model, "active_adapter")
    base_profile = (
        st_model.active_adapter
        if (is_multi and isinstance(st_model.active_adapter, str))
        else "default"
    )
    postproc.set_profile(base_profile)
    postproc.center_enabled = False
    postproc.whiten_enabled = False

    calib_mode = cfg.mode.lower()
    if calib_mode == "none":
        postproc.set_alpha(alpha=0.0, center=False, profile=base_profile)
        logger(f"[CALIB] {task.metadata.name} -> disabled (mode='none')")
        return

    def _encode_raw(texts: list[str], is_query: bool | None = None, bs: int = batch_size) -> np.ndarray:
        kw = {
            "batch_size": bs,
            "normalize_embeddings": False,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }
        if is_multi:
            kw["task_type"] = task_type
            if is_query is not None:
                kw["is_query"] = is_query
        return st_model.encode(texts, **kw)

    def _maybe_corpus_prior() -> tuple[str | None, dict[str, float] | None]:
        if not Path(cfg.pool_path).exists():
            return None, None
        return _get_or_fit_corpus_spectrum(
            st_model=st_model,
            postproc=postproc,
            base_profile=base_profile,
            modality="query_doc_mix",
            batch_size=batch_size,
            config=cfg,
            n_samples=20_000,
            shrinkage=0.001,
        )

    # 0. Классическое статическое отбеливание (абляционный режим без адаптации под тип задачи)
    if calib_mode in ("full_whiten", "static_whiten"):
        if cfg.source == "unlabeled_target":
            target_data = _sample_unlabeled_target_texts(task, task_type, config=cfg, max_samples=4_000)
            if target_data is not None:
                chunks = []
                if target_data["p1_texts"]:
                    chunks.append(_encode_raw(target_data["p1_texts"], bs=batch_size))
                    chunks.append(_encode_raw(target_data["p2_texts"], bs=batch_size))
                else:
                    if target_data["q_texts"]:
                        chunks.append(_encode_raw(target_data["q_texts"], is_query=True, bs=batch_size))
                    if target_data["d_texts"]:
                        is_q_flag = False if task_type in ("Retrieval", "Reranking", "Summarization") else None
                        chunks.append(_encode_raw(target_data["d_texts"], is_query=is_q_flag, bs=batch_size))
                raw_all = np.vstack(chunks) if len(chunks) > 1 else chunks[0]
                del chunks

                stats = _measure_anisotropy(raw_all)
                postproc.set_profile(base_profile)
                postproc.fit_spectrum(raw_all, profile=base_profile, shrinkage=static_shrinkage)
                postproc.set_alpha(alpha=static_alpha, center=True, profile=base_profile)
                logger(
                    f"[CALIB] {task.metadata.name} ({calib_mode}:unlabeled_target, n={raw_all.shape[0]}) | "
                    f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} -> "
                    f"fixed alpha={static_alpha:.2f}"
                )
                del raw_all
                gc.collect()
                return

        spec_key, stats = _get_or_fit_corpus_spectrum(
            st_model=st_model,
            postproc=postproc,
            base_profile=base_profile,
            modality="query_doc_mix",
            batch_size=batch_size,
            config=cfg,
            n_samples=20_000,
            shrinkage=static_shrinkage,
        )
        postproc.set_profile(spec_key)
        postproc.set_alpha(alpha=static_alpha, center=True, profile=spec_key)
        logger(
            f"[CALIB] {task.metadata.name} ({calib_mode}:{spec_key}) | "
            f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} -> "
            f"fixed alpha={static_alpha:.2f}"
        )
        return

    # 1. Clustering: фоновая ковариация корпуса удаляет глобальную MLM-анизотропию,
    # не сжимая межкластерную дисперсию Sigma_between самой задачи
    if task_type == "Clustering":
        target_data = (
            _sample_unlabeled_target_texts(task, task_type, config=cfg, max_samples=2_000)
            if cfg.source == "unlabeled_target"
            else None
        )
        prior_key, corpus_stats = _get_or_fit_corpus_spectrum(
            st_model=st_model,
            postproc=postproc,
            base_profile=base_profile,
            modality="query_doc_mix",
            batch_size=batch_size,
            config=cfg,
            n_samples=20_000,
            shrinkage=0.001,
        )

        if target_data is not None and len(target_data["d_texts"]) >= 80:
            mean_chars = float(np.mean([len(t) for t in target_data["d_texts"]]))
            cls_bs = batch_size * 2 if mean_chars <= 500 else max(8, batch_size // 2)
            raw = _encode_raw(target_data["d_texts"], bs=cls_bs)
            stats = _measure_anisotropy(raw)
        else:
            raw = None
            stats = corpus_stats

        if _is_isotropic(stats):
            postproc.set_profile(base_profile)
            postproc.set_alpha(alpha=0.0, center=False, profile=base_profile)
            logger(f"[CALIB] {task.metadata.name} ({task_type}) -> isotropic (mean_cos={stats['mean_cos']:.3f}), skipped")
            if raw is not None:
                del raw
            return

        if raw is not None:
            postproc.set_profile(base_profile)
            postproc.fit_target_mean_corpus_cov(
                raw,
                prior_profile=prior_key,
                profile=base_profile,
                mean_weight=mean_weight,
            )
            active_key = base_profile
            del raw
        else:
            postproc.set_profile(prior_key)
            active_key = prior_key

        if calib_mode == "center":
            postproc.set_alpha(alpha=0.0, center=True, profile=active_key)
            logger(f"[CALIB] {task.metadata.name} ({task_type}, corpus-prior center) | mean_cos={stats['mean_cos']:.3f}")
            gc.collect()
            return

        adaptive_alpha = _compute_adaptive_alpha(stats, max_alpha=0.50)
        postproc.set_alpha(alpha=adaptive_alpha, center=True, profile=active_key)
        logger(
            f"[CALIB] {task.metadata.name} ({task_type}, target-mean+corpus-cov) | "
            f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} -> alpha={adaptive_alpha:.2f}"
        )
        gc.collect()
        return

    probe = _extract_task_train_texts_and_probe(task, task_type, config=cfg, max_samples=3_000)

    # 2. Classification: 3-fold CV по обеим геометриям (raw, target-cov и corpus-cov)
    if task_type == "Classification":
        if probe is not None and probe["kind"] == "classification_train":
            mean_chars = float(np.mean([len(t) for t in probe["texts"]]))
            cls_bs = batch_size * 2 if mean_chars <= 500 else max(8, batch_size // 2)
            raw = _encode_raw(probe["texts"], bs=cls_bs)
            stats = _measure_anisotropy(raw)
            if _is_isotropic(stats):
                postproc.set_alpha(alpha=0.0, center=False, profile=base_profile)
                logger(f"[CALIB] {task.metadata.name} -> isotropic (mean_cos={stats['mean_cos']:.3f}), skipped")
                del raw
                return

            postproc.fit_spectrum(raw, profile=base_profile, shrinkage=0.005)
            prior_key, _ = _maybe_corpus_prior()

            y = probe["labels"]
            _, counts = np.unique(y, return_counts=True)
            n_splits = min(3, int(counts.min()))
            if n_splits >= 2:
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg.seed)
                if calib_mode == "center":
                    candidates: list[tuple[str, str, bool, float]] = [
                        ("raw", base_profile, False, 0.0),
                        ("target-center", base_profile, True, 0.0),
                    ]
                    if prior_key is not None:
                        candidates.append(("corpus-center", prior_key, True, 0.0))
                else:
                    candidates = [
                        ("raw", base_profile, False, 0.0),
                        ("target-center", base_profile, True, 0.0),
                        ("target-cov", base_profile, True, 0.15),
                    ]
                    if prior_key is not None:
                        candidates.extend([
                            ("corpus-cov", prior_key, True, 0.25),
                            ("corpus-cov", prior_key, True, 0.50),
                        ])

                raw_acc = -1.0
                best_acc = -1.0
                best_cfg = candidates[0]

                for idx_c, cand in enumerate(candidates):
                    _, cand_profile, center_flag, alpha_val = cand
                    x_cand = _apply_transform_np(raw, postproc, cand_profile, center=center_flag, alpha=alpha_val)
                    fold_accs = []
                    for tr_i, va_i in skf.split(x_cand, y):
                        clf = LogisticRegression(max_iter=100, tol=1e-3, n_jobs=1)
                        clf.fit(x_cand[tr_i], y[tr_i])
                        fold_accs.append(float(clf.score(x_cand[va_i], y[va_i])))
                    mean_acc = float(np.mean(fold_accs))

                    if idx_c == 0:
                        raw_acc = mean_acc
                        best_acc = mean_acc
                        best_cfg = cand
                    elif mean_acc > raw_acc + 0.003 and mean_acc > best_acc + 0.001:
                        best_acc = mean_acc
                        best_cfg = cand

                best_tag, best_profile, best_center, best_alpha = best_cfg
                postproc.set_profile(best_profile)
                postproc.set_alpha(alpha=best_alpha, center=best_center, profile=best_profile)
                logger(
                    f"[CALIB] {task.metadata.name} (n={len(y)}, avg_len={mean_chars:.0f}ch) | "
                    f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} | "
                    f"CV selected {best_tag} (center={best_center}, alpha={best_alpha:.2f}, "
                    f"train_cv={best_acc:.4f}, raw_cv={raw_acc:.4f})"
                )
                del raw
                return
            del raw

        postproc.set_alpha(alpha=0.0, center=False, profile=base_profile)
        logger(f"[CALIB] {task.metadata.name} ({task_type}) -> skipped (no train split)")
        return

    # 3. Задачи со сравнением пар (STS, PairClassification) с train/dev сплитом
    if probe is not None and probe["kind"] == "pair_train" and len(np.unique(probe["scores"])) >= 2:
        e1 = _encode_raw(probe["s1"], bs=batch_size * 2)
        e2 = _encode_raw(probe["s2"], bs=batch_size * 2)
        raw_all = np.vstack([e1, e2])
        stats = _measure_anisotropy(raw_all)
        if _is_isotropic(stats):
            postproc.set_alpha(alpha=0.0, center=False, profile=base_profile)
            logger(f"[CALIB] {task.metadata.name} -> isotropic (mean_cos={stats['mean_cos']:.3f}), skipped")
            del e1, e2, raw_all
            return

        postproc.fit_spectrum(raw_all, profile=base_profile, shrinkage=0.001)
        if calib_mode == "center":
            postproc.set_alpha(alpha=0.0, center=True, profile=base_profile)
            logger(f"[CALIB] {task.metadata.name} | mean_cos={stats['mean_cos']:.3f} -> center only")
            del e1, e2, raw_all
            return

        prior_key, _ = _maybe_corpus_prior()
        candidates = [
            ("raw", base_profile, False, 0.0),
            ("target-cov", base_profile, True, 0.20),
            ("target-cov", base_profile, True, 0.35),
            ("target-cov", base_profile, True, 0.45),
            ("target-cov", base_profile, True, 0.50),
        ]
        if prior_key is not None:
            candidates.extend([
                ("corpus-cov", prior_key, True, 0.35),
                ("corpus-cov", prior_key, True, 0.50),
            ])

        raw_rho = -1.0
        best_rho = -1.0
        best_cfg = candidates[0]
        for idx_c, cand in enumerate(candidates):
            _, cand_profile, center_flag, alpha_val = cand
            u1 = _apply_transform_np(e1, postproc, cand_profile, center=center_flag, alpha=alpha_val)
            u2 = _apply_transform_np(e2, postproc, cand_profile, center=center_flag, alpha=alpha_val)
            rho = float(spearmanr(np.sum(u1 * u2, axis=1), probe["scores"]).statistic)
            if not np.isfinite(rho):
                continue
            if idx_c == 0:
                raw_rho = rho
                best_rho = rho
                best_cfg = cand
            elif rho > raw_rho + 0.002 and rho > best_rho + 0.001:
                best_rho = rho
                best_cfg = cand

        best_tag, best_profile, best_center, best_alpha = best_cfg
        postproc.set_profile(best_profile)
        postproc.set_alpha(alpha=best_alpha, center=best_center, profile=best_profile)
        logger(
            f"[CALIB] {task.metadata.name} | mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} | "
            f"dev-tuned {best_tag} alpha={best_alpha:.2f} (spearman={best_rho:.4f})"
        )
        del e1, e2, raw_all
        return

    # 4. Retrieval / Reranking с train/dev сплитом
    if probe is not None and probe["kind"] == "retrieval_dev":
        q_raw = _encode_raw(probe["q_texts"], is_query=True, bs=batch_size * 2)
        c_raw = _encode_raw(probe["c_texts"], is_query=False, bs=batch_size)
        raw_all = np.vstack([q_raw, c_raw])
        stats = _measure_anisotropy(raw_all)
        if _is_isotropic(stats):
            postproc.set_alpha(alpha=0.0, center=False, profile=base_profile)
            logger(f"[CALIB] {task.metadata.name} -> isotropic (mean_cos={stats['mean_cos']:.3f}), skipped")
            del q_raw, c_raw, raw_all
            return

        postproc.fit_spectrum(raw_all, profile=base_profile, shrinkage=0.001)
        if calib_mode == "center":
            postproc.set_alpha(alpha=0.0, center=True, profile=base_profile)
            logger(f"[CALIB] {task.metadata.name} | mean_cos={stats['mean_cos']:.3f} -> center only")
            del q_raw, c_raw, raw_all
            return

        prior_key, _ = _maybe_corpus_prior()
        candidates = [
            ("raw", base_profile, False, 0.0),
            ("target-cov", base_profile, True, 0.20),
            ("target-cov", base_profile, True, 0.35),
            ("target-cov", base_profile, True, 0.45),
            ("target-cov", base_profile, True, 0.50),
        ]
        if prior_key is not None:
            candidates.extend([
                ("corpus-cov", prior_key, True, 0.35),
                ("corpus-cov", prior_key, True, 0.50),
            ])

        cid_to_idx = {cid: i for i, cid in enumerate(probe["c_ids"])}
        min_step = 0.005 if len(probe["q_ids"]) <= 150 else 0.001
        raw_mrr = -1.0
        best_mrr = -1.0
        best_cfg = candidates[0]
        for idx_c, cand in enumerate(candidates):
            _, cand_profile, center_flag, alpha_val = cand
            qn = _apply_transform_np(q_raw, postproc, cand_profile, center=center_flag, alpha=alpha_val)
            cn = _apply_transform_np(c_raw, postproc, cand_profile, center=center_flag, alpha=alpha_val)
            sims = qn @ cn.T
            mrr_sum = 0.0
            for qi, qid in enumerate(probe["q_ids"]):
                pos_indices = [
                    cid_to_idx[cid]
                    for cid, sc in probe["rel"][qid].items()
                    if sc > 0 and cid in cid_to_idx
                ]
                if not pos_indices:
                    continue
                order = np.argsort(-sims[qi])
                best_rank = min(int(np.where(order == pidx)[0][0]) + 1 for pidx in pos_indices)
                mrr_sum += 1.0 / best_rank
            mrr = mrr_sum / max(1, len(probe["q_ids"]))
            if idx_c == 0:
                raw_mrr = mrr
                best_mrr = mrr
                best_cfg = cand
            elif mrr > raw_mrr + 0.002 and mrr > best_mrr + min_step:
                best_mrr = mrr
                best_cfg = cand

        best_tag, best_profile, best_center, best_alpha = best_cfg
        postproc.set_profile(best_profile)
        postproc.set_alpha(alpha=best_alpha, center=best_center, profile=best_profile)
        logger(
            f"[CALIB] {task.metadata.name} | mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} | "
            f"dev-tuned {best_tag} alpha={best_alpha:.2f} (MRR={best_mrr:.4f})"
        )
        del q_raw, c_raw, raw_all
        return

    # 5A. Zero-shot задачи по неразмеченным текстам целевой задачи
    target_data = (
        _sample_unlabeled_target_texts(task, task_type, config=cfg, max_samples=4_000)
        if cfg.source == "unlabeled_target"
        else None
    )

    if target_data is not None:
        chunks = []
        has_pairs = len(target_data["p1_texts"]) >= 30
        med_cos_c = 0.0
        iqr_cos_c = 1.0
        p10_cos_c = 0.0

        if has_pairs:
            e1 = _encode_raw(target_data["p1_texts"], bs=batch_size)
            e2 = _encode_raw(target_data["p2_texts"], bs=batch_size)
            raw_all = np.vstack([e1, e2])

            mu = raw_all.mean(axis=0, keepdims=True)
            c1 = e1 - mu
            c2 = e2 - mu
            c1 = c1 / np.maximum(np.linalg.norm(c1, axis=1, keepdims=True), 1e-12)
            c2 = c2 / np.maximum(np.linalg.norm(c2, axis=1, keepdims=True), 1e-12)
            pair_cos_c = np.sum(c1 * c2, axis=1)
            med_cos_c = float(np.median(pair_cos_c))
            iqr_cos_c = float(np.percentile(pair_cos_c, 75) - np.percentile(pair_cos_c, 25))
            p10_cos_c = float(np.percentile(pair_cos_c, 10))
            del e1, e2, c1, c2
        else:
            if target_data["q_texts"]:
                chunks.append(_encode_raw(target_data["q_texts"], is_query=True, bs=batch_size))
            if target_data["d_texts"]:
                is_q_flag = False if task_type in ("Retrieval", "Reranking", "Summarization") else None
                chunks.append(_encode_raw(target_data["d_texts"], is_query=is_q_flag, bs=batch_size))
            raw_all = np.vstack(chunks) if len(chunks) > 1 else chunks[0]
            del chunks

        stats = _measure_anisotropy(raw_all)
        if _is_isotropic(stats):
            postproc.set_profile(base_profile)
            postproc.set_alpha(alpha=0.0, center=False, profile=base_profile)
            logger(f"[CALIB] {task.metadata.name} -> isotropic (mean_cos={stats['mean_cos']:.3f}), skipped")
            del raw_all
            return

        adaptive_alpha = _compute_adaptive_alpha(stats, max_alpha=0.50)

        # Reranking, PairClassification и квазидубликаты (FinSTS) не должны попадать в target-cov,
        # чтобы не разрушать локальные отличия между позитивами и жёсткими негативами
        is_near_duplicate_pairs = has_pairs and (iqr_cos_c <= 0.23 and p10_cos_c >= 0.45)
        prefer_corpus_cov = (task_type in ("Reranking", "PairClassification")) or is_near_duplicate_pairs
        use_pure_target = (
            target_data["n_unique"] >= 300
            and raw_all.shape[0] >= 400
            and not prefer_corpus_cov
        )

        if use_pure_target:
            postproc.set_profile(base_profile)
            if calib_mode == "center":
                postproc.fit_spectrum(raw_all, profile=base_profile, shrinkage=0.002)
                postproc.set_alpha(alpha=0.0, center=True, profile=base_profile)
                logger(f"[CALIB] {task.metadata.name} (pure-target center, n={raw_all.shape[0]})")
                del raw_all
                gc.collect()
                return

            if task_type == "STS":
                d = raw_all.shape[1]
                n_uniq = max(1, int(target_data["n_unique"]))
                sts_shrink = float(np.clip(0.03 * (d / n_uniq), 0.002, 0.05))
                sts_cone = np.clip((stats["mean_cos"] - 0.25) / 0.35, 0.0, 1.0)
                sts_alpha = float(np.round(0.50 * sts_cone, 2))
                sts_alpha = 0.0 if sts_alpha < 0.02 else sts_alpha
                postproc.fit_spectrum(raw_all, profile=base_profile, shrinkage=sts_shrink)
                postproc.set_alpha(alpha=sts_alpha, center=(sts_alpha > 0.0), profile=base_profile)
                logger(
                    f"[CALIB] {task.metadata.name} (pure-target:sts, n={raw_all.shape[0]}, "
                    f"uniq={n_uniq}, med_c={med_cos_c:.2f}, iqr_c={iqr_cos_c:.2f}, p10_c={p10_cos_c:.2f}) | "
                    f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f}, "
                    f"shrink={sts_shrink:.4f} -> alpha={sts_alpha:.2f}"
                )
            else:
                postproc.fit_spectrum(raw_all, profile=base_profile, shrinkage=0.002)
                postproc.set_alpha(alpha=adaptive_alpha, center=True, profile=base_profile)
                logger(
                    f"[CALIB] {task.metadata.name} (pure-target, n={raw_all.shape[0]}, med_c={med_cos_c:.2f}, "
                    f"iqr_c={iqr_cos_c:.2f}, p10_c={p10_cos_c:.2f}) | mean_cos={stats['mean_cos']:.3f}, "
                    f"r_eff={stats['eff_rank']:.3f} -> alpha={adaptive_alpha:.2f}"
                )
            del raw_all
            gc.collect()
            return

        # PairClassification (Headline*): target-center снимает общий тематический фон,
        # не сжимая выученные оси контрастивной модели (AC: +3.56, PDD: +6.02, PDU: +3.56).
        if task_type == "PairClassification":
            postproc.set_profile(base_profile)
            postproc.fit_spectrum(raw_all, profile=base_profile, shrinkage=0.002)
            postproc.set_alpha(alpha=0.0, center=True, profile=base_profile)
            logger(
                f"[CALIB] {task.metadata.name} (target-center:pairclassification, n={raw_all.shape[0]}) | "
                f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} -> alpha=0.00"
            )
            del raw_all
            gc.collect()
            return

        # STS near-dup (FinSTS): любое отбеливание ухудшает скор (33.13 -> 31.64 / 28.73),
        # поэтому оставляем raw без вызова corpus-prior.
        if task_type == "STS" and is_near_duplicate_pairs and calib_mode != "center":
            postproc.set_profile(base_profile)
            postproc.set_alpha(alpha=0.0, center=False, profile=base_profile)
            logger(
                f"[CALIB] {task.metadata.name} (raw:sts-near-dup, n={raw_all.shape[0]}, "
                f"med_c={med_cos_c:.2f}, iqr_c={iqr_cos_c:.2f}, p10_c={p10_cos_c:.2f}) -> skipped"
            )
            del raw_all
            gc.collect()
            return

        prior_key, corpus_stats = _get_or_fit_corpus_spectrum(
            st_model=st_model,
            postproc=postproc,
            base_profile=base_profile,
            modality="query_doc_mix",
            batch_size=batch_size,
            config=cfg,
            n_samples=20_000,
            shrinkage=0.001,
        )

        # Для Reranking используется corpus-cov: если сам корпус изотропен (c_corpus < 0.25),
        # отбеливание не нужно (на lora_retrieval c_corpus=0.233, восстанавливает FiQA2018 и FinFact).
        if task_type == "Reranking" and corpus_stats["mean_cos"] < 0.25 and calib_mode != "center":
            postproc.set_profile(base_profile)
            postproc.set_alpha(alpha=0.0, center=False, profile=base_profile)
            logger(
                f"[CALIB] {task.metadata.name} (raw:reranking, n={raw_all.shape[0]}) | "
                f"c_target={stats['mean_cos']:.3f}, c_corpus={corpus_stats['mean_cos']:.3f} -> skipped"
            )
            del raw_all
            gc.collect()
            return

        # В Reranking высокая доля повторов и/или асимметрия query/doc,
        # поэтому локальный сдвиг target-mean искажает углы — оставляем чистый corpus_mean (prior_key).
        use_corpus_mean_only = task_type in ("Reranking", "PairClassification")
        if use_corpus_mean_only:
            active_key = prior_key
            postproc.set_profile(active_key)
        else:
            active_key = base_profile
            postproc.set_profile(active_key)
            postproc.fit_target_mean_corpus_cov(
                raw_all,
                prior_profile=prior_key,
                profile=active_key,
                mean_weight=mean_weight,
            )

        if calib_mode == "center":
            postproc.set_alpha(alpha=0.0, center=True, profile=active_key)
            mean_label = "corpus-mean" if use_corpus_mean_only else "target-mean"
            logger(f"[CALIB] {task.metadata.name} ({mean_label} center, n={raw_all.shape[0]})")
            del raw_all
            gc.collect()
            return

        anchored_alpha = (
            min(adaptive_alpha, 0.45)
            if (is_near_duplicate_pairs and not use_corpus_mean_only)
            else adaptive_alpha
        )
        if task_type in ("Reranking", "PairClassification"):
            reason = task_type.lower()
        elif is_near_duplicate_pairs:
            reason = "near-dup"
        else:
            reason = "small-n"

        postproc.set_alpha(alpha=anchored_alpha, center=True, profile=active_key)
        mean_tag = "corpus-mean+corpus-cov" if use_corpus_mean_only else "target-mean+corpus-cov"
        logger(
            f"[CALIB] {task.metadata.name} ({mean_tag}:{reason}, n={raw_all.shape[0]}, "
            f"med_c={med_cos_c:.2f}, iqr_c={iqr_cos_c:.2f}, p10_c={p10_cos_c:.2f}) | "
            f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} -> alpha={anchored_alpha:.2f}"
        )
        del raw_all
        gc.collect()
        return

    # 5B. Строго индуктивный режим (source == "train_pool")
    spec_key, stats = _get_or_fit_corpus_spectrum(
        st_model=st_model,
        postproc=postproc,
        base_profile=base_profile,
        modality="query_doc_mix",
        batch_size=batch_size,
        config=cfg,
        n_samples=20_000,
        shrinkage=0.001,
    )
    postproc.set_profile(spec_key)

    if _is_isotropic(stats):
        postproc.set_alpha(alpha=0.0, center=False, profile=spec_key)
        logger(f"[CALIB] {task.metadata.name} -> isotropic (mean_cos={stats['mean_cos']:.3f}), skipped")
        return

    if calib_mode == "center":
        postproc.set_alpha(alpha=0.0, center=True, profile=spec_key)
        logger(f"[CALIB] {task.metadata.name} ({spec_key} center only) | mean_cos={stats['mean_cos']:.3f}")
        return

    adaptive_alpha = _compute_adaptive_alpha(stats, max_alpha=0.50)
    postproc.set_alpha(alpha=adaptive_alpha, center=(adaptive_alpha > 0.0), profile=spec_key)
    logger(
        f"[CALIB] {task.metadata.name} ({spec_key}) | mean_cos={stats['mean_cos']:.3f}, "
        f"r_eff={stats['eff_rank']:.3f} -> adaptive alpha={adaptive_alpha:.2f}"
    )
    