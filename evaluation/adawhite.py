from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import pickle
from typing import Any, Callable, Literal

import numpy as np
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn
import torch.nn.functional as F

# ── 1. CONSTANTS & CONFIGURATION ─────────────────────────────────────────────
Candidate = tuple[str, str, bool, float]  # (label, profile, center, alpha)
Logger = Callable[[str], None]

_ASYMMETRIC_TASKS = frozenset({"Retrieval", "Reranking", "Summarization"})
_TASK_TYPE_CANDIDATES = (
    "PairClassification",
    "Classification",
    "Clustering",
    "Reranking",
    "Retrieval",
    "Summarization",
    "STS",
)
_ADAPTER_TASK_HINTS = {
    "lora_retrieval": "Retrieval",
    "lora_pair": "PairClassification",
    "lora_sts": "STS",
    "lora_classification": "Classification",
    "lora_clustering": "Clustering",
}

_ISOTROPY_COS_MAX = 0.25
_ISOTROPY_RANK_MIN = 0.12
_CORPUS_SAMPLES = 20_000
_CORPUS_SHRINKAGE = 0.001
_TARGET_SHRINKAGE = 0.002


@dataclass
class AdaWhiteConfig:
    """Configuration for AdaWhite adaptive embedding calibration and ablations."""

    mode: Literal["whiten", "full_whiten", "static_whiten", "center", "none"] = "whiten"
    source: Literal["unlabeled_target", "train_pool"] = "unlabeled_target"
    pool_path: Path = Path("calibration_texts_train.pkl")
    max_length: int = 8192
    seed: int = 42
    show_progress: bool = False
    static_alpha: float = 0.5
    static_shrinkage: float = 0.001
    target_mean_weight: float = 0.85


@dataclass(frozen=True)
class _PairStats:
    """Summary statistics of mean-centered pairwise cosine similarities."""

    median: float = 0.0
    iqr: float = 1.0
    p10: float = 0.0

    def is_near_duplicate(self) -> bool:
        return self.iqr <= 0.23 and self.p10 >= 0.45


@dataclass(frozen=True)
class _CalibContext:
    """Shared runtime state passed across calibration regime handlers."""

    model: SentenceTransformer
    postproc: EmbeddingPostProcessing
    task: Any
    task_name: str
    task_type: str
    base_profile: str
    is_multi: bool
    batch_size: int
    cfg: AdaWhiteConfig
    mode: str
    log: Logger

    def encode(
        self,
        texts: list[str],
        *,
        is_query: bool | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        return _encode_texts(
            self.model,
            texts,
            task_type=self.task_type,
            is_multi=self.is_multi,
            is_query=is_query,
            batch_size=self.batch_size if batch_size is None else batch_size,
            show_progress=False,
        )

    def corpus_prior(
        self,
        *,
        shrinkage: float = _CORPUS_SHRINKAGE,
    ) -> tuple[str, dict[str, float]]:
        return _get_or_fit_corpus_spectrum(
            self.model,
            self.postproc,
            self.base_profile,
            modality="query_doc_mix",
            batch_size=self.batch_size,
            config=self.cfg,
            n_samples=_CORPUS_SAMPLES,
            shrinkage=shrinkage,
            task_type=self.task_type,
        )

    def maybe_corpus_prior(self) -> tuple[str | None, dict[str, float] | None]:
        return self.corpus_prior() if Path(self.cfg.pool_path).exists() else (None, None)

    def apply(self, profile: str, *, center: bool, alpha: float) -> None:
        self.postproc.set_profile(profile)
        self.postproc.set_alpha(alpha=alpha, center=center, profile=profile)

    def skip(self, reason: str, profile: str | None = None) -> None:
        self.apply(self.base_profile if profile is None else profile, center=False, alpha=0.0)
        self.log(f"[CALIB] {self.task_name} -> {reason}")


# ── 2. POST-PROCESSING MODULE ────────────────────────────────────────────────
def _build_whitening_matrix(spec: dict[str, Any], alpha: float) -> torch.Tensor:
    """Compute W(alpha) = V @ diag(eigvals^-alpha) @ V.T in FP64."""
    eigvecs: torch.Tensor = spec["eigvecs"]
    eigvals: torch.Tensor = spec["eigvals"]
    return (eigvecs * eigvals.pow(-alpha)) @ eigvecs.T


class EmbeddingPostProcessing(nn.Module):
    """Per-profile FP32 centering and fractional power whitening layer."""

    def __init__(
        self,
        embedding_dim: int,
        center: bool = False,
        whiten: bool = False,
        alpha: float = 0.5,
        profiles: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.center_enabled = bool(center)
        self.whiten_enabled = bool(whiten)
        self.alpha = float(alpha)
        self.profiles = list(profiles or ["default"])
        self.active_profile = self.profiles[0]
        self._spectral_cache: dict[str, dict[str, Any]] = {}
        self._stats_cache: dict[str, dict[str, float]] = {}

        for name in self.profiles:
            self._register_profile_buffers(name)

    def _register_profile_buffers(
        self,
        profile: str,
        device: torch.device | str | None = None,
    ) -> None:
        kw = {"device": device} if device is not None else {}
        self.register_buffer(f"mean_{profile}", torch.zeros(self.embedding_dim, dtype=torch.float32, **kw))
        self.register_buffer(f"whiten_{profile}", torch.eye(self.embedding_dim, dtype=torch.float32, **kw))
        self.register_buffer(f"fitted_{profile}", torch.tensor(False, **kw))

    def ensure_profile(self, profile: str, device: torch.device | str | None = None) -> None:
        """Register buffers for a profile dynamically if not already present."""
        if profile not in self.profiles:
            self.profiles.append(profile)
            self._register_profile_buffers(profile, device=device)

    def _validate_profile(self, profile: str | None) -> str:
        name = self.active_profile if profile is None else profile
        if not isinstance(name, str) or name not in self.profiles:
            raise ValueError(f"Invalid profile {name!r}. Available profiles: {self.profiles}")
        return name

    def set_profile(self, profile: str) -> None:
        self.active_profile = profile if (isinstance(profile, str) and profile in self.profiles) else self.profiles[0]

    def is_profile_fitted(self, profile: str | None = None) -> bool:
        name = self._validate_profile(profile)
        return bool(getattr(self, f"fitted_{name}").item())

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not self.center_enabled and not self.whiten_enabled:
            return features

        name = self._validate_profile(self.active_profile)
        if not self.is_profile_fitted(name):
            raise RuntimeError(f"EmbeddingPostProcessing profile '{name}' must be fitted first.")

        emb = features["sentence_embedding"].float()
        mean = getattr(self, f"mean_{name}").to(device=emb.device, dtype=torch.float32)

        if self.whiten_enabled and self.alpha > 0.0:
            w_mat = getattr(self, f"whiten_{name}").to(device=emb.device, dtype=torch.float32)
            emb = (emb - mean) @ w_mat
        elif self.center_enabled or (self.whiten_enabled and self.alpha == 0.0):
            emb = emb - mean

        features["sentence_embedding"] = emb
        return features

    def _store_spectrum(
        self,
        name: str,
        mean: torch.Tensor,
        eigvals: torch.Tensor,
        eigvecs: torch.Tensor,
        scale: float,
    ) -> None:
        self._spectral_cache[name] = {
            "mean": mean,
            "eigvals": eigvals,
            "eigvecs": eigvecs,
            "scale": scale,
        }
        getattr(self, f"mean_{name}").copy_(mean.float())
        getattr(self, f"fitted_{name}").fill_(True)

    @torch.no_grad()
    def fit_spectrum(
        self,
        embeddings: np.ndarray | torch.Tensor,
        profile: str = "default",
        eps: float = 1e-5,
        shrinkage: float = _TARGET_SHRINKAGE,
    ) -> None:
        """Fit mean and covariance eigendecomposition once for O(1) alpha switching."""
        name = self._validate_profile(profile)
        x = torch.as_tensor(embeddings, dtype=torch.float64, device="cpu")
        if x.ndim != 2 or x.shape[1] != self.embedding_dim or x.shape[0] < 4:
            raise ValueError(f"Invalid calibration embeddings shape: {tuple(x.shape)}")
        if not torch.isfinite(x).all():
            raise ValueError("Calibration embeddings contain NaN or Inf.")

        mean = x.mean(dim=0)
        xc = x - mean
        cov = (xc.T @ xc) / (x.shape[0] - 1)
        cov = 0.5 * (cov + cov.T)

        scale = float(cov.diagonal().mean().item())
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("Invalid covariance scale.")

        if shrinkage > 0.0:
            cov = (1.0 - shrinkage) * cov + shrinkage * scale * torch.eye(self.embedding_dim, dtype=torch.float64)

        eigvals, eigvecs = torch.linalg.eigh(cov)
        self._store_spectrum(name, mean, eigvals.clamp_min(eps * scale), eigvecs, scale)

    @torch.no_grad()
    def fit_target_mean_corpus_cov(
        self,
        target_embeddings: np.ndarray | torch.Tensor,
        prior_profile: str,
        profile: str = "default",
        mean_weight: float = 0.85,
    ) -> None:
        """Combine target-adapted centering with a full-rank corpus eigenspectrum."""
        name = self._validate_profile(profile)
        prior = self._spectral_cache[prior_profile]
        x = torch.as_tensor(target_embeddings, dtype=torch.float64, device="cpu")
        mean_blend = mean_weight * x.mean(dim=0) + (1.0 - mean_weight) * prior["mean"]
        self._store_spectrum(name, mean_blend, prior["eigvals"], prior["eigvecs"], prior["scale"])

    @torch.no_grad()
    def set_alpha(self, alpha: float, center: bool = True, profile: str | None = None) -> None:
        """Materialize W(alpha) without recomputing the eigendecomposition."""
        name = self._validate_profile(profile)
        self.alpha = float(alpha)
        self.center_enabled = bool(center)
        self.whiten_enabled = self.alpha > 0.0

        if name not in self._spectral_cache:
            return
        w_mat = (
            _build_whitening_matrix(self._spectral_cache[name], self.alpha).float()
            if self.alpha > 0.0
            else torch.eye(self.embedding_dim, dtype=torch.float32)
        )
        getattr(self, f"whiten_{name}").copy_(w_mat)

    def save(self, output_path: Path) -> None:
        """Persist configuration and fitted per-profile buffers to disk."""
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        config = {
            "embedding_dim": self.embedding_dim,
            "center": self.center_enabled,
            "whiten": self.whiten_enabled,
            "alpha": self.alpha,
            "profiles": self.profiles,
        }
        (output_path / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        state = {
            k: v.cpu()
            for k, v in self.state_dict().items()
            if k.startswith(("mean_", "whiten_", "fitted_"))
        }
        torch.save(state, output_path / "weights.pt")

    @classmethod
    def load(cls, input_path: Path) -> EmbeddingPostProcessing:
        """Load a previously saved post-processing module."""
        input_path = Path(input_path)
        config = json.loads((input_path / "config.json").read_text(encoding="utf-8"))
        module = cls(**config)
        state = torch.load(input_path / "weights.pt", map_location="cpu", weights_only=True)
        module.load_state_dict(state, strict=False)
        return module


# ── 3. CALIBRATION POOL SERIALIZATION ────────────────────────────────────────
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
    logger: Logger = print,
) -> Path:
    """Sample and atomically persist training documents and sentences for the corpus prior."""
    output_path = Path(output_path)
    rng = np.random.default_rng(seed)
    tr_ids = np.asarray(train_ids, dtype=np.int64)
    chosen_doc_ids = rng.choice(tr_ids, size=min(n_samples, len(tr_ids)), replace=False)

    doc_texts = [
        txt[:max_doc_chars]
        for idx in chosen_doc_ids.tolist()
        if len(txt := corpus_texts[idx].strip()) >= 80
    ]

    sent_texts: list[str] = []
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
                sent = chunk.strip()
                if 30 <= len(sent) <= 400:
                    sent_texts.append(sent)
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
    tmp_path = output_path.with_name(f"{output_path.stem}.tmp.pkl")
    with tmp_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, output_path)

    logger(
        f"[CALIB] Saved {output_path} | "
        f"docs={len(payload['doc_texts']):,} | sents={len(payload['sent_texts']):,} | "
        f"size={output_path.stat().st_size / 1024**2:.1f} MB"
    )
    return output_path


# ── 4. GEOMETRY METRICS & SMALL HELPERS ──────────────────────────────────────
def _subsample(items: list[Any], limit: int, rng: np.random.Generator) -> list[Any]:
    if len(items) <= limit:
        return items
    return [items[i] for i in rng.choice(len(items), size=limit, replace=False)]


def _flatten_if_nested(seq: Any) -> list[Any]:
    return [item for sub in seq for item in sub] if len(seq) > 0 and isinstance(seq[0], list) else list(seq)


def _format_doc(doc: Any) -> str:
    if isinstance(doc, dict):
        return f"{doc.get('title') or ''} {doc.get('text') or ''}".strip()
    return str(doc).strip()


def _adaptive_batch_size(texts: list[str], base_batch_size: int) -> tuple[int, float]:
    mean_chars = float(np.mean([len(t) for t in texts]))
    bs = base_batch_size * 2 if mean_chars <= 500 else max(8, base_batch_size // 2)
    return bs, mean_chars


def _is_multi_adapter(st_model: SentenceTransformer) -> bool:
    return hasattr(st_model, "set_task_context") and hasattr(st_model, "active_adapter")


def _find_postproc(st_model: Any) -> EmbeddingPostProcessing:
    if hasattr(st_model, "postproc") and isinstance(st_model.postproc, EmbeddingPostProcessing):
        return st_model.postproc
    if hasattr(st_model, "__iter__"):
        for mod in st_model:
            if isinstance(mod, EmbeddingPostProcessing):
                return mod
    raise RuntimeError("EmbeddingPostProcessing was not found in this model.")


def _encode_texts(
    st_model: SentenceTransformer,
    texts: list[str],
    *,
    task_type: str,
    is_multi: bool,
    batch_size: int,
    is_query: bool | None = None,
    show_progress: bool = False,
) -> np.ndarray:
    kw: dict[str, Any] = {
        "batch_size": batch_size,
        "normalize_embeddings": False,
        "convert_to_numpy": True,
        "show_progress_bar": show_progress,
    }
    if is_multi:
        kw["task_type"] = task_type
        if is_query is not None:
            kw["is_query"] = is_query
    return st_model.encode(texts, **kw)


def _measure_anisotropy(raw_embs: np.ndarray) -> dict[str, float]:
    x = np.asarray(raw_embs, dtype=np.float64)
    n, d = x.shape
    x_norm = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    sum_vec = x_norm.sum(axis=0)
    mean_cos = float((np.dot(sum_vec, sum_vec) - n) / max(1, n * (n - 1)))

    xc = x - x.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / max(1, n - 1)
    eigvals = np.maximum(np.linalg.eigvalsh(cov), 1e-12)
    eig_sum = float(eigvals.sum())
    return {
        "mean_cos": mean_cos,
        "eff_rank": float((eig_sum**2) / (d * np.sum(eigvals**2))),
        "top1_share": float(eigvals[-1] / eig_sum),
    }


def _is_isotropic(stats: dict[str, float]) -> bool:
    return stats["mean_cos"] < _ISOTROPY_COS_MAX and stats["eff_rank"] > _ISOTROPY_RANK_MIN


def _compute_adaptive_alpha(stats: dict[str, float], max_alpha: float = 0.50) -> float:
    severity = np.clip((stats["mean_cos"] - _ISOTROPY_COS_MAX) / 0.40, 0.0, 1.0)
    alpha = max_alpha * severity
    return 0.0 if alpha < 0.02 else float(np.round(alpha, 2))


def _resolve_task_type(task: Any, task_type: str | None) -> str:
    if isinstance(task_type, str) and task_type and task_type != "Unknown":
        return task_type
    meta = getattr(task, "metadata", None)
    meta_type = getattr(meta, "type", None)
    if isinstance(meta_type, str) and meta_type and meta_type != "Unknown":
        return meta_type
    task_name = str(getattr(meta, "name", "")).lower()
    for candidate in _TASK_TYPE_CANDIDATES:
        if candidate.lower() in task_name:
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
        x = x @ _build_whitening_matrix(spec, alpha)
    return F.normalize(x, p=2, dim=-1).numpy().astype(np.float32)


def _default_cov_candidates(base_profile: str, prior_key: str | None) -> list[Candidate]:
    candidates: list[Candidate] = [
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
    return candidates


def _select_best_candidate(
    candidates: list[Candidate],
    score_fn: Callable[[Candidate], float],
    *,
    min_gain_vs_raw: float,
    min_step: float,
) -> tuple[Candidate, float, float]:
    """Select the highest-scoring candidate that beats raw by a meaningful margin."""
    raw_score = -1.0
    best_score = -1.0
    best_cfg = candidates[0]

    for idx, cand in enumerate(candidates):
        score = score_fn(cand)
        if not np.isfinite(score):
            continue
        if idx == 0:
            raw_score = best_score = score
            best_cfg = cand
        elif score > raw_score + min_gain_vs_raw and score > best_score + min_step:
            best_score = score
            best_cfg = cand

    return best_cfg, best_score, raw_score


# ── 5. TEXT SAMPLING & CORPUS PRIOR CACHE ────────────────────────────────────
def _sample_calibration_texts(n_samples: int, config: AdaWhiteConfig) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(config.seed)
    char_cap = int(config.max_length) * 4
    pool_path = Path(config.pool_path)
    if not pool_path.exists():
        raise FileNotFoundError(
            f"Calibration pool not found at {pool_path}. Call save_calibration_text_pool() first."
        )

    with pool_path.open("rb") as f:
        pool = pickle.load(f)
    docs = _subsample([t[:char_cap] for t in pool["doc_texts"]], n_samples, rng)
    sents = _subsample(list(pool["sent_texts"]), n_samples, rng)
    return docs, sents


def _extract_task_train_texts_and_probe(
    task: Any,
    task_type: str,
    config: AdaWhiteConfig,
    max_samples: int = 3_000,
) -> dict[str, Any] | None:
    rng = np.random.default_rng(config.seed)
    char_cap = int(config.max_length) * 4
    try:
        task.load_data()
    except Exception:
        return None

    # Retrieval / Reranking BEIR-style splits
    if all(hasattr(task, attr) for attr in ("corpus", "queries", "relevant_docs")):
        split = next(
            (s for s in ("train", "validation", "dev") if s in task.queries and s in task.relevant_docs),
            None,
        )
        if split is not None:
            q_dict = task.queries[split]
            c_dict = (
                task.corpus[split]
                if isinstance(task.corpus, dict) and split in task.corpus
                else task.corpus
            )
            rel = task.relevant_docs[split]
            q_ids = [qid for qid in q_dict if qid in rel and len(rel[qid]) > 0]
            if len(q_ids) >= 30:
                q_ids = _subsample(q_ids, 400, rng)
                pos_cids = {cid for qid in q_ids for cid, sc in rel[qid].items() if sc > 0 and cid in c_dict}
                neg_cids = _subsample(list(c_dict.keys()), 1_500, rng)
                cand_cids = sorted(pos_cids | set(neg_cids), key=str)
                return {
                    "kind": "retrieval_dev",
                    "q_ids": q_ids,
                    "q_texts": [str(q_dict[qid])[:char_cap] for qid in q_ids],
                    "c_ids": cand_cids,
                    "c_texts": [_format_doc(c_dict[cid])[:char_cap] for cid in cand_cids],
                    "rel": rel,
                }

    ds_dict = getattr(task, "dataset", None)
    if not isinstance(ds_dict, dict):
        return None
    split = next((s for s in ("train", "validation", "dev") if s in ds_dict), None)
    if split is None:
        return None
    ds = ds_dict[split]
    cols = set(ds.column_names)

    # Stratified classification train probe
    if task_type == "Classification" and {"text", "label"}.issubset(cols):
        cls_cap = min(max_samples, 1_200)
        all_labels = np.asarray(ds["label"])
        uniq_labels, counts = np.unique(all_labels, return_counts=True)
        if len(uniq_labels) < 2:
            return None

        if len(ds) > cls_cap:
            parts = [
                rng.choice(
                    lbl_idx := np.flatnonzero(all_labels == lbl),
                    size=min(len(lbl_idx), max(2, int(round(cls_cap * (cnt / len(ds)))))),
                    replace=False,
                )
                for lbl, cnt in zip(uniq_labels, counts)
            ]
            idx = np.concatenate(parts)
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

    # Sentence-pair train/dev probe (STS / PairClassification)
    if task_type in ("STS", "PairClassification") and {"sentence1", "sentence2"}.issubset(cols):
        score_col = "score" if "score" in cols else ("label" if "label" in cols else None)
        if score_col is None:
            return None
        s1_flat = _flatten_if_nested(ds["sentence1"])
        s2_flat = _flatten_if_nested(ds["sentence2"])
        sc_flat = _flatten_if_nested(ds[score_col])
        n_total = min(len(s1_flat), len(s2_flat), len(sc_flat))
        idx = (
            rng.choice(n_total, size=max_samples, replace=False)
            if n_total > max_samples
            else np.arange(n_total)
        )
        return {
            "kind": "pair_train",
            "s1": [str(s1_flat[i])[:char_cap] for i in idx],
            "s2": [str(s2_flat[i])[:char_cap] for i in idx],
            "scores": np.asarray([sc_flat[i] for i in idx], dtype=np.float32),
        }

    return None


def _sample_unlabeled_target_texts(
    task: Any,
    task_type: str,
    config: AdaWhiteConfig,
    max_samples: int = 4_000,
) -> dict[str, Any] | None:
    rng = np.random.default_rng(config.seed)
    char_cap = int(config.max_length) * 4
    half = max_samples // 2
    try:
        task.load_data()
    except Exception:
        return None

    q_texts: list[str] = []
    d_texts: list[str] = []
    p1_texts: list[str] = []
    p2_texts: list[str] = []

    if hasattr(task, "queries") and hasattr(task, "corpus"):
        q_split = "test" if "test" in task.queries else next(iter(task.queries), None)
        if q_split:
            q_vals = [txt[:char_cap] for q in task.queries[q_split].values() if (txt := str(q).strip())]
            q_texts.extend(_subsample(q_vals, half, rng))

        c_obj = task.corpus.get(q_split, task.corpus) if isinstance(task.corpus, dict) else task.corpus
        if hasattr(c_obj, "values"):
            c_vals = [txt[:char_cap] for d in c_obj.values() if (txt := _format_doc(d))]
            d_texts.extend(_subsample(c_vals, half, rng))

    elif isinstance(getattr(task, "dataset", None), dict):
        split = "test" if "test" in task.dataset else next(iter(task.dataset), None)
        if split:
            ds = task.dataset[split]
            cols = set(ds.column_names)

            if {"sentence1", "sentence2"}.issubset(cols):
                pairs = [
                    (str(a).strip()[:char_cap], str(b).strip()[:char_cap])
                    for a, b in zip(_flatten_if_nested(ds["sentence1"]), _flatten_if_nested(ds["sentence2"]))
                    if a and b and str(a).strip() and str(b).strip()
                ]
                pairs = _subsample(pairs, half, rng)
                p1_texts = [a for a, _ in pairs]
                p2_texts = [b for _, b in pairs]

            elif "query" in cols:
                q_vals = [str(x).strip()[:char_cap] for x in ds["query"] if x and str(x).strip()]
                q_texts.extend(_subsample(q_vals, half, rng))
                for doc_col in ("positive", "negative"):
                    if doc_col not in cols:
                        continue
                    for item in ds[doc_col]:
                        if isinstance(item, list):
                            d_texts.extend(str(x).strip()[:char_cap] for x in item if x and str(x).strip())
                        elif item and str(item).strip():
                            d_texts.append(str(item).strip()[:char_cap])

            else:
                for col in ("text", "sentence", "sentences", "document", "article", "summary"):
                    if col not in cols:
                        continue
                    for x in _subsample(list(ds[col]), max_samples, rng):
                        if isinstance(x, list):
                            if task_type == "Clustering":
                                d_texts.extend(str(s).strip()[:char_cap] for s in x if s and str(s).strip())
                            elif joined := " ".join(str(s) for s in x if s).strip():
                                d_texts.append(joined[:char_cap])
                        elif x and str(x).strip():
                            d_texts.append(str(x).strip()[:char_cap])

    q_texts = _subsample(q_texts, half, rng)
    cap_d = max_samples - len(q_texts) - len(p1_texts) - len(p2_texts)
    d_texts = _subsample(d_texts, cap_d, rng) if cap_d > 0 else []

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
    n_samples: int = _CORPUS_SAMPLES,
    shrinkage: float = _CORPUS_SHRINKAGE,
    task_type: str | None = None,
) -> tuple[str, dict[str, float]]:
    spec_key = f"{base_profile}__{modality}"
    if spec_key in postproc._spectral_cache and spec_key in postproc._stats_cache:
        return spec_key, postproc._stats_cache[spec_key]

    postproc.ensure_profile(spec_key, device=st_model.device)
    is_multi = _is_multi_adapter(st_model)
    task_hint = task_type or _ADAPTER_TASK_HINTS.get(base_profile, "Retrieval")

    def _enc(texts: list[str], *, is_query: bool | None = None, bs: int = batch_size) -> np.ndarray:
        return _encode_texts(
            st_model,
            texts,
            task_type=task_hint,
            is_multi=is_multi,
            is_query=is_query,
            batch_size=bs,
            show_progress=config.show_progress,
        )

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


def _encode_target_data(
    ctx: _CalibContext,
    target_data: dict[str, Any],
    *,
    compute_pair_stats: bool,
) -> tuple[np.ndarray, bool, _PairStats]:
    """Encode an unlabeled target payload and optionally measure centered pair cosine stats."""
    p1, p2 = target_data["p1_texts"], target_data["p2_texts"]
    has_pairs = (len(p1) >= 30) if compute_pair_stats else bool(p1)

    if has_pairs:
        e1 = ctx.encode(p1)
        e2 = ctx.encode(p2)
        raw_all = np.vstack([e1, e2])
        if not compute_pair_stats:
            return raw_all, True, _PairStats()

        mu = raw_all.mean(axis=0, keepdims=True)
        c1 = e1 - mu
        c2 = e2 - mu
        c1 /= np.maximum(np.linalg.norm(c1, axis=1, keepdims=True), 1e-12)
        c2 /= np.maximum(np.linalg.norm(c2, axis=1, keepdims=True), 1e-12)
        pair_cos = np.sum(c1 * c2, axis=1)
        q25, med, q75 = np.percentile(pair_cos, [25, 50, 75])
        p10 = float(np.percentile(pair_cos, 10))
        return raw_all, True, _PairStats(median=float(med), iqr=float(q75 - q25), p10=p10)

    chunks: list[np.ndarray] = []
    if target_data["q_texts"]:
        chunks.append(ctx.encode(target_data["q_texts"], is_query=True))
    if target_data["d_texts"]:
        is_q_flag = False if ctx.task_type in _ASYMMETRIC_TASKS else None
        chunks.append(ctx.encode(target_data["d_texts"], is_query=is_q_flag))
    raw_all = np.vstack(chunks) if len(chunks) > 1 else chunks[0]
    return raw_all, False, _PairStats()


# ── 6. CALIBRATION REGIME HANDLERS ───────────────────────────────────────────
def _calibrate_static(ctx: _CalibContext) -> None:
    """Fixed fractional whitening ablation without task-adaptive gating."""
    alpha, shrinkage = ctx.cfg.static_alpha, ctx.cfg.static_shrinkage
    if ctx.cfg.source == "unlabeled_target":
        target_data = _sample_unlabeled_target_texts(ctx.task, ctx.task_type, config=ctx.cfg, max_samples=4_000)
        if target_data is not None:
            raw_all, _, _ = _encode_target_data(ctx, target_data, compute_pair_stats=False)
            stats = _measure_anisotropy(raw_all)
            ctx.postproc.fit_spectrum(raw_all, profile=ctx.base_profile, shrinkage=shrinkage)
            ctx.apply(ctx.base_profile, center=True, alpha=alpha)
            ctx.log(
                f"[CALIB] {ctx.task_name} ({ctx.mode}:unlabeled_target, n={raw_all.shape[0]}) | "
                f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} -> fixed alpha={alpha:.2f}"
            )
            del raw_all
            gc.collect()
            return

    spec_key, stats = ctx.corpus_prior(shrinkage=shrinkage)
    ctx.apply(spec_key, center=True, alpha=alpha)
    ctx.log(
        f"[CALIB] {ctx.task_name} ({ctx.mode}:{spec_key}) | "
        f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} -> fixed alpha={alpha:.2f}"
    )


def _calibrate_clustering(ctx: _CalibContext) -> None:
    """Remove global MLM anisotropy via corpus covariance without flattening cluster margins."""
    target_data = (
        _sample_unlabeled_target_texts(ctx.task, ctx.task_type, config=ctx.cfg, max_samples=2_000)
        if ctx.cfg.source == "unlabeled_target"
        else None
    )
    prior_key, corpus_stats = ctx.corpus_prior()

    raw: np.ndarray | None = None
    if target_data is not None and len(target_data["d_texts"]) >= 80:
        cls_bs, _ = _adaptive_batch_size(target_data["d_texts"], ctx.batch_size)
        raw = ctx.encode(target_data["d_texts"], batch_size=cls_bs)
        stats = _measure_anisotropy(raw)
    else:
        stats = corpus_stats

    if _is_isotropic(stats):
        ctx.skip(f"isotropic (mean_cos={stats['mean_cos']:.3f}), skipped")
        return

    if raw is not None:
        ctx.postproc.fit_target_mean_corpus_cov(
            raw,
            prior_profile=prior_key,
            profile=ctx.base_profile,
            mean_weight=ctx.cfg.target_mean_weight,
        )
        active_key = ctx.base_profile
        del raw
    else:
        active_key = prior_key

    if ctx.mode == "center":
        ctx.apply(active_key, center=True, alpha=0.0)
        ctx.log(f"[CALIB] {ctx.task_name} ({ctx.task_type}, corpus-prior center) | mean_cos={stats['mean_cos']:.3f}")
    else:
        alpha = _compute_adaptive_alpha(stats)
        ctx.apply(active_key, center=True, alpha=alpha)
        ctx.log(
            f"[CALIB] {ctx.task_name} ({ctx.task_type}, target-mean+corpus-cov) | "
            f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} -> alpha={alpha:.2f}"
        )
    gc.collect()


def _calibrate_classification_probe(ctx: _CalibContext, probe: dict[str, Any] | None) -> None:
    """Tune centering/whitening via stratified 3-fold logistic regression CV on train data."""
    if probe is None or probe["kind"] != "classification_train":
        ctx.skip(f"({ctx.task_type}) skipped (no train split)")
        return

    cls_bs, mean_chars = _adaptive_batch_size(probe["texts"], ctx.batch_size)
    raw = ctx.encode(probe["texts"], batch_size=cls_bs)
    stats = _measure_anisotropy(raw)
    if _is_isotropic(stats):
        ctx.skip(f"isotropic (mean_cos={stats['mean_cos']:.3f}), skipped")
        return

    y = probe["labels"]
    _, counts = np.unique(y, return_counts=True)
    n_splits = min(3, int(counts.min()))
    if n_splits < 2:
        ctx.skip(f"({ctx.task_type}) skipped (no train split)")
        return

    ctx.postproc.fit_spectrum(raw, profile=ctx.base_profile, shrinkage=0.005)
    prior_key, _ = ctx.maybe_corpus_prior()

    if ctx.mode == "center":
        candidates: list[Candidate] = [
            ("raw", ctx.base_profile, False, 0.0),
            ("target-center", ctx.base_profile, True, 0.0),
        ]
        if prior_key is not None:
            candidates.append(("corpus-center", prior_key, True, 0.0))
    else:
        candidates = [
            ("raw", ctx.base_profile, False, 0.0),
            ("target-center", ctx.base_profile, True, 0.0),
            ("target-cov", ctx.base_profile, True, 0.15),
        ]
        if prior_key is not None:
            candidates.extend([
                ("corpus-cov", prior_key, True, 0.25),
                ("corpus-cov", prior_key, True, 0.50),
            ])

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=ctx.cfg.seed)

    def _cv_accuracy(cand: Candidate) -> float:
        _, profile, center, alpha = cand
        x_cand = _apply_transform_np(raw, ctx.postproc, profile, center=center, alpha=alpha)
        scores = [
            float(LogisticRegression(max_iter=100, tol=1e-3, n_jobs=1).fit(x_cand[tr], y[tr]).score(x_cand[va], y[va]))
            for tr, va in skf.split(x_cand, y)
        ]
        return float(np.mean(scores))

    (tag, profile, center, alpha), best_acc, raw_acc = _select_best_candidate(
        candidates, _cv_accuracy, min_gain_vs_raw=0.003, min_step=0.001
    )
    ctx.apply(profile, center=center, alpha=alpha)
    ctx.log(
        f"[CALIB] {ctx.task_name} (n={len(y)}, avg_len={mean_chars:.0f}ch) | "
        f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} | "
        f"CV selected {tag} (center={center}, alpha={alpha:.2f}, "
        f"train_cv={best_acc:.4f}, raw_cv={raw_acc:.4f})"
    )


def _calibrate_pair_probe(ctx: _CalibContext, probe: dict[str, Any]) -> None:
    """Tune whitening power for STS / PairClassification by Spearman correlation on train/dev."""
    e1 = ctx.encode(probe["s1"], batch_size=ctx.batch_size * 2)
    e2 = ctx.encode(probe["s2"], batch_size=ctx.batch_size * 2)
    raw_all = np.vstack([e1, e2])
    stats = _measure_anisotropy(raw_all)
    if _is_isotropic(stats):
        ctx.skip(f"isotropic (mean_cos={stats['mean_cos']:.3f}), skipped")
        return

    ctx.postproc.fit_spectrum(raw_all, profile=ctx.base_profile, shrinkage=_CORPUS_SHRINKAGE)
    if ctx.mode == "center":
        ctx.apply(ctx.base_profile, center=True, alpha=0.0)
        ctx.log(f"[CALIB] {ctx.task_name} | mean_cos={stats['mean_cos']:.3f} -> center only")
        return

    prior_key, _ = ctx.maybe_corpus_prior()
    candidates = _default_cov_candidates(ctx.base_profile, prior_key)

    def _spearman(cand: Candidate) -> float:
        _, profile, center, alpha = cand
        u1 = _apply_transform_np(e1, ctx.postproc, profile, center=center, alpha=alpha)
        u2 = _apply_transform_np(e2, ctx.postproc, profile, center=center, alpha=alpha)
        return float(spearmanr(np.sum(u1 * u2, axis=1), probe["scores"]).statistic)

    (tag, profile, center, alpha), best_rho, _ = _select_best_candidate(
        candidates, _spearman, min_gain_vs_raw=0.002, min_step=0.001
    )
    ctx.apply(profile, center=center, alpha=alpha)
    ctx.log(
        f"[CALIB] {ctx.task_name} | mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} | "
        f"dev-tuned {tag} alpha={alpha:.2f} (spearman={best_rho:.4f})"
    )


def _calibrate_retrieval_probe(ctx: _CalibContext, probe: dict[str, Any]) -> None:
    """Tune whitening power for Retrieval / Reranking by MRR on train/dev."""
    q_raw = ctx.encode(probe["q_texts"], is_query=True, batch_size=ctx.batch_size * 2)
    c_raw = ctx.encode(probe["c_texts"], is_query=False, batch_size=ctx.batch_size)
    raw_all = np.vstack([q_raw, c_raw])
    stats = _measure_anisotropy(raw_all)
    if _is_isotropic(stats):
        ctx.skip(f"isotropic (mean_cos={stats['mean_cos']:.3f}), skipped")
        return

    ctx.postproc.fit_spectrum(raw_all, profile=ctx.base_profile, shrinkage=_CORPUS_SHRINKAGE)
    if ctx.mode == "center":
        ctx.apply(ctx.base_profile, center=True, alpha=0.0)
        ctx.log(f"[CALIB] {ctx.task_name} | mean_cos={stats['mean_cos']:.3f} -> center only")
        return

    prior_key, _ = ctx.maybe_corpus_prior()
    candidates = _default_cov_candidates(ctx.base_profile, prior_key)
    cid_to_idx = {cid: i for i, cid in enumerate(probe["c_ids"])}
    min_step = 0.005 if len(probe["q_ids"]) <= 150 else 0.001

    def _mrr(cand: Candidate) -> float:
        _, profile, center, alpha = cand
        qn = _apply_transform_np(q_raw, ctx.postproc, profile, center=center, alpha=alpha)
        cn = _apply_transform_np(c_raw, ctx.postproc, profile, center=center, alpha=alpha)
        sims = qn @ cn.T
        mrr_sum = 0.0
        for qi, qid in enumerate(probe["q_ids"]):
            pos_indices = [cid_to_idx[cid] for cid, sc in probe["rel"][qid].items() if sc > 0 and cid in cid_to_idx]
            if not pos_indices:
                continue
            order = np.argsort(-sims[qi])
            best_rank = min(int(np.where(order == pidx)[0][0]) + 1 for pidx in pos_indices)
            mrr_sum += 1.0 / best_rank
        return mrr_sum / max(1, len(probe["q_ids"]))

    (tag, profile, center, alpha), best_mrr, _ = _select_best_candidate(
        candidates, _mrr, min_gain_vs_raw=0.002, min_step=min_step
    )
    ctx.apply(profile, center=center, alpha=alpha)
    ctx.log(
        f"[CALIB] {ctx.task_name} | mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} | "
        f"dev-tuned {tag} alpha={alpha:.2f} (MRR={best_mrr:.4f})"
    )


def _calibrate_unlabeled_target(ctx: _CalibContext, target_data: dict[str, Any]) -> None:
    """Zero-shot transductive calibration using unlabeled texts from the target task."""
    raw_all, has_pairs, pstats = _encode_target_data(ctx, target_data, compute_pair_stats=True)
    n_rows, dim = raw_all.shape
    stats = _measure_anisotropy(raw_all)
    if _is_isotropic(stats):
        ctx.skip(f"isotropic (mean_cos={stats['mean_cos']:.3f}), skipped")
        return

    adaptive_alpha = _compute_adaptive_alpha(stats)
    is_near_dup = has_pairs and pstats.is_near_duplicate()
    prefer_corpus_cov = (ctx.task_type in ("Reranking", "PairClassification")) or is_near_dup
    use_pure_target = target_data["n_unique"] >= 300 and n_rows >= 400 and not prefer_corpus_cov
    pair_info = f"med_c={pstats.median:.2f}, iqr_c={pstats.iqr:.2f}, p10_c={pstats.p10:.2f}"

    # Pure target-space covariance (diverse Retrieval, Summarization, and broad STS)
    if use_pure_target:
        if ctx.mode == "center":
            ctx.postproc.fit_spectrum(raw_all, profile=ctx.base_profile, shrinkage=_TARGET_SHRINKAGE)
            ctx.apply(ctx.base_profile, center=True, alpha=0.0)
            ctx.log(f"[CALIB] {ctx.task_name} (pure-target center, n={n_rows})")
        elif ctx.task_type == "STS":
            n_uniq = max(1, int(target_data["n_unique"]))
            sts_shrink = float(np.clip(0.03 * (dim / n_uniq), _TARGET_SHRINKAGE, 0.05))
            sts_cone = np.clip((stats["mean_cos"] - _ISOTROPY_COS_MAX) / 0.35, 0.0, 1.0)
            sts_alpha = float(np.round(0.50 * sts_cone, 2))
            sts_alpha = 0.0 if sts_alpha < 0.02 else sts_alpha
            ctx.postproc.fit_spectrum(raw_all, profile=ctx.base_profile, shrinkage=sts_shrink)
            ctx.apply(ctx.base_profile, center=(sts_alpha > 0.0), alpha=sts_alpha)
            ctx.log(
                f"[CALIB] {ctx.task_name} (pure-target:sts, n={n_rows}, uniq={n_uniq}, {pair_info}) | "
                f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f}, "
                f"shrink={sts_shrink:.4f} -> alpha={sts_alpha:.2f}"
            )
        else:
            ctx.postproc.fit_spectrum(raw_all, profile=ctx.base_profile, shrinkage=_TARGET_SHRINKAGE)
            ctx.apply(ctx.base_profile, center=True, alpha=adaptive_alpha)
            ctx.log(
                f"[CALIB] {ctx.task_name} (pure-target, n={n_rows}, {pair_info}) | "
                f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} -> alpha={adaptive_alpha:.2f}"
            )
        del raw_all
        gc.collect()
        return

    # PairClassification (e.g., Headline*): centering removes topical bias without distorting learned axes
    if ctx.task_type == "PairClassification":
        ctx.postproc.fit_spectrum(raw_all, profile=ctx.base_profile, shrinkage=_TARGET_SHRINKAGE)
        ctx.apply(ctx.base_profile, center=True, alpha=0.0)
        ctx.log(
            f"[CALIB] {ctx.task_name} (target-center:pairclassification, n={n_rows}) | "
            f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} -> alpha=0.00"
        )
        del raw_all
        gc.collect()
        return

    # Near-duplicate STS (e.g., FinSTS): whitening degrades fine-grained similarity separation
    if ctx.task_type == "STS" and is_near_dup and ctx.mode != "center":
        ctx.apply(ctx.base_profile, center=False, alpha=0.0)
        ctx.log(f"[CALIB] {ctx.task_name} (raw:sts-near-dup, n={n_rows}, {pair_info}) -> skipped")
        del raw_all
        gc.collect()
        return

    # Corpus-anchored covariance fallback (Reranking, small-n, or non-STS near-duplicates)
    prior_key, corpus_stats = ctx.corpus_prior()
    if ctx.task_type == "Reranking" and corpus_stats["mean_cos"] < _ISOTROPY_COS_MAX and ctx.mode != "center":
        ctx.apply(ctx.base_profile, center=False, alpha=0.0)
        ctx.log(
            f"[CALIB] {ctx.task_name} (raw:reranking, n={n_rows}) | "
            f"c_target={stats['mean_cos']:.3f}, c_corpus={corpus_stats['mean_cos']:.3f} -> skipped"
        )
        del raw_all
        gc.collect()
        return

    # Reranking retains pure corpus centering because repeated/asymmetric docs skew target means
    # (PairClassification has already returned above).
    use_corpus_mean_only = ctx.task_type == "Reranking"
    if use_corpus_mean_only:
        active_key = prior_key
    else:
        active_key = ctx.base_profile
        ctx.postproc.fit_target_mean_corpus_cov(
            raw_all,
            prior_profile=prior_key,
            profile=active_key,
            mean_weight=ctx.cfg.target_mean_weight,
        )

    if ctx.mode == "center":
        ctx.apply(active_key, center=True, alpha=0.0)
        mean_label = "corpus-mean" if use_corpus_mean_only else "target-mean"
        ctx.log(f"[CALIB] {ctx.task_name} ({mean_label} center, n={n_rows})")
    else:
        anchored_alpha = (
            min(adaptive_alpha, 0.45)
            if (is_near_dup and not use_corpus_mean_only)
            else adaptive_alpha
        )
        reason = "reranking" if use_corpus_mean_only else ("near-dup" if is_near_dup else "small-n")
        mean_tag = "corpus-mean+corpus-cov" if use_corpus_mean_only else "target-mean+corpus-cov"
        ctx.apply(active_key, center=True, alpha=anchored_alpha)
        ctx.log(
            f"[CALIB] {ctx.task_name} ({mean_tag}:{reason}, n={n_rows}, {pair_info}) | "
            f"mean_cos={stats['mean_cos']:.3f}, r_eff={stats['eff_rank']:.3f} -> alpha={anchored_alpha:.2f}"
        )
    del raw_all
    gc.collect()


def _calibrate_train_pool(ctx: _CalibContext) -> None:
    """Strictly inductive calibration fitted exclusively on the training text pool."""
    spec_key, stats = ctx.corpus_prior()
    if _is_isotropic(stats):
        ctx.skip(f"isotropic (mean_cos={stats['mean_cos']:.3f}), skipped", profile=spec_key)
        return

    if ctx.mode == "center":
        ctx.apply(spec_key, center=True, alpha=0.0)
        ctx.log(f"[CALIB] {ctx.task_name} ({spec_key} center only) | mean_cos={stats['mean_cos']:.3f}")
        return

    alpha = _compute_adaptive_alpha(stats)
    ctx.apply(spec_key, center=(alpha > 0.0), alpha=alpha)
    ctx.log(
        f"[CALIB] {ctx.task_name} ({spec_key}) | mean_cos={stats['mean_cos']:.3f}, "
        f"r_eff={stats['eff_rank']:.3f} -> adaptive alpha={alpha:.2f}"
    )


# ── 7. PUBLIC ENTRY POINT ────────────────────────────────────────────────────
def calibrate_for_task(
    st_model: SentenceTransformer,
    task: Any,
    task_type: str,
    batch_size: int = 16,
    config: AdaWhiteConfig | None = None,
    logger: Logger = print,
) -> None:
    """Adaptively calibrate the embedding geometry for a task without using test labels."""
    cfg = config or AdaWhiteConfig()
    postproc: EmbeddingPostProcessing = _find_postproc(st_model)
    is_multi = _is_multi_adapter(st_model)
    base_profile = (
        st_model.active_adapter
        if (is_multi and isinstance(st_model.active_adapter, str))
        else "default"
    )
    # Disable any transform from the previous task before encoding raw calibration embeddings.
    postproc.set_profile(base_profile)
    postproc.center_enabled = False
    postproc.whiten_enabled = False

    ctx = _CalibContext(
        model=st_model,
        postproc=postproc,
        task=task,
        task_name=str(getattr(getattr(task, "metadata", None), "name", "unknown")),
        task_type=_resolve_task_type(task, task_type),
        base_profile=base_profile,
        is_multi=is_multi,
        batch_size=batch_size,
        cfg=cfg,
        mode=cfg.mode.lower(),
        log=logger,
    )

    if ctx.mode == "none":
        ctx.skip("disabled (mode='none')")
        return
    if ctx.mode in ("full_whiten", "static_whiten"):
        _calibrate_static(ctx)
        return
    if ctx.task_type == "Clustering":
        _calibrate_clustering(ctx)
        return

    probe = _extract_task_train_texts_and_probe(task, ctx.task_type, config=cfg, max_samples=3_000)

    if ctx.task_type == "Classification":
        _calibrate_classification_probe(ctx, probe)
        return
    if probe is not None and probe["kind"] == "pair_train" and len(np.unique(probe["scores"])) >= 2:
        _calibrate_pair_probe(ctx, probe)
        return
    if probe is not None and probe["kind"] == "retrieval_dev":
        _calibrate_retrieval_probe(ctx, probe)
        return

    if cfg.source == "unlabeled_target":
        target_data = _sample_unlabeled_target_texts(task, ctx.task_type, config=cfg, max_samples=4_000)
        if target_data is not None:
            _calibrate_unlabeled_target(ctx, target_data)
            return

    _calibrate_train_pool(ctx)