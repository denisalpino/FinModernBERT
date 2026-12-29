from __future__ import annotations

from dataclasses import asdict, dataclass, field
import gc
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Literal

from peft import LoraConfig
from sentence_transformers import SentenceTransformer, models
import torch
from torch import nn

from . import adawhite as _adawhite_mod
from .adawhite import EmbeddingPostProcessing
from .modeling import (
    DTYPE_MAP,
    FP32Pooling,
    MultiAdapterSentenceTransformer,
    _extract_suffix,
    _read_adapter_weights,
)

Logger = Callable[[str], None]

_ASYMMETRIC_TASKS = frozenset({"Retrieval", "Reranking", "Summarization"})
_LORA_KEY_RE = re.compile(r"^(?P<module>.+)\.(?P<part>lora_[AB])\.weight$")


@dataclass
class KnOTSConfig:
    """Configuration for KnOTS (SVD-aligned TIES) LoRA merging and FinMTEB evaluation."""

    base_model_name: str
    artifacts_dir: Path | str
    tokenizer_path: str | None = None
    adapters: list[str] = field(
        default_factory=lambda: list(MultiAdapterSentenceTransformer.ADAPTER_NAMES)
    )
    adapter_weights: dict[str, float] | None = None
    density: float = 0.5
    scaling: float = 1.0
    norm_balance_power: float = 0.0
    svd_tol: float = 1e-7
    use_task_prefixes: bool = True
    max_length: int = 8192
    dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"
    attention: str = "flash_attention_2"
    pooling: Literal["mean_fp32", "cls_fp32"] = "mean_fp32"
    device: str = "cuda"
    task_type_lookup: dict[str, str] = field(default_factory=dict)
    save_merged_dir: Path | None = None


@dataclass
class KnOTSMergeReport:
    """Diagnostic summary of a KnOTS LoRA merge."""

    adapters: list[str]
    adapter_weights: dict[str, float]
    density: float
    scaling: float
    norm_balance_power: float
    pre_scales: dict[str, float]
    layers_merged: int
    mean_effective_rank: float
    max_effective_rank: int
    merged_delta_l2: float
    mean_adapter_delta_l2: float
    delta_norm_ratio: float
    per_adapter_l2_norms: dict[str, float]
    cosine_similarity_matrix: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a JSON-compatible dictionary."""
        return asdict(self)


def _index_linear_modules(encoder: nn.Module) -> dict[str, nn.Linear]:
    """Map canonical module suffixes to all ``nn.Linear`` layers in ``encoder``."""
    by_suffix: dict[str, nn.Linear] = {}
    for name, module in encoder.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        suffix = _extract_suffix(name)
        if suffix in by_suffix:
            raise ValueError(f"Duplicate canonical linear module suffix detected: {suffix!r}")
        by_suffix[suffix] = module
    return by_suffix


def _load_adapter_factors(
    adapter_dir: Path,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float, bool, int]:
    """Load per-module ``(A, B)`` LoRA factors, effective scaling, and fan_in_fan_out flag."""
    lora_cfg = LoraConfig.from_pretrained(str(adapter_dir))
    raw_sd = _read_adapter_weights(adapter_dir)

    r = int(lora_cfg.r)
    alpha = float(lora_cfg.lora_alpha)
    use_rslora = bool(getattr(lora_cfg, "use_rslora", False))
    scale = alpha / math.sqrt(r) if use_rslora else alpha / float(r)
    fan_in_fan_out = bool(getattr(lora_cfg, "fan_in_fan_out", False))

    parts: dict[str, dict[str, torch.Tensor]] = {}
    ignored = 0
    for key, tensor in raw_sd.items():
        if "lora_" not in key:
            ignored += 1
            continue
        suffix = _extract_suffix(key)
        match = _LORA_KEY_RE.match(suffix)
        if match is None:
            ignored += 1
            continue
        mod_suffix = match.group("module")
        part_name = match.group("part")
        parts.setdefault(mod_suffix, {})[part_name] = tensor.detach().cpu()

    factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for mod_suffix, pair in parts.items():
        if "lora_A" not in pair or "lora_B" not in pair:
            raise ValueError(f"[{adapter_dir.name}] Incomplete LoRA A/B pair for {mod_suffix!r}")
        factors[mod_suffix] = (pair["lora_A"], pair["lora_B"])

    if not factors:
        raise ValueError(f"No LoRA A/B tensors found in {adapter_dir}")
    return factors, scale, fan_in_fan_out, ignored


def _qr_svd_concat_lora(
    b_scaled_list: list[torch.Tensor],
    a_list: list[torch.Tensor],
    svd_tol: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Compute the exact thin SVD of ``[B_1 A_1, ..., B_K A_K]`` via low-rank QR reduction.

    Given ``B_i`` of shape ``(d_out, r_i)`` and ``A_i`` of shape ``(r_i, d_in)`` in FP64,
    returns ``(U, S, V_stack)`` such that ``U @ diag(S) @ V_stack[i] == B_i @ A_i``
    for every task ``i`` up to floating-point precision, with ``U.T @ U == I`` and
    ``sum_i V_stack[i] @ V_stack[i].T == I``.
    """
    b_cat = torch.cat(b_scaled_list, dim=1)  # (d_out, sum r_i)
    q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")  # (d_out, p), (p, sum r_i)

    m_blocks: list[torch.Tensor] = []
    q_a_list: list[torch.Tensor] = []
    col_offset = 0
    for b_i, a_i in zip(b_scaled_list, a_list):
        r_i = b_i.shape[1]
        r_b_i = r_b[:, col_offset : col_offset + r_i]  # (p, r_i)
        col_offset += r_i

        q_a_i, r_a_i = torch.linalg.qr(a_i.T, mode="reduced")  # (d_in, q_i), (q_i, r_i)
        m_blocks.append(r_b_i @ r_a_i.T)  # (p, q_i)
        q_a_list.append(q_a_i)

    m_mat = torch.cat(m_blocks, dim=1)  # (p, sum q_i)
    u_hat, s_vals, vh_hat = torch.linalg.svd(m_mat, full_matrices=False)

    if s_vals.numel() == 0 or float(s_vals[0].item()) <= 0.0:
        return None

    keep = s_vals > (svd_tol * s_vals[0])
    if not bool(keep.any()):
        return None

    u_mat = q_b @ u_hat[:, keep]  # (d_out, m_eff)
    s_kept = s_vals[keep]  # (m_eff,)
    vh_kept = vh_hat[keep, :]  # (m_eff, sum q_i)

    v_tasks: list[torch.Tensor] = []
    q_offset = 0
    for q_a_i in q_a_list:
        q_i = q_a_i.shape[1]
        vh_i = vh_kept[:, q_offset : q_offset + q_i]  # (m_eff, q_i)
        q_offset += q_i
        v_tasks.append(vh_i @ q_a_i.T)  # (m_eff, d_in)

    return u_mat, s_kept, torch.stack(v_tasks, dim=0)  # (K, m_eff, d_in)


def _ties_merge_v(
    v_stack: torch.Tensor,
    s_vals: torch.Tensor,
    weights: torch.Tensor,
    density: float,
) -> torch.Tensor:
    """Apply KnOTS-TIES: prune by |Sigma @ V_i^T|, then elect sign & disjoint mean on V_i^T."""
    if not (0.0 < density <= 1.0):
        raise ValueError(f"KnOTS density must be in (0, 1], got {density}")

    if density >= 1.0:
        trimmed = v_stack
    else:
        # KnOTS paper exception for TIES: scale is retained in Sigma, not in V_i^T.
        sv_stack = v_stack * s_vals[None, :, None]
        trimmed = torch.zeros_like(v_stack)
        for i in range(v_stack.shape[0]):
            flat_mag = sv_stack[i].abs().reshape(-1)
            flat_v = v_stack[i].reshape(-1)
            k_keep = max(1, min(flat_v.numel(), int(round(density * flat_v.numel()))))
            top_idx = torch.argsort(flat_mag, descending=True)[:k_keep]
            kept_flat = torch.zeros_like(flat_v)
            kept_flat[top_idx] = flat_v[top_idx]
            trimmed[i] = kept_flat.view_as(v_stack[i])

    w = weights.to(dtype=v_stack.dtype, device=v_stack.device)[:, None, None]
    weighted_trimmed = trimmed * w
    elected_sign = torch.sign(weighted_trimmed.sum(dim=0))  # (m_eff, d_in)

    agree = (torch.sign(trimmed) == elected_sign.unsqueeze(0)) & (elected_sign.unsqueeze(0) != 0)
    numerator = (weighted_trimmed * agree).sum(dim=0)
    denominator = (w * agree).sum(dim=0)
    return torch.where(denominator > 0, numerator / denominator.clamp_min(1e-12), torch.zeros_like(numerator))


@torch.no_grad()
def merge_loras_knots(
    encoder: nn.Module,
    adapters_root: Path,
    adapter_names: list[str],
    *,
    adapter_weights: dict[str, float] | None = None,
    density: float = 0.5,
    scaling: float = 1.0,
    norm_balance_power: float = 0.0,
    svd_tol: float = 1e-7,
    compute_device: str | torch.device | None = None,
    logger: Logger = print,
) -> tuple[nn.Module, KnOTSMergeReport]:
    """Merge multiple LoRA adapters into ``encoder`` weights in-place via KnOTS-TIES.

    Runs per-layer QR/SVD/TIES on CUDA in FP32 when available (bypassing CPU LAPACK/OpenMP
    contention and keeping extra VRAM under ~100 MB), or falls back to CPU FP64.
    When ``norm_balance_power > 0``, each adapter delta is pre-scaled before SVD by
    ``(mean_norm / adapter_norm) ** norm_balance_power`` while diagnostic norms and
    cosine similarities remain reported on the original unscaled adapters.
    """
    if len(adapter_names) < 2:
        raise ValueError(f"KnOTS merging requires at least 2 adapters, got {adapter_names}")

    dev = torch.device(compute_device or ("cuda" if torch.cuda.is_available() else "cpu"))
    compute_dtype = torch.float32 if dev.type == "cuda" else torch.float64
    eff_svd_tol = max(float(svd_tol), 1e-6) if compute_dtype == torch.float32 else float(svd_tol)

    adapters_root = Path(adapters_root)
    weight_map = {name: float((adapter_weights or {}).get(name, 1.0)) for name in adapter_names}
    if any(w <= 0.0 for w in weight_map.values()):
        raise ValueError(f"All adapter weights must be positive, got {weight_map}")
    weights_t = torch.tensor([weight_map[n] for n in adapter_names], dtype=compute_dtype, device=dev)

    linear_modules = _index_linear_modules(encoder)
    loaded: dict[str, tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float, bool]] = {}
    for ad_name in adapter_names:
        ad_dir = adapters_root / ad_name
        if not ad_dir.is_dir():
            raise FileNotFoundError(f"Adapter directory not found: {ad_dir}")
        factors, scale, fan_in_fan_out, ignored = _load_adapter_factors(ad_dir)
        loaded[ad_name] = (factors, scale, fan_in_fan_out)
        logger(
            f"[KnOTS] Loaded {ad_name:20s} | layers={len(factors)} | "
            f"scale={scale:.4f} | weight={weight_map[ad_name]:.2f} | ignored={ignored}"
        )

    all_adapter_suffixes = sorted({mod for factors, _, _ in loaded.values() for mod in factors})
    missing = [s for s in all_adapter_suffixes if s not in linear_modules]
    missing_encoder_layers = [s for s in missing if s.startswith("layers.")]
    if missing_encoder_layers:
        raise KeyError(
            f"Encoder LoRA target modules not found: {missing_encoder_layers[:5]} "
            f"(total {len(missing_encoder_layers)})"
        )
    if missing:
        logger(f"[KnOTS] Ignoring non-encoder LoRA modules not in base encoder: {missing}")

    target_suffixes = [s for s in all_adapter_suffixes if s in linear_modules]
    if not target_suffixes:
        raise KeyError("No LoRA target modules matched any nn.Linear layer in the base encoder.")

    if norm_balance_power != 0.0:
        raw_sq_norms = {ad_name: 0.0 for ad_name in adapter_names}
        for mod_suffix in target_suffixes:
            for ad_name in adapter_names:
                factors, scale, _ = loaded[ad_name]
                if mod_suffix not in factors:
                    continue
                a_raw, b_raw = factors[mod_suffix]
                a_t = a_raw.to(device=dev, dtype=compute_dtype)
                b_t = b_raw.to(device=dev, dtype=compute_dtype) * scale
                raw_sq_norms[ad_name] += float(
                    torch.sum((b_t.T @ b_t) * (a_t @ a_t.T), dtype=torch.float64).item()
                )
        raw_norms = {k: math.sqrt(max(v, 1e-24)) for k, v in raw_sq_norms.items()}
        mean_raw_norm = sum(raw_norms.values()) / len(raw_norms)
        pre_scales = {k: (mean_raw_norm / v) ** float(norm_balance_power) for k, v in raw_norms.items()}
        logger(
            f"[KnOTS] Pre-SVD norm balance (p={norm_balance_power:.2f}): "
            + ", ".join(f"{k}={v:.3f}" for k, v in pre_scales.items())
        )
    else:
        pre_scales = {ad_name: 1.0 for ad_name in adapter_names}

    logger(f"[KnOTS] Merging {len(target_suffixes)} layers on {dev} ({compute_dtype})...")
    t0 = time.perf_counter()

    n_adapters = len(adapter_names)
    gram_matrix = torch.zeros((n_adapters, n_adapters), dtype=torch.float64)
    merged_sq_norm = 0.0
    eff_ranks: list[int] = []
    total_layers = len(target_suffixes)

    for idx, mod_suffix in enumerate(target_suffixes, 1):
        module = linear_modules[mod_suffix]
        d_out, d_in = module.weight.shape

        b_scaled_list: list[torch.Tensor] = []
        a_list: list[torch.Tensor] = []
        for ad_name in adapter_names:
            factors, scale, fan_in_fan_out = loaded[ad_name]
            if mod_suffix not in factors:
                b_scaled_list.append(torch.zeros((d_out, 1), dtype=compute_dtype, device=dev))
                a_list.append(torch.zeros((1, d_in), dtype=compute_dtype, device=dev))
                continue

            a_raw, b_raw = factors[mod_suffix]
            a_t = a_raw.to(device=dev, dtype=compute_dtype)
            b_t = b_raw.to(device=dev, dtype=compute_dtype) * scale
            if fan_in_fan_out:
                b_t, a_t = a_t.T.contiguous(), b_t.T.contiguous()

            if b_t.shape[0] != d_out or a_t.shape[1] != d_in:
                raise ValueError(
                    f"Shape mismatch on {mod_suffix} for {ad_name}: "
                    f"B={tuple(b_t.shape)}, A={tuple(a_t.shape)} vs W={(d_out, d_in)}"
                )
            b_scaled_list.append(b_t)
            a_list.append(a_t)

        # Exact Frobenius inner products <DeltaW_i, DeltaW_j> on original unscaled adapters.
        for i in range(n_adapters):
            for j in range(i, n_adapters):
                inner = float(
                    torch.sum(
                        (b_scaled_list[i].T @ b_scaled_list[j]) * (a_list[i] @ a_list[j].T),
                        dtype=torch.float64,
                    ).item()
                )
                gram_matrix[i, j] += inner
                if i != j:
                    gram_matrix[j, i] += inner

        b_for_svd = [
            b_t * pre_scales[ad_name]
            for b_t, ad_name in zip(b_scaled_list, adapter_names)
        ]
        svd_out = _qr_svd_concat_lora(b_for_svd, a_list, svd_tol=eff_svd_tol)
        if svd_out is None:
            continue

        u_mat, s_vals, v_stack = svd_out
        eff_ranks.append(int(s_vals.numel()))

        v_merged = _ties_merge_v(v_stack, s_vals=s_vals, weights=weights_t, density=density)
        delta_w = (scaling * (u_mat * s_vals.unsqueeze(0))) @ v_merged  # (d_out, d_in)
        merged_sq_norm += float(torch.sum(delta_w * delta_w, dtype=torch.float64).item())

        w_orig = module.weight.detach().to(device=dev, dtype=compute_dtype)
        w_new = (w_orig + delta_w).to(device=module.weight.device, dtype=module.weight.dtype)
        module.weight.data.copy_(w_new)

        if idx == 1 or idx % 20 == 0 or idx == total_layers:
            logger(f"[KnOTS] Progress: {idx}/{total_layers} layers ({time.perf_counter() - t0:.2f}s)")

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    norms = torch.sqrt(torch.diagonal(gram_matrix).clamp_min(1e-24))
    cos_mat = gram_matrix / (norms.unsqueeze(1) * norms.unsqueeze(0))

    per_adapter_norms = {ad_name: round(float(norms[i].item()), 6) for i, ad_name in enumerate(adapter_names)}
    cosine_dict = {
        ad_i: {ad_j: round(float(cos_mat[i, j].item()), 4) for j, ad_j in enumerate(adapter_names)}
        for i, ad_i in enumerate(adapter_names)
    }

    merged_l2 = math.sqrt(merged_sq_norm)
    mean_adapter_l2 = float(norms.mean().item())
    norm_ratio = merged_l2 / max(mean_adapter_l2, 1e-12)

    report = KnOTSMergeReport(
        adapters=list(adapter_names),
        adapter_weights=weight_map,
        density=float(density),
        scaling=float(scaling),
        norm_balance_power=float(norm_balance_power),
        pre_scales={k: round(float(v), 4) for k, v in pre_scales.items()},
        layers_merged=len(eff_ranks),
        mean_effective_rank=round(sum(eff_ranks) / max(1, len(eff_ranks)), 2),
        max_effective_rank=max(eff_ranks) if eff_ranks else 0,
        merged_delta_l2=round(merged_l2, 6),
        mean_adapter_delta_l2=round(mean_adapter_l2, 6),
        delta_norm_ratio=round(norm_ratio, 4),
        per_adapter_l2_norms=per_adapter_norms,
        cosine_similarity_matrix=cosine_dict,
    )

    logger(
        f"[KnOTS] Merged {report.layers_merged} linear layers in {time.perf_counter() - t0:.2f}s | "
        f"density={density:.2f}, scaling={scaling:.2f}, norm_p={norm_balance_power:.2f} | "
        f"mean_rank={report.mean_effective_rank:.1f} (max={report.max_effective_rank}) | "
        f"||dW_merged||_F={merged_l2:.4f} ({norm_ratio:.2f}x mean adapter norm)"
    )
    assert merged_l2 > 1e-6, "Merged weight delta is near zero; check adapter paths and KnOTS settings."
    return encoder, report


class MergedAdapterSentenceTransformer(SentenceTransformer):
    """Single-backbone SentenceTransformer produced by KnOTS merging, compatible with FinMTEB + AdaWhite.

    Preserves the exact task-specific query/passage prefixes of ``MultiAdapterSentenceTransformer``
    when ``use_task_prefixes=True`` so that LoRA merging ablations isolate weight interference
    without introducing prompt mismatch.
    """

    def __init__(
        self,
        modules: list[nn.Module],
        *,
        use_task_prefixes: bool = True,
        task_type_lookup: dict[str, str] | None = None,
        device: str = "cuda",
    ) -> None:
        super().__init__(modules=modules, device=device)
        self.use_task_prefixes = bool(use_task_prefixes)
        self.task_type_lookup = dict(task_type_lookup or {})
        self.current_task_type: str = "Retrieval"
        self.current_task_name: str | None = None
        self.active_adapter: str = "knots_merged_asym" if self.use_task_prefixes else "knots_merged"

        # Register task hints so AdaWhite's corpus prior encodes with matching prefix conventions.
        _adawhite_mod._ADAPTER_TASK_HINTS.setdefault("knots_merged_asym", "Retrieval")
        _adawhite_mod._ADAPTER_TASK_HINTS.setdefault("knots_merged_sym", "Clustering")
        _adawhite_mod._ADAPTER_TASK_HINTS.setdefault("knots_merged", "Clustering")

        self.set_task_context(task_type="Retrieval")

    def _resolve_task_type(
        self,
        task_type: str | None = None,
        task_name: str | None = None,
    ) -> str:
        return (
            task_type
            or (self.task_type_lookup.get(task_name) if task_name else None)
            or self.current_task_type
            or "Retrieval"
        )

    def _profile_for_task(self, resolved_type: str) -> str:
        if not self.use_task_prefixes:
            return "knots_merged"
        is_asym = any(k.lower() in resolved_type.lower() for k in _ASYMMETRIC_TASKS)
        return "knots_merged_asym" if is_asym else "knots_merged_sym"

    def _sync_postprocessing_profile(self, profile: str) -> None:
        if len(self) > 2 and isinstance(self[2], EmbeddingPostProcessing):
            self[2].ensure_profile(profile, device=self.device)
            cur = self[2].active_profile
            if not (isinstance(cur, str) and cur.startswith(f"{profile}__")):
                self[2].set_profile(profile)

    def set_task_context(
        self,
        task_type: str | None = None,
        task_name: str | None = None,
    ) -> None:
        """Update active task metadata and synchronize the AdaWhite profile."""
        if task_name is not None:
            self.current_task_name = task_name
            if task_type is None and task_name in self.task_type_lookup:
                task_type = self.task_type_lookup[task_name]
        if task_type is not None:
            self.current_task_type = task_type

        profile = self._profile_for_task(self.current_task_type)
        self.active_adapter = profile
        self._sync_postprocessing_profile(profile)

    def _prepare_inputs(
        self,
        sentences: list[str] | str,
        *,
        task_type: str | None = None,
        task_name: str | None = None,
        prompt_name: str | None = None,
        is_query: bool | None = None,
    ) -> list[str] | str:
        resolved_type = self._resolve_task_type(task_type=task_type, task_name=task_name)
        profile = self._profile_for_task(resolved_type)
        self.active_adapter = profile
        self._sync_postprocessing_profile(profile)

        if not self.use_task_prefixes or profile != "knots_merged_asym":
            return sentences

        query_flag = (
            is_query is True
            or (prompt_name is not None and "query" in str(prompt_name).lower())
        )
        prefix = "query: " if query_flag else "passage: "
        return prefix + sentences if isinstance(sentences, str) else [prefix + s for s in sentences]

    def encode(
        self,
        sentences: list[str] | str,
        batch_size: int = 32,
        show_progress_bar: bool | None = None,
        output_value: str = "sentence_embedding",
        convert_to_numpy: bool = True,
        convert_to_tensor: bool = False,
        device: str | None = None,
        normalize_embeddings: bool = True,
        **kwargs: Any,
    ):
        """Encode inputs with optional task prefixing, FP32 pooling, and AdaWhite calibration."""
        prepared = self._prepare_inputs(
            sentences,
            task_type=kwargs.pop("task_type", None),
            task_name=kwargs.pop("task_name", None),
            prompt_name=kwargs.pop("prompt_name", None),
            is_query=kwargs.pop("is_query", None),
        )
        kwargs.pop("prompt", None)
        return super().encode(
            prepared,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            output_value=output_value,
            convert_to_numpy=convert_to_numpy,
            convert_to_tensor=convert_to_tensor,
            device=device,
            normalize_embeddings=normalize_embeddings,
            **kwargs,
        )

    def encode_queries(self, queries: list[str], batch_size: int = 32, **kwargs: Any):
        """Encode retrieval/reranking queries."""
        kwargs["is_query"] = True
        return self.encode(queries, batch_size=batch_size, **kwargs)

    def encode_corpus(self, corpus: list[dict[str, Any] | str], batch_size: int = 32, **kwargs: Any):
        """Encode retrieval/reranking corpus passages."""
        texts = [
            f"{doc.get('title') or ''} {doc.get('text') or ''}".strip()
            if isinstance(doc, dict)
            else str(doc)
            for doc in corpus
        ]
        kwargs["is_query"] = False
        return self.encode(texts, batch_size=batch_size, **kwargs)


def build_knots_merged_model(
    cfg: KnOTSConfig,
    logger: Logger = print,
) -> tuple[MergedAdapterSentenceTransformer, KnOTSMergeReport]:
    """Load the base DAPT encoder, merge all configured LoRA adapters via KnOTS, and wrap for FinMTEB."""
    model_args = {
        "torch_dtype": DTYPE_MAP[cfg.dtype],
        "attn_implementation": cfg.attention,
    }
    transformer = models.Transformer(
        str(cfg.base_model_name),
        max_seq_length=cfg.max_length,
        model_args=model_args,
        tokenizer_name_or_path=cfg.tokenizer_path,
    )

    adapters_root = Path(cfg.artifacts_dir) / "adapters"
    transformer.auto_model, report = merge_loras_knots(
        transformer.auto_model,
        adapters_root=adapters_root,
        adapter_names=list(cfg.adapters),
        adapter_weights=cfg.adapter_weights,
        density=cfg.density,
        scaling=cfg.scaling,
        norm_balance_power=cfg.norm_balance_power,
        svd_tol=cfg.svd_tol,
        compute_device=cfg.device,
        logger=logger,
    )
    transformer.auto_model.eval()

    if cfg.save_merged_dir is not None:
        save_dir = Path(cfg.save_merged_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        transformer.auto_model.save_pretrained(save_dir)
        transformer.tokenizer.save_pretrained(save_dir)
        (save_dir / "knots_report.json").write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger(f"[KnOTS] Saved merged backbone + report to {save_dir}")

    hidden_size = transformer.auto_model.config.hidden_size
    pooling = FP32Pooling(word_embedding_dimension=hidden_size, mode=cfg.pooling)
    profiles = (
        ["default", "knots_merged_asym", "knots_merged_sym"]
        if cfg.use_task_prefixes
        else ["default", "knots_merged"]
    )
    postproc = EmbeddingPostProcessing(
        embedding_dim=hidden_size,
        center=False,
        whiten=False,
        profiles=profiles,
    )

    st_model = MergedAdapterSentenceTransformer(
        modules=[transformer, pooling, postproc],
        use_task_prefixes=cfg.use_task_prefixes,
        task_type_lookup=cfg.task_type_lookup,
        device=cfg.device,
    )
    st_model.eval()

    gc.collect()
    torch.cuda.empty_cache()
    return st_model, report
