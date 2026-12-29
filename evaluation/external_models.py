from __future__ import annotations

from dataclasses import dataclass, field
import gc
import inspect
from typing import Any, Callable, Literal

import numpy as np
from sentence_transformers import SentenceTransformer, models
import transformers
import torch
import torch.nn.functional as F

from .adawhite import EmbeddingPostProcessing
from .modeling import DTYPE_MAP

Logger = Callable[[str], None]

# (adapter_or_task_name, query_prompt_key, doc_prompt_key)
RouteSpec = tuple[str, str | None, str | None]

# Роутинг для Jina-v5 (4 официальных LoRA-адаптера: retrieval, text-matching, classification, clustering)
JINA_V5_DEFAULT_ROUTING: dict[str, RouteSpec] = {
    "Retrieval":                 ("retrieval",      "query", "document"),
    "Reranking":                 ("retrieval",      "query", "document"),
    "Summarization":             ("text-matching",  None,    None),
    "STS":                       ("text-matching",  None,    None),
    "SemanticTextualSimilarity": ("text-matching",  None,    None),
    "PairClassification":        ("text-matching",  None,    None),
    "Classification":            ("classification", None,    None),
    "Clustering":                ("clustering",     None,    None),
}

# Роутинг для Jasper-Token-Compression-600M (один энкодер, query-промпт для асимметричных задач)
JASPER_DEFAULT_ROUTING: dict[str, RouteSpec] = {
    "Retrieval":                 ("default", "query", None),
    "Reranking":                 ("default", "query", None),
    "Summarization":             ("default", None,    None),
    "STS":                       ("default", None,    None),
    "SemanticTextualSimilarity": ("default", None,    None),
    "PairClassification":        ("default", None,    None),
    "Classification":            ("default", None,    None),
    "Clustering":                ("default", None,    None),
}


@dataclass
class ExternalModelConfig:
    """Конфигурация внешнего HuggingFace SentenceTransformer для FinMTEB + AdaWhite."""

    preset: Literal["jasper", "jina_v5", "generic"]
    model_id: str
    max_length: int = 8192
    dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"
    attention: str | None = "flash_attention_2"
    trust_remote_code: bool = True
    device: str = "cuda"
    # Опциональные параметры под конкретные модели:
    # Например, для Jasper: {"compression_ratio": 0.33} (если поддерживается вашим чекпоинтом)
    extra_encode_kwargs: dict[str, Any] = field(default_factory=dict)
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    tokenizer_kwargs: dict[str, Any] = field(default_factory=dict)
    # Явное переопределение роутинга при необходимости
    task_routing: dict[str, RouteSpec] | None = None
    task_type_lookup: dict[str, str] = field(default_factory=dict)
    # Авто-уменьшение батча при CUDA OOM на 8K-документах
    oom_backoff: bool = True


def _strip_trailing_normalize(st_model: SentenceTransformer, logger: Logger) -> bool:
    """Убирает финальный models.Normalize, чтобы AdaWhite видел ненормализованные векторы."""
    module_keys = list(st_model._modules.keys())
    if not module_keys:
        return False
    last_key = module_keys[-1]
    if isinstance(st_model._modules[last_key], models.Normalize):
        del st_model._modules[last_key]
        logger(f"[EXT] Removed trailing models.Normalize (slot '{last_key}') for AdaWhite compatibility.")
        return True
    return False


def _detect_prompt_key(
    available_prompts: dict[str, str],
    adapter_name: str,
    role: str | None,
) -> str | None:
    """Подбирает существующий ключ в st_model.prompts (учитывает варианты вроде 'retrieval.query' и 'query')."""
    if not available_prompts:
        return None
    candidates: list[str] = []
    if role is not None:
        alt_roles = [role]
        if role == "document":
            alt_roles.append("passage")
        elif role == "passage":
            alt_roles.append("document")
        for r in alt_roles:
            candidates.extend([
                f"{adapter_name}.{r}",
                f"{adapter_name}_{r}",
                r,
            ])
    else:
        candidates.append(adapter_name)

    for cand in candidates:
        if cand in available_prompts:
            return cand
    return None


class ExternalEvalWrapper:
    """Adapter wrapper exposing external SentenceTransformer models to FinMTEB and AdaWhite.

    Handles task-aware adapter/prompt routing (e.g., Jina-v5, Jasper), automatic CUDA OOM
    batch-size backoff, and FP32 post-hoc AdaWhite calibration on CPU without mutating
    custom ``trust_remote_code`` model internals.
    """

    def __init__(
        self,
        st_model: SentenceTransformer,
        cfg: ExternalModelConfig,
        logger: Logger = print,
    ) -> None:
        """Initialize the evaluation wrapper and infer the embedding dimensionality.

        Args:
            st_model: Pre-loaded ``SentenceTransformer`` instance.
            cfg: External model routing and inference configuration.
            logger: Callable used for structured status logging.
        """
        self.st_model = st_model
        self.cfg = cfg
        self._logger = logger
        self.task_type_lookup = dict(cfg.task_type_lookup or {})

        if cfg.task_routing is not None:
            self.task_routing = dict(cfg.task_routing)
        elif cfg.preset == "jina_v5":
            self.task_routing = dict(JINA_V5_DEFAULT_ROUTING)
        elif cfg.preset == "jasper":
            self.task_routing = dict(JASPER_DEFAULT_ROUTING)
        else:
            self.task_routing = {k: ("default", None, None) for k in JASPER_DEFAULT_ROUTING}

        self.available_prompts: dict[str, str] = dict(getattr(st_model, "prompts", None) or {})
        encode_sig = inspect.signature(st_model.encode)
        self._encode_params = set(encode_sig.parameters.keys())
        self._accepts_var_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in encode_sig.parameters.values()
        )
        self._auto_model = getattr(st_model[0], "auto_model", None) if len(st_model) > 0 else None
        self._has_peft_set_adapter = hasattr(self._auto_model, "set_adapter")

        profiles = list(dict.fromkeys(["default", *(spec[0] for spec in self.task_routing.values())]))
        self.current_task_type: str = "Retrieval"
        self.current_task_name: str | None = None
        self.active_adapter: str = profiles[0]
        self.postproc: EmbeddingPostProcessing | None = None

        # Infer output dimensionality, falling back to a single-item probe if unspecified.
        emb_dim = st_model.get_sentence_embedding_dimension()
        if emb_dim is None:
            probe_vec = self._run_st_encode(["test"], batch_size=1, task_type="Retrieval", is_query=False)
            emb_dim = int(probe_vec.shape[-1])
        self.embedding_dim = int(emb_dim)

        self.postproc = EmbeddingPostProcessing(
            embedding_dim=self.embedding_dim,
            center=False,
            whiten=False,
            profiles=profiles,
        )
        self.set_task_context(task_type="Retrieval")

        self._logger(
            f"[EXT] Ready: preset={cfg.preset} | model={cfg.model_id} | dim={self.embedding_dim} | "
            f"profiles={profiles} | prompts={list(self.available_prompts.keys())} | "
            f"peft_set_adapter={self._has_peft_set_adapter}"
        )

    @property
    def device(self) -> torch.device:
        """Return the execution device of the underlying SentenceTransformer."""
        return self.st_model.device

    @property
    def model_card_data(self) -> Any:
        """Expose SentenceTransformer model card metadata for MTEB reporting."""
        return getattr(self.st_model, "model_card_data", None)

    def eval(self) -> ExternalEvalWrapper:
        """Set both the underlying encoder and post-processing module to evaluation mode."""
        self.st_model.eval()
        if self.postproc is not None:
            self.postproc.eval()
        return self

    def _resolve_route(
        self,
        task_type: str | None = None,
        task_name: str | None = None,
    ) -> RouteSpec:
        """Resolve ``(adapter_name, query_role, doc_role)`` for the given task metadata."""
        resolved = (
            task_type
            or (self.task_type_lookup.get(task_name) if task_name else None)
            or self.current_task_type
            or "Retrieval"
        )
        if resolved in self.task_routing:
            return self.task_routing[resolved]
        for key, route in self.task_routing.items():
            if key.lower() in resolved.lower():
                return route
        return self.task_routing.get("Retrieval", ("default", None, None))

    def _sync_postproc_profile(self, profile: str) -> None:
        """Ensure the active AdaWhite profile matches the active adapter."""
        if self.postproc is None:
            return
        self.postproc.ensure_profile(profile)
        cur = self.postproc.active_profile
        if not (isinstance(cur, str) and cur.startswith(f"{profile}__")):
            self.postproc.set_profile(profile)

    def _switch_adapter_if_needed(self, adapter_name: str) -> None:
        """Activate the target PEFT adapter when supported and sync calibration state."""
        if adapter_name != "default" and self._has_peft_set_adapter:
            try:
                self._auto_model.set_adapter(adapter_name)
            except Exception:
                # Some model revisions route adapters dynamically via the ``task`` kwarg in encode().
                pass
        self.active_adapter = adapter_name
        self._sync_postproc_profile(adapter_name)

    def set_task_context(
        self,
        task_type: str | None = None,
        task_name: str | None = None,
    ) -> None:
        """Update active task metadata, adapter routing, and post-processing profile."""
        if task_name is not None:
            self.current_task_name = task_name
            if task_type is None and task_name in self.task_type_lookup:
                task_type = self.task_type_lookup[task_name]
        if task_type is not None:
            self.current_task_type = task_type

        adapter_name, _, _ = self._resolve_route(self.current_task_type, self.current_task_name)
        self._switch_adapter_if_needed(adapter_name)

    def _build_st_kwargs(
        self,
        *,
        task_type: str | None,
        task_name: str | None,
        is_query: bool | None,
        incoming_prompt_name: str | None,
    ) -> dict[str, Any]:
        """Construct model-specific keyword arguments for ``SentenceTransformer.encode``."""
        adapter_name, q_role, d_role = self._resolve_route(task_type=task_type, task_name=task_name)
        self._switch_adapter_if_needed(adapter_name)

        query_flag = (
            is_query is True
            or (
                is_query is None
                and incoming_prompt_name is not None
                and "query" in str(incoming_prompt_name).lower()
            )
        )
        role = q_role if query_flag else d_role
        prompt_key = _detect_prompt_key(self.available_prompts, adapter_name, role)

        kw: dict[str, Any] = {}
        if prompt_key is not None:
            kw["prompt_name"] = prompt_key

        if self.cfg.preset == "jina_v5" and adapter_name != "default":
            if "task" in self._encode_params or self._accepts_var_kwargs:
                kw["task"] = adapter_name

        for key, value in self.cfg.extra_encode_kwargs.items():
            if key in self._encode_params or self._accepts_var_kwargs:
                kw[key] = value

        return kw

    def _run_st_encode(
        self,
        sentences: list[str] | str,
        *,
        batch_size: int,
        task_type: str | None,
        task_name: str | None = None,
        is_query: bool | None = None,
        incoming_prompt_name: str | None = None,
        show_progress_bar: bool | None = False,
    ) -> np.ndarray:
        """Encode inputs into raw (unnormalized) FP32 NumPy vectors with OOM backoff."""
        st_kw = self._build_st_kwargs(
            task_type=task_type,
            task_name=task_name,
            is_query=is_query,
            incoming_prompt_name=incoming_prompt_name,
        )

        cur_bs = max(1, int(batch_size))
        while True:
            try:
                with torch.inference_mode():
                    arr = self.st_model.encode(
                        sentences,
                        batch_size=cur_bs,
                        show_progress_bar=show_progress_bar,
                        convert_to_numpy=True,
                        convert_to_tensor=False,
                        normalize_embeddings=False,
                        **st_kw,
                    )
                return np.asarray(arr, dtype=np.float32)
            except torch.cuda.OutOfMemoryError:
                if not self.cfg.oom_backoff or cur_bs <= 1:
                    raise
                gc.collect()
                torch.cuda.empty_cache()
                cur_bs = max(1, cur_bs // 2)
                self._logger(
                    f"[EXT][OOM] Reducing batch_size -> {cur_bs} for task={self.current_task_name}"
                )
            except TypeError as err:
                # Drop optional kwargs unsupported by a specific remote-code revision.
                dropped = False
                for key in ("task", *self.cfg.extra_encode_kwargs.keys()):
                    if key in st_kw and key in str(err):
                        self._logger(f"[EXT][WARN] Dropping unsupported encode kwarg '{key}': {err}")
                        st_kw.pop(key, None)
                        dropped = True
                if not dropped:
                    raise

    def encode(
        self,
        sentences: list[str] | str,
        batch_size: int = 16,
        show_progress_bar: bool | None = None,
        convert_to_numpy: bool = True,
        convert_to_tensor: bool = False,
        normalize_embeddings: bool = True,
        **kwargs: Any,
    ) -> np.ndarray | torch.Tensor:
        """Encode text(s) with task routing, optional AdaWhite calibration, and L2 normalization.

        Args:
            sentences: Input string or sequence of strings.
            batch_size: Initial encoding batch size (halved automatically on CUDA OOM if enabled).
            show_progress_bar: Whether to display the SentenceTransformer progress bar.
            convert_to_numpy: Return a FP32 NumPy array when ``True`` (ignored if ``convert_to_tensor=True``).
            convert_to_tensor: Return a FP32 CPU ``torch.Tensor`` when ``True``.
            normalize_embeddings: Apply final FP32 L2 normalization after post-processing.
            **kwargs: Optional MTEB/AdaWhite routing arguments (``task_type``, ``task_name``,
                ``is_query``, ``prompt_name``).

        Returns:
            Encoded embeddings as a FP32 NumPy array or PyTorch tensor.
        """
        task_type = kwargs.pop("task_type", None)
        task_name = kwargs.pop("task_name", None)
        is_query = kwargs.pop("is_query", None)
        incoming_prompt_name = kwargs.pop("prompt_name", None)
        kwargs.pop("prompt", None)

        single_input = isinstance(sentences, str)
        raw_np = self._run_st_encode(
            sentences,
            batch_size=batch_size,
            task_type=task_type,
            task_name=task_name,
            is_query=is_query,
            incoming_prompt_name=incoming_prompt_name,
            show_progress_bar=show_progress_bar,
        )

        # Apply AdaWhite and L2 normalization in FP32 on CPU to avoid extra VRAM overhead.
        emb = torch.from_numpy(raw_np).float()
        if emb.ndim == 1:
            emb = emb.unsqueeze(0)

        if self.postproc is not None and (self.postproc.center_enabled or self.postproc.whiten_enabled):
            emb = self.postproc({"sentence_embedding": emb})["sentence_embedding"]

        if normalize_embeddings and emb.numel() > 0:
            emb = F.normalize(emb, p=2, dim=-1)

        if single_input:
            emb = emb.squeeze(0)

        if convert_to_tensor:
            return emb
        if convert_to_numpy:
            return emb.numpy().astype(np.float32)
        return emb

    def encode_queries(
        self,
        queries: list[str],
        batch_size: int = 16,
        **kwargs: Any,
    ) -> np.ndarray | torch.Tensor:
        """Encode retrieval/reranking queries using the query-side prompt/adapter route."""
        kwargs["is_query"] = True
        return self.encode(queries, batch_size=batch_size, **kwargs)

    def encode_corpus(
        self,
        corpus: list[dict[str, Any] | str],
        batch_size: int = 16,
        **kwargs: Any,
    ) -> np.ndarray | torch.Tensor:
        """Encode retrieval/reranking documents using the document-side prompt/adapter route."""
        texts = [
            f"{doc.get('title') or ''} {doc.get('text') or ''}".strip()
            if isinstance(doc, dict)
            else str(doc)
            for doc in corpus
        ]
        kwargs["is_query"] = False
        return self.encode(texts, batch_size=batch_size, **kwargs)

    def smoke_test(self) -> None:
        """Run a lightweight sanity check across all seven FinMTEB task categories."""
        sample = ["Apple reported Q4 revenue of $94.9B, beating consensus estimates."]
        categories = (
            "Retrieval",
            "Reranking",
            "Summarization",
            "STS",
            "PairClassification",
            "Classification",
            "Clustering",
        )
        for task_type in categories:
            self.set_task_context(task_type=task_type)
            vec = self.encode(
                sample,
                batch_size=1,
                normalize_embeddings=True,
                is_query=(task_type in ("Retrieval", "Reranking")),
            )
            norm = float(np.linalg.norm(vec[0]))
            assert np.isfinite(vec).all(), f"NaN/Inf detected for task_type={task_type}"
            self._logger(
                f"[SMOKE] {task_type:18s} | adapter={self.active_adapter:14s} | "
                f"shape={vec.shape} | L2={norm:.4f}"
            )


def build_external_model(
    cfg: ExternalModelConfig,
    logger: Logger = print,
) -> ExternalEvalWrapper:
    """Load an external HuggingFace SentenceTransformer wrapped for FinMTEB + AdaWhite."""
    target_dtype = DTYPE_MAP[cfg.dtype]
    tf_major = int(transformers.__version__.split(".", 1)[0])
    dtype_key = "dtype" if tf_major >= 5 else "torch_dtype"

    model_kwargs: dict[str, Any] = {
        dtype_key: target_dtype,
        **cfg.model_kwargs,
    }
    config_kwargs: dict[str, Any] = {}
    if cfg.attention:
        model_kwargs["attn_implementation"] = cfg.attention
        config_kwargs["_attn_implementation"] = cfg.attention

    logger(
        f"[EXT] Loading {cfg.model_id} "
        f"(preset={cfg.preset}, dtype={cfg.dtype}, attn={cfg.attention})..."
    )
    st_model = SentenceTransformer(
        cfg.model_id,
        trust_remote_code=cfg.trust_remote_code,
        device=cfg.device,
        model_kwargs=model_kwargs,
        config_kwargs=config_kwargs or None,
        tokenizer_kwargs=cfg.tokenizer_kwargs or None,
    )

    # Проверяем реальный dtype/device после custom_st.py и кастим при тихом откате в FP32
    inner = getattr(st_model[0], "model", getattr(st_model[0], "auto_model", st_model[0]))
    actual_dtype = next(inner.parameters()).dtype
    if actual_dtype != target_dtype or str(st_model.device) != str(torch.device(cfg.device)):
        logger(f"[EXT][FIX] Recasting model {actual_dtype} -> {target_dtype} on {cfg.device}")
        st_model.to(device=cfg.device, dtype=target_dtype)

    st_model.max_seq_length = int(cfg.max_length)
    st_model.eval()

    inner = getattr(st_model[0], "model", getattr(st_model[0], "auto_model", st_model[0]))
    logger(
        f"[EXT] Active backend: device={next(inner.parameters()).device} | "
        f"dtype={next(inner.parameters()).dtype} | "
        f"attn={getattr(inner.config, '_attn_implementation', None)}"
    )

    _strip_trailing_normalize(st_model, logger=logger)
    wrapper = ExternalEvalWrapper(st_model=st_model, cfg=cfg, logger=logger)
    wrapper.eval()

    gc.collect()
    torch.cuda.empty_cache()
    return wrapper
