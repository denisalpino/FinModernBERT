from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
import re
from typing import Callable, Literal

from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file as load_safetensors
from sentence_transformers import SentenceTransformer, models
import torch

from .adawhite import EmbeddingPostProcessing

DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


@dataclass
class ModelConfig:
    """Параметры инициализации базового энкодера, адаптеров и пулинга."""

    mode: Literal["full", "peft_encoder", "peft_mlm", "multi_adapter"] = "full"
    base_model_name: str = ""
    checkpoint_path: Path | str = ""
    tokenizer_path: str | None = None
    artifacts_dir: Path | None = None
    max_length: int = 8192
    dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"
    attention: str = "flash_attention_2"
    pooling: Literal["mean_fp32", "cls_fp32"] = "mean_fp32"
    task_type_lookup: dict[str, str] = field(default_factory=dict)
    adapters: list[str] | None = None


class FP32Pooling(models.Pooling):
    """Token pooling с накоплением в FP32 для защиты от ошибок округления BF16 на длинном контексте."""

    def __init__(self, word_embedding_dimension: int, mode: str = "mean_fp32"):
        super().__init__(
            word_embedding_dimension=word_embedding_dimension,
            pooling_mode_mean_tokens=(mode == "mean_fp32"),
            pooling_mode_cls_token=(mode == "cls_fp32"),
            pooling_mode_max_tokens=False,
            pooling_mode_mean_sqrt_len_tokens=False,
        )
        self.fp32_mode = mode

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        token_emb = features["token_embeddings"].float()
        if self.fp32_mode == "cls_fp32":
            features["sentence_embedding"] = token_emb[:, 0]
        else:
            mask = features["attention_mask"].unsqueeze(-1).float()
            features["sentence_embedding"] = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return features


def _canonical_lora_key(key: str) -> str:
    return re.sub(r"\.(lora_[AB])\.[^.]+\.(weight|bias)$", r".\1.\2", key)


def _extract_suffix(key: str) -> str:
    key = _canonical_lora_key(key)
    if "layers." in key:
        return key[key.index("layers."):]
    for prefix in ("base_model.model.model.", "base_model.model.", "model."):
        if key.startswith(prefix):
            key = key[len(prefix):]
    return key


def _read_adapter_weights(ckpt_path: Path) -> dict[str, torch.Tensor]:
    sf_path = ckpt_path / "adapter_model.safetensors"
    bin_path = ckpt_path / "adapter_model.bin"
    if sf_path.exists():
        return load_safetensors(str(sf_path), device="cpu")
    if bin_path.exists():
        return torch.load(str(bin_path), map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"Не найден adapter_model.safetensors/.bin в {ckpt_path}")


def load_and_merge_peft_safely(
    encoder: torch.nn.Module,
    ckpt_path: Path,
    logger: Callable[[str], None] = print,
) -> torch.nn.Module:
    ckpt_path = Path(ckpt_path)
    raw_sd = _read_adapter_weights(ckpt_path)
    peft_model = get_peft_model(encoder, LoraConfig.from_pretrained(str(ckpt_path)))

    expected_by_suffix = {
        _extract_suffix(k): _canonical_lora_key(k)
        for k in peft_model.state_dict().keys()
        if "lora_" in k
    }
    remapped_sd = {
        expected_by_suffix[_extract_suffix(k)]: tensor
        for k, tensor in raw_sd.items()
        if _extract_suffix(k) in expected_by_suffix
    }
    ignored_count = len(raw_sd) - len(remapped_sd)
    logger(f"PEFT load | matched={len(remapped_sd)}/{len(expected_by_suffix)} | ignored_non_encoder={ignored_count}")
    assert len(remapped_sd) == len(expected_by_suffix), (
        f"Не все ключи LoRA сопоставлены: {len(remapped_sd)} vs {len(expected_by_suffix)}"
    )

    w_before = encoder.layers[0].attn.Wqkv.weight.detach().float().clone()
    set_peft_model_state_dict(peft_model, remapped_sd, adapter_name="default")
    merged_encoder = peft_model.merge_and_unload()
    delta_norm = (merged_encoder.layers[0].attn.Wqkv.weight.detach().float() - w_before).norm().item()
    logger(f"PEFT merge | layer0.Wqkv weight delta L2={delta_norm:.6f}")
    assert delta_norm > 1e-6, "Веса энкодера не изменились после merge_and_unload!"

    del peft_model, raw_sd, remapped_sd, w_before
    return merged_encoder


class MultiAdapterSentenceTransformer(SentenceTransformer):
    """SentenceTransformer с пятью специализированными LoRA-адаптерами поверх DAPT-бэкбона."""

    ADAPTER_NAMES = ["lora_retrieval", "lora_pair", "lora_sts", "lora_classification", "lora_clustering"]
    ADAPTER_DEFAULT_TASK = {
        "lora_retrieval": "Retrieval",
        "lora_pair": "PairClassification",
        "lora_sts": "STS",
        "lora_classification": "Classification",
        "lora_clustering": "Clustering",
    }

    TASK_ROUTING = {
        "Retrieval":                 ("lora_retrieval",      "query: ", "passage: "),
        "Reranking":                 ("lora_retrieval",      "query: ", "passage: "),
        "Summarization":             ("lora_retrieval",      "query: ", "passage: "),
        "PairClassification":        ("lora_pair",           "",        ""),
        "STS":                       ("lora_sts",            "",        ""),
        "SemanticTextualSimilarity": ("lora_sts",            "",        ""),
        "Clustering":                ("lora_clustering",     "",        ""),
        "Classification":            ("lora_classification", "",        ""),
    }

    def __init__(
        self,
        modules: list[torch.nn.Module],
        artifacts_dir: Path,
        task_type_lookup: dict[str, str] | None = None,
        adapter_names: list[str] | None = None,
        device: str = "cuda",
        logger: Callable[[str], None] = print,
    ):
        super().__init__(modules=modules, device=device)
        self.artifacts_dir = Path(artifacts_dir)
        self.task_type_lookup = dict(task_type_lookup or {})
        self.adapter_names = list(adapter_names or self.ADAPTER_NAMES)
        unknown = [a for a in self.adapter_names if a not in self.ADAPTER_NAMES]
        if unknown:
            raise ValueError(f"Неизвестные адаптеры: {unknown}. Доступны: {self.ADAPTER_NAMES}")

        default_task = self.ADAPTER_DEFAULT_TASK[self.adapter_names[0]]
        self.current_task_type = default_task
        self.current_task_name: str | None = None
        self.active_adapter: str | None = None
        self._logger = logger

        self._load_all_adapters()
        self.set_task_context(task_type=default_task)

    def _load_all_adapters(self) -> None:
        adapters_root = self.artifacts_dir / "adapters"
        first_name = self.adapter_names[0]
        peft_model = get_peft_model(
            self[0].auto_model,
            LoraConfig.from_pretrained(str(adapters_root / first_name)),
            adapter_name=first_name,
        )
        for ad_name in self.adapter_names[1:]:
            peft_model.add_adapter(ad_name, LoraConfig.from_pretrained(str(adapters_root / ad_name)))

        peft_sd = peft_model.state_dict()
        for ad_name in self.adapter_names:
            raw_sd = _read_adapter_weights(adapters_root / ad_name)
            expected_by_suffix = {
                _extract_suffix(k): k
                for k in peft_sd.keys()
                if "lora_" in k and f".{ad_name}." in k
            }
            remapped_sd = {
                expected_by_suffix[_extract_suffix(k)]: tensor
                for k, tensor in raw_sd.items()
                if _extract_suffix(k) in expected_by_suffix
            }
            assert len(remapped_sd) == len(expected_by_suffix), (
                f"[{ad_name}] Сопоставлено {len(remapped_sd)}/{len(expected_by_suffix)} ключей!"
            )
            peft_model.load_state_dict(remapped_sd, strict=False)
            self._logger(f"loaded adapter={ad_name} | tensors={len(remapped_sd)}")

        peft_model.eval()
        self[0].auto_model = peft_model

    def _activate_adapter(self, adapter_name: str) -> None:
        if adapter_name not in self.adapter_names:
            raise ValueError(
                f"Задача требует адаптер '{adapter_name}', но загружены только {self.adapter_names}."
            )
        if self.active_adapter != adapter_name:
            self[0].auto_model.set_adapter(adapter_name)
            self.active_adapter = adapter_name
        self._sync_postprocessing_profile(adapter_name)

    def _resolve_route(self, task_type: str | None = None, task_name: str | None = None):
        resolved_type = (
            task_type
            or (self.task_type_lookup.get(task_name) if task_name else None)
            or self.current_task_type
            or "Retrieval"
        )
        if resolved_type in self.TASK_ROUTING:
            return self.TASK_ROUTING[resolved_type]
        for key, route in self.TASK_ROUTING.items():
            if key.lower() in resolved_type.lower():
                return route
        return self.TASK_ROUTING["Retrieval"]

    def encode(
        self,
        sentences,
        batch_size: int = 32,
        show_progress_bar: bool | None = None,
        output_value: str = "sentence_embedding",
        convert_to_numpy: bool = True,
        convert_to_tensor: bool = False,
        device: str | None = None,
        normalize_embeddings: bool = True,
        **kwargs,
    ):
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

    def encode_queries(self, queries: list[str], batch_size: int = 32, **kwargs):
        kwargs["is_query"] = True
        return self.encode(queries, batch_size=batch_size, **kwargs)

    def encode_corpus(self, corpus: list[dict | str], batch_size: int = 32, **kwargs):
        texts = [
            (doc.get("title", "") + " " + doc.get("text", "")).strip() if isinstance(doc, dict) else str(doc)
            for doc in corpus
        ]
        kwargs["is_query"] = False
        return self.encode(texts, batch_size=batch_size, **kwargs)

    def _sync_postprocessing_profile(self, adapter_name: str) -> None:
        if len(self) > 2 and isinstance(self[2], EmbeddingPostProcessing):
            cur = self[2].active_profile
            if not (isinstance(cur, str) and cur.startswith(f"{adapter_name}__")):
                self[2].set_profile(adapter_name)

    def set_task_context(self, task_type: str | None = None, task_name: str | None = None) -> None:
        if task_name is not None:
            self.current_task_name = task_name
            if task_type is None and task_name in self.task_type_lookup:
                task_type = self.task_type_lookup[task_name]
        if task_type is not None:
            self.current_task_type = task_type

        adapter_name, _, _ = self._resolve_route(self.current_task_type)
        if self.active_adapter != adapter_name:
            self[0].auto_model.set_adapter(adapter_name)
            self.active_adapter = adapter_name
        self._sync_postprocessing_profile(adapter_name)

    def _prepare_inputs(self, sentences, task_type=None, task_name=None, prompt_name=None, is_query=None):
        adapter_name, q_prefix, d_prefix = self._resolve_route(task_type=task_type, task_name=task_name)
        if self.active_adapter != adapter_name:
            self[0].auto_model.set_adapter(adapter_name)
            self.active_adapter = adapter_name
        self._sync_postprocessing_profile(adapter_name)

        prefix = (
            q_prefix
            if (is_query is True or (prompt_name is not None and "query" in str(prompt_name).lower()))
            else d_prefix
        )
        if not prefix:
            return sentences
        return prefix + sentences if isinstance(sentences, str) else [prefix + s for s in sentences]


def build_model(cfg: ModelConfig, logger: Callable[[str], None] = print) -> SentenceTransformer:
    """Собирает SentenceTransformer с FP32Pooling и профилированным слоем EmbeddingPostProcessing."""
    model_args = {
        "torch_dtype": DTYPE_MAP[cfg.dtype],
        "attn_implementation": cfg.attention,
    }
    tok_args = {"pretrained_model_name_or_path": cfg.tokenizer_path} if cfg.tokenizer_path else None

    if cfg.mode == "multi_adapter":
        artifacts_dir = Path(cfg.artifacts_dir or cfg.checkpoint_path)
        adapter_names = list(cfg.adapters or MultiAdapterSentenceTransformer.ADAPTER_NAMES)
        transformer = models.Transformer(
            str(cfg.base_model_name),
            max_seq_length=cfg.max_length,
            model_args=model_args,
            tokenizer_name_or_path=cfg.tokenizer_path,
        )
        hidden_size = transformer.auto_model.config.hidden_size
        pooling = FP32Pooling(word_embedding_dimension=hidden_size, mode=cfg.pooling)
        profiles = list(dict.fromkeys(["default", *adapter_names]))
        postproc = EmbeddingPostProcessing(
            embedding_dim=hidden_size,
            center=False,
            whiten=False,
            profiles=profiles,
        )
        st_model = MultiAdapterSentenceTransformer(
            modules=[transformer, pooling, postproc],
            artifacts_dir=artifacts_dir,
            task_type_lookup=cfg.task_type_lookup,
            adapter_names=adapter_names,
            device="cuda",
            logger=logger,
        )

    elif cfg.mode == "full":
        transformer = models.Transformer(
            str(cfg.checkpoint_path),
            max_seq_length=cfg.max_length,
            model_args=model_args,
            tokenizer_name_or_path=cfg.tokenizer_path,
        )
        hidden_size = transformer.auto_model.config.hidden_size
        pooling = FP32Pooling(word_embedding_dimension=hidden_size, mode=cfg.pooling)
        postproc = EmbeddingPostProcessing(embedding_dim=hidden_size, center=False, whiten=False)
        st_model = SentenceTransformer(modules=[transformer, pooling, postproc], device="cuda")

    elif cfg.mode in ("peft_encoder", "peft_mlm"):
        transformer = models.Transformer(
            str(cfg.base_model_name),
            max_seq_length=cfg.max_length,
            model_args=model_args,
            tokenizer_name_or_path=cfg.tokenizer_path,
        )
        transformer.auto_model = load_and_merge_peft_safely(
            transformer.auto_model,
            Path(cfg.checkpoint_path),
            logger=logger,
        )
        transformer.auto_model.eval()

        hidden_size = transformer.auto_model.config.hidden_size
        pooling = FP32Pooling(word_embedding_dimension=hidden_size, mode=cfg.pooling)
        postproc = EmbeddingPostProcessing(embedding_dim=hidden_size, center=False, whiten=False)
        st_model = SentenceTransformer(modules=[transformer, pooling, postproc], device="cuda")

    else:
        raise ValueError(f"Unsupported ModelConfig.mode: {cfg.mode!r}")

    st_model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    return st_model
