"""Experiment configuration and project paths.

The values below mirror the original FinTAGCL experiment. They are centralized
here so preprocessing and training modules do not silently drift apart.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    """Paths and shared hyperparameters for the five-adapter experiment."""

    project_root: Path
    train_path: Path
    valid_path: Path
    base_model: str = "answerdotai/ModernBERT-base"
    dapt_adapter: Path | None = None
    teacher_model_name: str = "infgrad/Jasper-Token-Compression-600M"

    seed: int = 42
    sample_fraction: float = 0.50
    valid_sample_fraction: float = 0.025
    train_max_length: int = 8192
    sent_max_length: int = 128
    embed_batch_size: int = 32
    eval_encode_batch_size: int = 16

    knn_top_k: int = 100
    mask_top_neighbors: int = 5
    same_event_hours: int = 48
    hard_neg_min_days: int = 90
    hard_neg_max_days: int = 180
    hard_neg_min_rank: int = 20
    hnsw_m: int = 32
    ef_construction: int = 200
    ef_search: int = 128
    ann_batch_size: int = 4096

    fintagcl_alpha: float = 0.30
    fintagcl_beta: float = 0.20
    fintagcl_gamma: float = 0.50
    fintagcl_rank_tau: float = 10.0
    fintagcl_positive_top_m: int = 5
    fintagcl_positive_min_weight: float = 0.55
    max_graph_pairs: int = 600_000
    max_sent_pairs: int = 800_000
    max_sents_per_doc: int = 5

    retrieval_title_max_length: int = 128
    cls_sents_per_cluster: int = 6
    cls_num_pseudo_clusters: int = 1000
    cls_remove_top_pcs: int = 4
    cls_keep_mid_pcs: int = 48

    clust_clusters_per_batch: int = 12
    clust_docs_per_cluster: int = 4
    clust_pos_aware_perc: float = 0.95
    clust_hard_neighbor_pool: int = 15
    clust_graph_var_name: str | None = None
    clust_eval_max_docs: int = 2048

    title_col: str = "title"
    text_col: str = "text"
    datetime_col: str = "datetime"
    device: str = "cuda"
    lora_target_modules: str = "all-linear"
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    eval_every_steps: int = 500
    eval_cosent_pairs: int = 512

    @classmethod
    def from_root(cls, project_root: Path) -> "ProjectConfig":
        root = Path(project_root).resolve()
        return cls(
            project_root=root,
            train_path=root / "data" / "train.parquet",
            valid_path=root / "data" / "valid.parquet",
            dapt_adapter=root / "models" / "modernbert-financial-dapt" / "adapter",
        )

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def adapters_dir(self) -> Path:
        return self.artifacts_dir / "adapters"

    @property
    def checkpoints_dir(self) -> Path:
        return self.artifacts_dir / "checkpoints"

    @property
    def cache_dir(self) -> Path:
        return self.artifacts_dir / "cache" / "fin-tagcl"

    @property
    def corpus_cache_dir(self) -> Path:
        return self.cache_dir / "corpus"

    @property
    def model_cache_dir(self) -> Path:
        return self.cache_dir / "models"

    @property
    def embedding_cache_dir(self) -> Path:
        return self.cache_dir / "embeddings"

    @property
    def graph_cache_dir(self) -> Path:
        return self.cache_dir / "common_graph"

    @property
    def teacher_cache_dir(self) -> Path:
        return self.cache_dir / "teacher_embeddings"

    @property
    def training_data_cache_dir(self) -> Path:
        return self.cache_dir / "training_data"

    @property
    def sts_positive_cache_dir(self) -> Path:
        return self.training_data_cache_dir / "sts_positive_pairs"

    @property
    def merged_dapt_dir(self) -> Path:
        return self.model_cache_dir / "merged_dapt_base"

    def prepare_directories(self) -> None:
        """Create artifact/cache directories; does not install or modify packages."""
        for path in (
            self.adapters_dir,
            self.checkpoints_dir,
            self.corpus_cache_dir,
            self.model_cache_dir,
            self.embedding_cache_dir,
            self.graph_cache_dir,
            self.teacher_cache_dir,
            self.training_data_cache_dir,
            self.sts_positive_cache_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def validate_inputs(self, torch_module=None) -> None:
        """Fail early when required source data, weights, or CUDA are unavailable."""
        missing = [p for p in (self.train_path, self.valid_path) if not p.is_file()]
        if self.dapt_adapter is None or not (self.dapt_adapter / "adapter_config.json").is_file():
            missing.append(self.dapt_adapter or self.project_root / "models/modernbert-financial-dapt/adapter")
        if self.dapt_adapter is not None:
            weights = [self.dapt_adapter / name for name in ("adapter_model.safetensors", "adapter_model.bin")]
            if not any(p.is_file() for p in weights):
                missing.extend(weights)
        if missing:
            paths = "\n".join(f"  - {p}" for p in missing)
            raise FileNotFoundError(f"Required FinTAGCL inputs are missing:\n{paths}")
        if torch_module is not None and not torch_module.cuda.is_available():
            raise RuntimeError("CUDA is required by this training pipeline.")
        if not 0 < self.sample_fraction <= 1 or not 0 < self.valid_sample_fraction <= 1:
            raise ValueError("Training and validation sample fractions must be in (0, 1].")

    def legacy_namespace(self, torch_module) -> dict:
        """Expose the established variable names expected by the source algorithms."""
        return {
            "TRAIN_PATH": self.train_path,
            "VALID_PATH": self.valid_path,
            "BASE_MODEL": self.base_model,
            "DAPT_ADAPTER": self.dapt_adapter,
            "TEACHER_MODEL_NAME": self.teacher_model_name,
            "TITLE_COL": self.title_col,
            "TEXT_COL": self.text_col,
            "DATETIME_COL": self.datetime_col,
            "SEED": self.seed,
            "SAMPLE_FRACTION": self.sample_fraction,
            "VALID_SAMPLE_FRACTION": self.valid_sample_fraction,
            "DEVICE": self.device,
            "MODEL_DTYPE": torch_module.bfloat16,
            "TRAIN_MAX_LENGTH": self.train_max_length,
            "SENT_MAX_LENGTH": self.sent_max_length,
            "EMBED_BATCH_SIZE": self.embed_batch_size,
            "EVAL_ENCODE_BATCH_SIZE": self.eval_encode_batch_size,
            "KNN_TOP_K": self.knn_top_k,
            "MASK_TOP_NEIGHBORS": self.mask_top_neighbors,
            "SAME_EVENT_HOURS": self.same_event_hours,
            "HARD_NEG_MIN_DAYS": self.hard_neg_min_days,
            "HARD_NEG_MAX_DAYS": self.hard_neg_max_days,
            "HARD_NEG_MIN_RANK": self.hard_neg_min_rank,
            "HNSW_M": self.hnsw_m,
            "EF_CONSTRUCTION": self.ef_construction,
            "EF_SEARCH": self.ef_search,
            "ANN_BATCH_SIZE": self.ann_batch_size,
            "FINTAGCL_ALPHA": self.fintagcl_alpha,
            "FINTAGCL_BETA": self.fintagcl_beta,
            "FINTAGCL_GAMMA": self.fintagcl_gamma,
            "FINTAGCL_RANK_TAU": self.fintagcl_rank_tau,
            "FINTAGCL_POSITIVE_TOP_M": self.fintagcl_positive_top_m,
            "FINTAGCL_POSITIVE_MIN_WEIGHT": self.fintagcl_positive_min_weight,
            "MAX_GRAPH_PAIRS": self.max_graph_pairs,
            "MAX_SENT_PAIRS": self.max_sent_pairs,
            "MAX_SENTS_PER_DOC": self.max_sents_per_doc,
            "RETRIEVAL_TITLE_MAX_LENGTH": self.retrieval_title_max_length,
            "RETRIEVAL_PREFIXES": {"query": "query: ", "passage": "passage: "},
            "CLS_SENTS_PER_CLUSTER": self.cls_sents_per_cluster,
            "CLS_NUM_PSEUDO_CLUSTERS": self.cls_num_pseudo_clusters,
            "CLS_REMOVE_TOP_PCS": self.cls_remove_top_pcs,
            "CLS_KEEP_MID_PCS": self.cls_keep_mid_pcs,
            "CLUST_CLUSTERS_PER_BATCH": self.clust_clusters_per_batch,
            "CLUST_DOCS_PER_CLUSTER": self.clust_docs_per_cluster,
            "CLUST_POS_AWARE_PERC": self.clust_pos_aware_perc,
            "CLUST_HARD_NEIGHBOR_POOL": self.clust_hard_neighbor_pool,
            "CLUST_GRAPH_VAR_NAME": self.clust_graph_var_name,
            "CLUST_EVAL_MAX_DOCS": self.clust_eval_max_docs,
            "ARTIFACTS_DIR": self.artifacts_dir,
            "ADAPTERS_DIR": self.adapters_dir,
            "CHECKPOINTS_DIR": self.checkpoints_dir,
            "CACHE_DIR": self.cache_dir,
            "CORPUS_CACHE_DIR": self.corpus_cache_dir,
            "MODEL_CACHE_DIR": self.model_cache_dir,
            "EMBEDDING_CACHE_DIR": self.embedding_cache_dir,
            "GRAPH_CACHE_DIR": self.graph_cache_dir,
            "TEACHER_CACHE_DIR": self.teacher_cache_dir,
            "TRAINING_DATA_CACHE_DIR": self.training_data_cache_dir,
            "STS_POSITIVE_CACHE_DIR": self.sts_positive_cache_dir,
            "MERGED_DAPT_DIR": self.merged_dapt_dir,
        }
