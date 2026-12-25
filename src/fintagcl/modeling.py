"""Shared ModernBERT encoder, FP32 mean pooling, LoRA construction, evaluation, and adapter export utilities.

The module imports its Python dependencies explicitly. Shared experiment state
(configuration values and artifacts produced by earlier stages) is supplied by
``fintagcl.runtime.run_stage``. Importing this module performs no computation.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from scipy.stats import pearsonr, spearmanr
from transformers import AutoModelForMaskedLM

from .runtime import free_gpu_pools, get_encoder, log_train

_FINTAGCL_IMPORT_NAMES = ("shutil", "Path", "np", "torch", "F", "LoraConfig", "TaskType", "get_peft_model", "pearsonr", "spearmanr", "AutoModelForMaskedLM", "free_gpu_pools", "get_encoder", "log_train")


def prepare_stage() -> None:
    global cosent_ranking_loss_from_scores, create_lora_model, encode_texts, encode_texts_batched, evaluate_similarity_pool, export_best_adapter, write_adapter_readme
    def encode_texts(model, texts: list[str], max_length: int) -> torch.Tensor:
        if not texts:
            raise ValueError("encode_texts received an empty text batch.")
        batch = tokenizer(
            texts, padding=True, truncation=True,
            max_length=max_length, return_tensors="pt",
        )
        batch = {key: value.to(DEVICE) for key, value in batch.items()}
        hidden = get_encoder(model)(**batch, return_dict=True).last_hidden_state.float()
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return F.normalize(pooled, p=2, dim=1)


    @torch.inference_mode()
    def encode_texts_batched(
        model,
        texts: list[str],
        max_length: int,
        batch_size: int = EVAL_ENCODE_BATCH_SIZE,
    ) -> torch.Tensor:
        chunks = [
            encode_texts(model, texts[start:start + batch_size], max_length).cpu()
            for start in range(0, len(texts), batch_size)
        ]
        if not chunks:
            raise ValueError("encode_texts_batched received no texts.")
        return torch.cat(chunks, dim=0).to(DEVICE)


    def create_lora_model(rank: int, alpha: int, dropout: float):
        """Create a fresh adapter over the same frozen/merged DAPT initialization."""
        free_gpu_pools()
        base = AutoModelForMaskedLM.from_pretrained(
            MERGED_DAPT_DIR,
            dtype=MODEL_DTYPE,
            attn_implementation="flash_attention_2",
            use_kernels=False,
        ).to(DEVICE)
        lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=LORA_TARGET_MODULES,
            bias="none",
        )
        model = get_peft_model(base, lora_config)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        return model


    def cosent_ranking_loss_from_scores(
        student_scores: torch.Tensor,
        teacher_scores: torch.Tensor,
        scale: float,
        min_gap: float,
    ) -> torch.Tensor:
        teacher_scores = teacher_scores.to(student_scores.device, dtype=torch.float32)
        teacher_diff = teacher_scores[:, None] - teacher_scores[None, :]
        student_violation = student_scores[None, :] - student_scores[:, None]
        ordered = teacher_diff > min_gap
        if not torch.any(ordered):
            return student_scores.sum() * 0.0
        terms = scale * student_violation[ordered]
        return torch.logsumexp(torch.cat([terms.new_zeros(1), terms]), dim=0)


    @torch.inference_mode()
    def evaluate_similarity_pool(
        model,
        pair_pool: dict,
        text_function,
        max_length: int,
        n_pairs: int,
        rng_eval: np.random.Generator,
    ) -> tuple[float, float, float]:
        n_take = min(n_pairs, len(pair_pool["pairs"]))
        if n_take < 2:
            raise RuntimeError("Similarity evaluation pool contains fewer than two pairs.")
        pair_indices = rng_eval.choice(len(pair_pool["pairs"]), size=n_take, replace=False)
        pairs = pair_pool["pairs"][pair_indices]
        target_scores = np.asarray(pair_pool["scores"][pair_indices], dtype=np.float32)

        unique_ids = np.unique(pairs.reshape(-1))
        student_embeddings = encode_texts_batched(
            model, text_function(unique_ids), max_length,
            batch_size=EVAL_ENCODE_BATCH_SIZE * 2,
        ).cpu().numpy()
        row_map = {int(item_id): row for row, item_id in enumerate(unique_ids)}
        left = np.asarray([row_map[int(value)] for value in pairs[:, 0]], dtype=np.int64)
        right = np.asarray([row_map[int(value)] for value in pairs[:, 1]], dtype=np.int64)
        student_scores = np.sum(student_embeddings[left] * student_embeddings[right], axis=1)

        if np.std(student_scores) <= 0 or np.std(target_scores) <= 0:
            return float("nan"), float("nan"), float(np.mean(student_scores))
        spearman = float(spearmanr(target_scores, student_scores).statistic)
        pearson = float(pearsonr(target_scores, student_scores).statistic)
        return spearman, pearson, float(np.mean(student_scores))


    def write_adapter_readme(
        adapter_name: str,
        output_dir: Path,
        objective: str,
        best_score: float,
        checkpoint_dir: Path,
    ):
        output_dir.mkdir(parents=True, exist_ok=True)
        readme = f"""# {adapter_name}

    - Base model: `{BASE_MODEL}` with the DAPT adapter merged into the backbone.
    - Objective: {objective}
    - Best validation score: {best_score:.6f}
    - Source checkpoint: `{checkpoint_dir.as_posix()}`

    This adapter is loaded on top of the merged DAPT backbone stored under
    `artifacts/cache/fin-tagcl/models/merged_dapt_base`.
    """
        (output_dir / "README.md").write_text(readme, encoding="utf-8")


    def export_best_adapter(
        adapter_name: str,
        checkpoint_dir: Path,
        adapter_dir: Path,
        objective: str,
        best_score: float,
    ):
        """Export the selected raw PEFT checkpoint without modifying its weights."""
        adapter_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_files = (
            "adapter_config.json",
            "adapter_model.safetensors",
            "adapter_model.bin",
        )
        copied_files = []
        for filename in checkpoint_files:
            source = checkpoint_dir / filename
            if source.exists():
                shutil.copy2(source, adapter_dir / filename)
                copied_files.append(filename)

        if "adapter_config.json" not in copied_files:
            raise FileNotFoundError(f"Missing adapter_config.json in {checkpoint_dir}")
        if not any(name in copied_files for name in ("adapter_model.safetensors", "adapter_model.bin")):
            raise FileNotFoundError(f"Missing adapter weights in {checkpoint_dir}")

        write_adapter_readme(
            adapter_name,
            adapter_dir,
            objective,
            best_score,
            checkpoint_dir,
        )
        (checkpoint_dir / "README.md").write_text(
            f"# {adapter_name} checkpoint\\n\\n"
            f"Best raw validation score: `{best_score:.6f}`\\n",
            encoding="utf-8",
        )
        log_train(adapter_name, f"exported best raw checkpoint | score={best_score:.6f}")

    log_train("shared", "model utilities ready")

_FINTAGCL_DEFINED_NAMES = ['cosent_ranking_loss_from_scores', 'create_lora_model', 'encode_texts', 'encode_texts_batched', 'evaluate_similarity_pool', 'export_best_adapter', 'write_adapter_readme']
