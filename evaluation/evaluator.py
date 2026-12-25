from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Callable
import warnings

import datasets
from sentence_transformers import SentenceTransformer
import torch

from .adawhite import AdaWhiteConfig, calibrate_for_task

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

TASK_PRESETS: dict[str, list[str]] = {
    "all": ["Clustering", "Retrieval", "PairClassification", "Reranking", "STS", "Summarization", "Classification"],
    "wo_clust": ["Retrieval", "PairClassification", "Reranking", "STS", "Summarization", "Classification"],
    "retrieval": ["Retrieval", "Reranking"],
    "rerank": ["Reranking"],
    "sts": ["STS"],
    "sum": ["Summarization"],
    "cls": ["Classification"],
    "pair": ["PairClassification"],
    "clust": ["Clustering"],
    "easy": ["STS", "PairClassification", "Classification"],
}


@dataclass
class EvalConfig:
    """Конфигурация запуска бенчмарка FinMTEB."""

    finmteb_root: Path
    output_dir: Path
    run_label: str = "dapt"
    languages: list[str] = field(default_factory=lambda: ["eng"])
    task_preset: str = "all"
    batch_size: int = 16
    overwrite_results: bool = False
    show_progress: bool = True


def init_finmteb_environment(finmteb_root: Path):
    """Добавляет FinMTEB в sys.path и применяет патч multi-config кэша HuggingFace datasets."""
    finmteb_root = Path(finmteb_root).resolve()
    assert (finmteb_root / "finance_mteb").exists(), f"FinMTEB не найден: {finmteb_root}"

    if str(finmteb_root) not in sys.path:
        sys.path.insert(0, str(finmteb_root))

    if not getattr(datasets.load_dataset, "_is_finmteb_patched", False):
        original_load_dataset = datasets.load_dataset

        def patched_load_dataset(path, name=None, *args, **kwargs):
            try:
                return original_load_dataset(path, name=name, *args, **kwargs)
            except ValueError as error:
                message = str(error)
                if name is None and not args and "configurations in the cache" in message and "default" in message:
                    return original_load_dataset(path, name="default", *args, **kwargs)
                raise

        patched_load_dataset._is_finmteb_patched = True
        datasets.load_dataset = patched_load_dataset
        datasets.load.load_dataset = patched_load_dataset

    import finance_mteb
    import finance_mteb.abstasks.AbsTaskRetrieval as _retrieval_task
    from finance_mteb import MTEB

    _retrieval_task.load_dataset = datasets.load_dataset
    return finance_mteb, MTEB


def get_finmteb_tasks(eval_cfg: EvalConfig) -> tuple[list, dict[str, str]]:
    """Возвращает список объектов задач FinMTEB и словарь {task_name: task_type}."""
    finance_mteb, _ = init_finmteb_environment(eval_cfg.finmteb_root)
    task_types = TASK_PRESETS[eval_cfg.task_preset]
    tasks = finance_mteb.get_tasks(task_types=task_types, languages=eval_cfg.languages)
    task_type_map = {
        task.metadata.name: str(getattr(task.metadata, "type", getattr(task, "task_type", "Unknown")))
        for task in tasks
    }
    return tasks, task_type_map


def run_evaluation(
    model: SentenceTransformer,
    eval_cfg: EvalConfig,
    aw_cfg: AdaWhiteConfig,
    logger: Callable[[str], None] = print,
) -> list[dict]:
    """Запускает полную валидацию модели на задачах FinMTEB с пошаговой калибровкой AdaWhite."""
    _, mteb_cls = init_finmteb_environment(eval_cfg.finmteb_root)
    tasks, task_type_map = get_finmteb_tasks(eval_cfg)

    output_dir = Path(eval_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger(f"tasks={len(tasks)} | types={dict(Counter(task_type_map.values()))} | languages={eval_cfg.languages}")
    logger(f"output={output_dir.resolve()}")

    run_log: list[dict] = []
    total_start = time.perf_counter()

    for index, task in enumerate(tasks, 1):
        task_name = task.metadata.name
        task_type = task_type_map.get(task_name, "Unknown")

        if hasattr(model, "set_task_context"):
            model.set_task_context(task_type=task_type, task_name=task_name)

        calibrate_for_task(
            st_model=model,
            task=task,
            task_type=task_type,
            batch_size=eval_cfg.batch_size,
            config=aw_cfg,
            logger=logger,
        )

        raw_adapter = getattr(model, "active_adapter", None)
        active_adapter = raw_adapter if isinstance(raw_adapter, str) and raw_adapter else eval_cfg.run_label
        logger(f"task={index}/{len(tasks)} | name={task_name} | type={task_type} | adapter={active_adapter}")
        task_start = time.perf_counter()

        try:
            mteb_cls(tasks=[task]).run(
                model,
                output_folder=str(output_dir),
                overwrite_results=eval_cfg.overwrite_results,
                encode_kwargs={
                    "batch_size": eval_cfg.batch_size,
                    "normalize_embeddings": True,
                    "show_progress_bar": eval_cfg.show_progress,
                },
                batch_size=eval_cfg.batch_size,
            )
            elapsed = round(time.perf_counter() - task_start, 2)
            run_log.append({
                "task": task_name,
                "type": task_type,
                "adapter": active_adapter,
                "status": "ok",
                "sec": elapsed,
            })
            logger(f"status=ok | task={task_name} | elapsed={elapsed:.2f}s")
        except Exception as error:
            elapsed = round(time.perf_counter() - task_start, 2)
            run_log.append({
                "task": task_name,
                "type": task_type,
                "adapter": active_adapter,
                "status": "error",
                "sec": elapsed,
                "error": repr(error),
            })
            logger(f"status=error | task={task_name} | elapsed={elapsed:.2f}s | error={error}")
            traceback.print_exc()
        finally:
            gc.collect()
            torch.cuda.empty_cache()
            (output_dir / "run_log.json").write_text(
                json.dumps(run_log, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )

    total_seconds = time.perf_counter() - total_start
    success_count = sum(row["status"] == "ok" for row in run_log)
    logger(f"finished | successful={success_count}/{len(tasks)} | elapsed_min={total_seconds / 60:.1f}")
    return run_log
