"""Runtime helpers for ordered notebook stages.

The original experiment deliberately shares large arrays and cached objects
between sequential stages. ``run_stage`` makes that dependency explicit by
binding the current notebook namespace into each isolated module before the
stage executes, then publishing the stage outputs back to the notebook.
"""
from __future__ import annotations

import gc
import importlib
import random
from types import ModuleType
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def free_gpu_pools() -> None:
    """Release Python and CUDA allocator caches between model phases."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_encoder(model):
    """Unwrap an MLM head and/or PEFT wrapper to return the base encoder."""
    module = model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model
    return module.base_model if hasattr(module, "base_model") else module


def log_data(message: str) -> None:
    print(f"[DATA] {message}", flush=True)


def log_train(adapter_name: str, message: str) -> None:
    print(f"[TRAIN][{adapter_name}] {message}", flush=True)


def _module_defined_names(module: ModuleType) -> set[str]:
    """Return names owned by the stage, including its explicit imports.

    Experiment state is injected from the notebook, but imported dependencies
    and symbols produced by the stage must never be overwritten by that state.
    """
    stage_names = set(getattr(module, "_FINTAGCL_DEFINED_NAMES", ()))
    imported_names = set(getattr(module, "_FINTAGCL_IMPORT_NAMES", ()))
    return stage_names | imported_names | {"prepare_stage"}


def bind_module_context(module: ModuleType, namespace: dict[str, Any]) -> None:
    """Inject notebook variables without overwriting names owned by the module."""
    protected = _module_defined_names(module)
    for name, value in namespace.items():
        if name.startswith("__") or name in protected or name.startswith("_FINTAGCL_"):
            continue
        module.__dict__[name] = value


def _publish_stage_outputs(module: ModuleType, namespace: dict[str, Any]) -> None:
    """Publish only declared stage outputs, never imports or incidental locals."""
    for name in getattr(module, "_FINTAGCL_DEFINED_NAMES", ()):
        if name in module.__dict__:
            namespace[name] = module.__dict__[name]


def _registered_modules(namespace: dict[str, Any]) -> list[ModuleType]:
    return namespace.setdefault("_FINTAGCL_STAGE_MODULES", [])


def run_stage(module_path: str, namespace: dict[str, Any]) -> ModuleType:
    """Execute one ordered preprocessing/training-setup stage.

    Each stage is imported without side effects, bound to the current notebook
    context, and then executed exactly once when this function is called.
    """
    module = importlib.import_module(module_path)
    registered = _registered_modules(namespace)
    for existing in registered:
        bind_module_context(existing, namespace)
    bind_module_context(module, namespace)
    module.prepare_stage()
    _publish_stage_outputs(module, namespace)
    if module not in registered:
        registered.append(module)
    print(f"[PIPELINE] completed: {module_path}", flush=True)
    return module


def run_training(
    module_path: str,
    function_name: str,
    namespace: dict[str, Any],
    *,
    support_modules: tuple[str, ...] = ("fintagcl.training.common", "fintagcl.modeling"),
):
    """Run a single adapter training loop with all shared contexts refreshed."""
    registered = _registered_modules(namespace)
    for existing in registered:
        bind_module_context(existing, namespace)
    for support_path in support_modules:
        support = importlib.import_module(support_path)
        bind_module_context(support, namespace)
        if support not in registered:
            registered.append(support)
    module = importlib.import_module(module_path)
    bind_module_context(module, namespace)
    function = getattr(module, function_name)
    result = function()
    _publish_stage_outputs(module, namespace)
    return result
