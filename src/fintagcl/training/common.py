"""Shared LoRA setup, optimizers, evaluation cadence, and training logger.

The module imports its Python dependencies explicitly. Shared experiment state
(configuration values and artifacts produced by earlier stages) is supplied by
``fintagcl.runtime.run_stage``. Importing this module performs no computation.
"""

from __future__ import annotations

import math
import shutil

from peft import LoraConfig, TaskType, get_peft_model
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import v_measure_score
from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

_FINTAGCL_IMPORT_NAMES = ("math", "shutil", "LoraConfig", "TaskType", "get_peft_model", "pearsonr", "spearmanr", "v_measure_score", "get_cosine_schedule_with_warmup", "get_linear_schedule_with_warmup")


def prepare_stage() -> None:
    global EVAL_COSENT_PAIRS, EVAL_EVERY_STEPS, GRAD_CLIP_NORM, LORA_TARGET_MODULES, WEIGHT_DECAY, log_train
    # Shared optimizer and training settings
    LORA_TARGET_MODULES = "all-linear"
    WEIGHT_DECAY = 0.01
    GRAD_CLIP_NORM = 1.0
    EVAL_EVERY_STEPS = 500
    EVAL_COSENT_PAIRS = 512


    def log_train(adapter_name: str, message: str):
        print(f"[TRAIN][{adapter_name}] {message}", flush=True)

_FINTAGCL_DEFINED_NAMES = ['EVAL_COSENT_PAIRS', 'EVAL_EVERY_STEPS', 'GRAD_CLIP_NORM', 'LORA_TARGET_MODULES', 'WEIGHT_DECAY', 'log_train']
