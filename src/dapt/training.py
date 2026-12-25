"""LoRA model construction, Trainer configuration, and experiment export."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint


def build_lora_model(
    model,
    rank: int,
    alpha: int,
    dropout: float,
    target_modules: list[str],
):
    """Attach LoRA adapters after validating that every target exists."""
    linear_names = [
        name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)
    ]
    for target in target_modules:
        matches = [name for name in linear_names if name.endswith(target)]
        if not matches:
            raise ValueError(f"No torch.nn.Linear modules match LoRA target '{target}'.")
        print(f"LoRA target {target}: {len(matches)} modules")

    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
        task_type=None,
        inference_mode=False,
        use_rslora=False,
    )
    model = get_peft_model(model, config)
    model.config.use_cache = False
    model.print_trainable_parameters()
    return model


def build_training_arguments(
    output_dir: str | Path,
    train_size: int,
    epochs: float,
    batch_size: int,
    gradient_accumulation_steps: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
    scheduler: str,
    eval_steps_cap: int,
    save_total_limit: int,
    seed: int,
    use_bf16: bool,
):
    """Build version-compatible Hugging Face TrainingArguments."""
    updates_per_epoch = max(
        1, (train_size + batch_size * gradient_accumulation_steps - 1)
        // (batch_size * gradient_accumulation_steps)
    )
    total_steps = max(1, int(updates_per_epoch * epochs + 0.999999))
    warmup_steps = int(total_steps * warmup_ratio)
    eval_steps = max(1, min(eval_steps_cap, updates_per_epoch // 5 or 1))
    logging_steps = max(1, min(20, eval_steps // 5 or 1))

    kwargs = dict(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        lr_scheduler_type=scheduler,
        optim="adamw_torch",
        max_grad_norm=1.0,
        logging_strategy="steps",
        logging_steps=logging_steps,
        logging_first_step=True,
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=save_total_limit,
        load_best_model_at_end=True,
        label_names=["labels"],
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        eval_accumulation_steps=1,
        fp16=not use_bf16,
        bf16=use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        report_to="none",
        seed=seed,
        data_seed=seed,
    )
    strategy_arg = (
        "eval_strategy"
        if "eval_strategy" in inspect.signature(TrainingArguments).parameters
        else "evaluation_strategy"
    )
    kwargs[strategy_arg] = "steps"
    print(
        f"Optimizer steps: {total_steps:,} | warmup: {warmup_steps:,} | "
        f"eval/save interval: {eval_steps:,} | effective batch: "
        f"{batch_size * gradient_accumulation_steps}"
    )
    return TrainingArguments(**kwargs)


def find_latest_checkpoint(output_dir: str | Path) -> str | None:
    """Return the newest Trainer checkpoint in this experiment's output directory."""
    checkpoint = get_last_checkpoint(str(output_dir))
    if checkpoint:
        print(f"Resuming from checkpoint: {checkpoint}")
    else:
        print("No checkpoint found; starting a new run.")
    return checkpoint


def train_and_export(
    model,
    tokenizer,
    training_args,
    train_dataset,
    eval_dataset,
    data_collator,
    output_dir: str | Path,
    resume_from_checkpoint: str | None = None,
):
    """Run Trainer, evaluate the selected checkpoint, and export adapter artifacts."""
    output_dir = Path(output_dir)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    final_metrics = trainer.evaluate(eval_dataset=eval_dataset, metric_key_prefix="final")
    trainer.save_model(str(output_dir / "adapter"))
    tokenizer.save_pretrained(str(output_dir / "adapter"))
    trainer.save_state()

    metadata = {
        "train_metrics": train_result.metrics,
        "final_metrics": final_metrics,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "global_step": trainer.state.global_step,
    }
    (output_dir / "run_metrics.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    print(f"Adapter and tokenizer saved to: {output_dir / 'adapter'}")
    print(f"Metrics saved to: {output_dir / 'run_metrics.json'}")
    return trainer, metadata
