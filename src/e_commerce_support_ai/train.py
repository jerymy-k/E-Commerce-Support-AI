"""Supervised fine-tuning with LoRA or QLoRA, with early stopping on the validation loss.

Usage (from the project root):
    python -m e_commerce_support_ai.train --config configs/lora.yaml
    python -m e_commerce_support_ai.train --config configs/qlora.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import EarlyStoppingCallback, set_seed
from trl import SFTConfig, SFTTrainer

from .config import TrainConfig
from .data import prepare_sft_splits
from .modeling import build_peft_model, compute_dtype, count_parameters, load_tokenizer


def sft_args(cfg: TrainConfig) -> SFTConfig:
    dtype = compute_dtype()
    return SFTConfig(
        output_dir=str(cfg.output_dir / "checkpoints"),
        seed=cfg.seed,
        num_train_epochs=cfg.num_train_epochs,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        warmup_steps=cfg.warmup_ratio,  # a float in [0, 1) is a ratio of total steps
        lr_scheduler_type=cfg.lr_scheduler_type,
        weight_decay=cfg.weight_decay,
        optim=cfg.optim,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        max_length=cfg.max_length,
        completion_only_loss=True,  # loss on the assistant answer only
        # Evaluate and save once per epoch so early stopping can compare epochs.
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=cfg.logging_steps,
        logging_first_step=True,
        report_to="none",
    )


def train(cfg: TrainConfig) -> dict:
    """Train one run and save the best adapter plus a metrics.json summary."""
    set_seed(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(cfg.model_id)
    train_ds, eval_ds = prepare_sft_splits(cfg.train_samples, cfg.eval_samples, cfg.seed)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = build_peft_model(cfg)
    params = count_parameters(model)
    model_footprint_gb = model.get_memory_footprint() / 1024**3
    print(f"[{cfg.run_name}] trainable params: {params['trainable']:,} "
          f"({params['trainable_pct']:.2f}%) | model footprint: {model_footprint_gb:.2f} GB")

    trainer = SFTTrainer(
        model=model,
        args=sft_args(cfg),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        callbacks=[EarlyStoppingCallback(cfg.early_stopping_patience, cfg.early_stopping_threshold)],
    )

    start = time.perf_counter()
    result = trainer.train()
    train_seconds = time.perf_counter() - start

    # load_best_model_at_end=True: the model in memory is the best epoch.
    adapter_dir = cfg.output_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    eval_epochs = [log for log in trainer.state.log_history if "eval_loss" in log]
    metrics = {
        "run_name": cfg.run_name,
        "method": cfg.method,
        "config": asdict(cfg),
        "train_rows": len(train_ds),
        "eval_rows": len(eval_ds),
        "trainable_params": params["trainable"],
        "total_params": params["total"],
        "trainable_pct": params["trainable_pct"],
        "model_footprint_gb": model_footprint_gb,
        "peak_gpu_memory_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else None,
        "peak_gpu_memory_reserved_gb": torch.cuda.max_memory_reserved() / 1024**3 if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_seconds": train_seconds,
        "epochs_completed": len(eval_epochs),
        "stopped_early": len(eval_epochs) < cfg.num_train_epochs,
        "best_eval_loss": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "final_train_loss": result.training_loss,
        "log_history": trainer.state.log_history,
        "adapter_dir": str(adapter_dir),
    }
    with open(cfg.output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"[{cfg.run_name}] done in {train_seconds / 60:.1f} min, "
          f"{metrics['epochs_completed']} epochs, best eval_loss={metrics['best_eval_loss']:.4f}")
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    train(TrainConfig.from_yaml(args.config))


if __name__ == "__main__":
    main(sys.argv[1:])
