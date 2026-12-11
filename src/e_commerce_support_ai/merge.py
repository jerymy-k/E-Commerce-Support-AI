"""Merge a LoRA / QLoRA adapter into the base model so vLLM can serve it as a plain model.

Usage (from the project root):
    PYTHONPATH=src python -m e_commerce_support_ai.merge --adapter outputs/lora/adapter --out outputs/merged/lora
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import MODEL_ID


def merge_adapter(adapter_dir: str | Path, out_dir: str | Path, model_id: str = MODEL_ID) -> Path:
    """Fold W + (alpha/r)·BA into each adapted weight and save a standalone bf16 model.

    A QLoRA adapter is merged into the bf16 base as well: merging into 4-bit weights
    would round the update away, and vLLM serves the merged model in bf16 anyway.
    """
    out_dir = Path(out_dir)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(model_id).save_pretrained(out_dir)
    return out_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model-id", default=MODEL_ID)
    args = parser.parse_args(argv)
    print("Merged model saved to", merge_adapter(args.adapter, args.out, args.model_id))


if __name__ == "__main__":
    main()
