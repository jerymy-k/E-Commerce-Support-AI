"""Model, tokenizer, LoRA / QLoRA construction and inference helpers."""

from __future__ import annotations

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .config import MODEL_ID, TrainConfig


def compute_dtype() -> torch.dtype:
    """bf16 where the GPU supports it (Ampere and newer), else fp16, else fp32 on CPU."""
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_tokenizer(model_id: str = MODEL_ID):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def bnb_4bit_config() -> BitsAndBytesConfig:
    """QLoRA quantization: 4-bit NormalFloat (NF4) with double quantization."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype(),
    )


def load_base_model(model_id: str = MODEL_ID, quantize_4bit: bool = False):
    """Load the base model in bf16/fp16 (LoRA) or in 4-bit NF4 (QLoRA)."""
    kwargs = {"dtype": compute_dtype()}
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    if quantize_4bit:
        kwargs["quantization_config"] = bnb_4bit_config()
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.config.use_cache = False  # cache is useless during training
    return model


def lora_config(cfg: TrainConfig) -> LoraConfig:
    return LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )


def build_peft_model(cfg: TrainConfig):
    """Base model + LoRA adapters. For QLoRA the frozen base is quantized to 4-bit."""
    quantize = cfg.method == "qlora"
    model = load_base_model(cfg.model_id, quantize_4bit=quantize)
    if quantize:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.gradient_checkpointing
        )
    elif cfg.gradient_checkpointing:
        model.enable_input_require_grads()  # needed for checkpointing with frozen embeddings
    return get_peft_model(model, lora_config(cfg))


def count_parameters(model) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total, "trainable_pct": 100 * trainable / total}


def load_finetuned(adapter_dir: str, model_id: str = MODEL_ID, quantize_4bit: bool = False):
    """Base model + saved adapter, ready for inference."""
    base = load_base_model(model_id, quantize_4bit=quantize_4bit)
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.config.use_cache = True
    return model.eval()


@torch.inference_mode()
def generate_reply(model, tokenizer, messages: list[dict], max_new_tokens: int = 256) -> str:
    """Greedy answer to a conversation (system + user messages)."""
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
