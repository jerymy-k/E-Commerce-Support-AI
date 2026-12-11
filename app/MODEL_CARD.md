---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
license: apache-2.0
language:
  - en
datasets:
  - bitext/Bitext-customer-support-llm-chatbot-training-dataset
pipeline_tag: text-generation
tags:
  - lora
  - peft
  - customer-support
  - e-commerce
---

# Qwen2.5-1.5B E-Commerce Support (LoRA adapter)

A LoRA adapter that turns **Qwen2.5-1.5B-Instruct** into a customer-support assistant for online stores: orders, payments, refunds, deliveries and account management.

- **Demo:** [E-Commerce Support AI Space](https://huggingface.co/spaces/jerymy-k/ecommerce-support-ai)
- **Code, notebooks and evaluation:** [github.com/jerymy-k/E-Commerce-Support-AI](https://github.com/jerymy-k/E-Commerce-Support-AI)

## Training

| | |
|---|---|
| Data | Bitext Customer Support (26,872 pairs, 27 intents), split 80/10/10 grouped by instruction; stratified subset of 6,000 training and 800 validation conversations |
| Adapter | LoRA r=16, alpha=32, dropout 0.05 on `q_proj`, `k_proj`, `v_proj`, `o_proj` (4.4 M trainable parameters, 0.28%) |
| Objective | Supervised fine-tuning (TRL `SFTTrainer`), loss on the assistant answer only |
| Optimisation | lr 2e-4 cosine, effective batch 16, bf16, max length 512, up to 10 epochs with early stopping (best epoch 5) |
| Hardware | 1× RTX 5080, 26 minutes |

## Evaluation (200 test conversations)

| | Base model | This adapter |
|---|---:|---:|
| BLEU | 7.7 | **30.3** |
| ROUGE-L | 21.1 | **39.8** |
| BERTScore-F1 | 20.8 | **49.3** |
| Answers with invented facts | 6% | **0%** |

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(base_id, dtype="auto")
model = PeftModel.from_pretrained(model, "jerymy-k/qwen2.5-1.5b-ecommerce-support-lora").merge_and_unload()

messages = [
    {"role": "system", "content": "You are a helpful e-commerce customer support assistant. Provide clear, polite and accurate guidance about orders, payments, refunds, deliveries and account management. Do not invent company policies or claim to have performed actions you cannot verify."},
    {"role": "user", "content": "How can I cancel my order?"},
]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
output = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Limitations

Answers follow the Bitext template closely and contain placeholders such as `{{Order Number}}` or `{{Customer Support Phone Number}}`, which a real back-end must replace with company data. The model can describe generic procedures that do not match a specific company's system.
