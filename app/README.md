---
title: E-Commerce Support AI
emoji: 🛍️
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: true
license: apache-2.0
short_description: Customer-support chatbot, Qwen2.5-1.5B fine-tuned with LoRA
models:
  - Qwen/Qwen2.5-1.5B-Instruct
  - jerymy-k/qwen2.5-1.5b-ecommerce-support-lora
datasets:
  - bitext/Bitext-customer-support-llm-chatbot-training-dataset
tags:
  - lora
  - peft
  - customer-support
  - qwen2.5
---

# E-Commerce Support AI

A customer-support assistant for online stores (orders, payments, refunds, deliveries, accounts), built by fine-tuning **Qwen2.5-1.5B-Instruct** with **LoRA** on the Bitext customer-support dataset.

| | Base model | Fine-tuned (LoRA) |
|---|---:|---:|
| BLEU | 7.7 | **30.3** |
| ROUGE-L | 21.1 | **39.8** |
| BERTScore-F1 | 20.8 | **49.3** |
| Invented facts | 6% | **0%** |

This Space runs on a free CPU, so answers take a few seconds to stream. In production the model is served with vLLM on a GPU.

Source code, notebooks and full evaluation: [github.com/jerymy-k/E-Commerce-Support-AI](https://github.com/jerymy-k/E-Commerce-Support-AI)
