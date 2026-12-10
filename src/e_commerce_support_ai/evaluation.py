"""Batched generation, automatic metrics and hallucination heuristics for model comparison."""

from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
import torch


@torch.inference_mode()
def generate_batch(model, tokenizer, conversations: list[list[dict]], max_new_tokens: int = 256,
                   batch_size: int = 16) -> tuple[list[str], dict]:
    """Greedy answers for many conversations, with timing statistics."""
    tokenizer.padding_side = "left"  # decoder-only models must be padded on the left to generate
    answers, new_tokens, start = [], 0, time.perf_counter()
    for i in range(0, len(conversations), batch_size):
        batch = conversations[i:i + batch_size]
        prompts = [tokenizer.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
        generated = output[:, inputs["input_ids"].shape[1]:]
        new_tokens += int((generated != tokenizer.pad_token_id).sum())
        answers += [a.strip() for a in tokenizer.batch_decode(generated, skip_special_tokens=True)]
    seconds = time.perf_counter() - start
    return answers, {"seconds": seconds, "generated_tokens": new_tokens,
                     "tokens_per_second": new_tokens / seconds, "seconds_per_answer": seconds / len(conversations)}


def bleu_rouge(predictions: list[str], references: list[str]) -> dict:
    """Corpus BLEU (sacrebleu) and mean ROUGE-1/2/L F1 (rouge_score)."""
    import sacrebleu
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge = [scorer.score(r, p) for p, r in zip(predictions, references)]
    return {
        "BLEU": sacrebleu.corpus_bleu(predictions, [references]).score,
        **{k.upper().replace("ROUGE", "ROUGE-"): 100 * float(np.mean([s[k].fmeasure for s in rouge]))
           for k in ["rouge1", "rouge2", "rougeL"]},
    }


def bertscore(predictions: list[str], references: list[str], **kwargs) -> dict:
    """Semantic similarity with BERTScore (roberta-large, rescaled with the baseline by default)."""
    from bert_score import score

    kwargs = {"lang": "en", "rescale_with_baseline": True, "batch_size": 32, **kwargs}
    # bert_score crashes on empty strings with transformers 5: score an empty answer as "-".
    predictions = [p if p.strip() else "-" for p in predictions]
    p, r, f = score(predictions, references, verbose=False, **kwargs)
    return {"BERTScore-P": 100 * p.mean().item(), "BERTScore-R": 100 * r.mean().item(),
            "BERTScore-F1": 100 * f.mean().item()}


# Concrete facts a support bot should not invent: the Bitext references use placeholders
# such as {{Order Number}} or {{Customer Support Phone Number}} instead of real values.
FACT_PATTERNS = {
    "url": r"https?://\S+|www\.\S+",
    "email": r"\b[\w.+-]+@[\w-]+\.[\w.]+\b",
    "phone": r"\+?\d[\d\s().-]{7,}\d",
    "money": r"[$€£]\s?\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?\s?(?:USD|EUR|dollars|euros)\b",
    "duration": r"\b\d+\s?(?:-\s?\d+\s?)?(?:hours?|days?|business days|weeks?|months?)\b",
}
PLACEHOLDER = re.compile(r"\{\{[^{}]+\}\}")


def hallucination_flags(prediction: str, reference: str, instruction: str) -> dict:
    """Flag concrete facts in the answer that appear neither in the customer message nor the reference."""
    source = f"{instruction} {reference}".lower()
    flags = {}
    for name, pattern in FACT_PATTERNS.items():
        found = [m.strip() for m in re.findall(pattern, prediction, flags=re.IGNORECASE)]
        flags[f"invented_{name}"] = [f for f in found if f.lower() not in source]
    flags["uses_placeholders"] = bool(PLACEHOLDER.search(prediction))
    flags["any_invented_fact"] = any(flags[f"invented_{n}"] for n in FACT_PATTERNS)
    return flags


def hallucination_table(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Share of answers (%) with each kind of invented fact, per model."""
    rows = {}
    for m in models:
        flags = pd.DataFrame([hallucination_flags(p, r, i) for p, r, i in
                              zip(df[m], df["reference"], df["instruction"])])
        rows[m] = {
            **{f"{n} (%)": 100 * flags[f"invented_{n}"].map(bool).mean() for n in FACT_PATTERNS},
            "Any invented fact (%)": 100 * flags["any_invented_fact"].mean(),
            "Uses placeholders (%)": 100 * flags["uses_placeholders"].mean(),
            "Mean length (words)": df[m].str.split().str.len().mean(),
        }
    return pd.DataFrame(rows).T.round(1)  # one row per model
