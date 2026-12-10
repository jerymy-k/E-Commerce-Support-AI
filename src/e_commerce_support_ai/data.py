"""Load the splits produced by notebook 01 and shape them for SFT."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, load_from_disk

from .config import DATASET_PATH, SEED


def load_splits(path: str | Path = DATASET_PATH) -> DatasetDict:
    """Load the train / validation / test splits saved by notebook 01."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run notebooks/01_eda_preprocessing.ipynb first "
            "to create the processed dataset."
        )
    return load_from_disk(str(path))


def stratified_subsample(ds: Dataset, n: int | None, seed: int = SEED, column: str = "intent") -> Dataset:
    """Keep about `n` rows while preserving the share of each intent.

    The same seed gives the same subset, so LoRA and QLoRA train on identical data.
    """
    if n is None or n >= len(ds):
        return ds
    labels = np.array(ds[column])
    classes, counts = np.unique(labels, return_counts=True)
    # Largest-remainder allocation: per-intent quotas proportional to its share, summing to n.
    exact = n * counts / counts.sum()
    quotas = np.floor(exact).astype(int)
    for i in np.argsort(exact - quotas)[::-1][: n - quotas.sum()]:
        quotas[i] += 1

    rng = np.random.default_rng(seed)
    keep: list[int] = []
    for label, k in zip(classes, quotas):
        idx = np.flatnonzero(labels == label)
        keep.extend(rng.choice(idx, size=min(k, len(idx)), replace=False).tolist())
    return ds.select(sorted(keep)).shuffle(seed=seed)


def to_prompt_completion(ds: Dataset) -> Dataset:
    """Split each conversation into a prompt (system + user) and a completion (assistant).

    With this conversational prompt/completion format, TRL applies the Qwen chat
    template itself and computes the loss on the assistant answer only.
    """

    def split(example):
        messages = example["messages"]
        assert messages[-1]["role"] == "assistant"
        return {"prompt": messages[:-1], "completion": messages[-1:]}

    return ds.map(split, remove_columns=ds.column_names)


def prepare_sft_splits(
    train_samples: int | None = None,
    eval_samples: int | None = None,
    seed: int = SEED,
    path: str | Path = DATASET_PATH,
) -> tuple[Dataset, Dataset]:
    """Return the (optionally subsampled) train and validation sets in SFT format."""
    splits = load_splits(path)
    train = stratified_subsample(splits["train"], train_samples, seed)
    val = stratified_subsample(splits["validation"], eval_samples, seed)
    return to_prompt_completion(train), to_prompt_completion(val)
