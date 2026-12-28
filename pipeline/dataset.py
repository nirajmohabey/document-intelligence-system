"""Download and load CNN/DailyMail with official train/validation/test splits."""

from __future__ import annotations

from datasets import Dataset, DatasetDict, load_dataset


def load_cnn_dailymail(
    name: str = "cnn_dailymail",
    config: str = "3.0.0",
    trust_remote_code: bool = False,
) -> DatasetDict:
    """
    Load CNN/DailyMail (HuggingFace).
    Splits are publisher-provided; no random re-splitting (avoids leakage confusion).
    """
    ds: DatasetDict = load_dataset(
        name,
        config,
        trust_remote_code=trust_remote_code,
    )
    required = {"train", "validation", "test"}
    missing = required - set(ds.keys())
    if missing:
        raise ValueError(f"Dataset missing splits: {missing}")
    return ds


def subset_dataset(ds: Dataset, max_rows: int | None, seed: int) -> Dataset:
    """Deterministic row cap for long-running steps."""
    if max_rows is None or max_rows <= 0 or max_rows >= len(ds):
        return ds
    return ds.shuffle(seed=seed).select(range(max_rows))


def attach_doc_ids(ds: Dataset, split_name: str, id_column: str = "document_id") -> Dataset:
    """
    String ids: split name + row number in the source split.

    Call this before shuffling or filtering. An id then names the same article for any
    seed or row cap.
    """
    return ds.add_column(id_column, [f"{split_name}_{i}" for i in range(len(ds))])
