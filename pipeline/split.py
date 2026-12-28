"""
Split policy documentation (no custom random split — uses official HF splits).

- train: fit topic clustering (embeddings + KMeans) only
- validation: reserved for future tuning / development (unused in default run)
- test: held-out summarization evaluation + insight generation
"""

from __future__ import annotations

from datasets import Dataset, DatasetDict

from pipeline.dataset import attach_doc_ids, subset_dataset


def prepare_splits(
    ds_dict: DatasetDict,
    max_train_for_topic_fit: int,
    max_eval_samples: int,
    seed: int,
) -> tuple[Dataset, Dataset, Dataset]:
    """
    Returns (train_fit, validation, test_eval) with document_id and row caps.

    Topic model is fit on train_fit only. Metrics and insights use test_eval only.
    """
    # Name rows before sampling, so each id points at its source row.
    train = attach_doc_ids(ds_dict["train"], "train")
    val = attach_doc_ids(ds_dict["validation"], "validation")
    test = attach_doc_ids(ds_dict["test"], "test")

    train_fit = subset_dataset(train, max_train_for_topic_fit, seed)
    test_eval = subset_dataset(test, max_eval_samples, seed)

    return train_fit, val, test_eval
