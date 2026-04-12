"""ROUGE and optional diversity diagnostics."""

from __future__ import annotations

import itertools
import numpy as np
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer


def compute_rouge(predictions: list[str], references: list[str]) -> dict[str, dict[str, float]]:
    """Aggregate ROUGE-1/2/L F1 (tokenized)."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    agg = {k: {"precision": 0.0, "recall": 0.0, "fmeasure": 0.0} for k in ["rouge1", "rouge2", "rougeL"]}
    n = len(predictions)
    if n == 0:
        return agg
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        for k in agg:
            agg[k]["precision"] += scores[k].precision
            agg[k]["recall"] += scores[k].recall
            agg[k]["fmeasure"] += scores[k].fmeasure
    for k in agg:
        for m in agg[k]:
            agg[k][m] /= n
    return agg


def qualitative_examples(
    predictions: list[str],
    references: list[str],
    doc_ids: list[str],
    k: int = 3,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Fixed-seed sample for manual inspection."""
    rng = np.random.default_rng(seed)
    if len(predictions) == 0:
        return []
    idx = rng.choice(len(predictions), size=min(k, len(predictions)), replace=False)
    out: list[dict[str, str]] = []
    for i in idx:
        out.append(
            {
                "document_id": doc_ids[int(i)],
                "reference": references[int(i)][:1200],
                "prediction": predictions[int(i)][:1200],
            }
        )
    return out


def compute_diversity(
    texts: list[str],
    encoder: SentenceTransformer,
    max_pairs: int = 500,
    encode_batch_size: int = 64,
) -> dict[str, float]:
    """
    Mean cosine distance between random pairs of summary embeddings (higher = more diverse).
    Capped for runtime on CPU. Reuses a shared SentenceTransformer instance.
    """
    if len(texts) < 2:
        return {"mean_cosine_distance": 0.0, "pairs_used": 0.0}
    emb = np.asarray(
        encoder.encode(
            texts,
            batch_size=encode_batch_size,
            show_progress_bar=False,
        )
    )
    # normalize
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    emb = emb / norms
    n = len(texts)
    pairs = list(itertools.combinations(range(n), 2))
    rng = np.random.default_rng(42)
    if len(pairs) > max_pairs:
        idx = rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[int(i)] for i in idx]
    dists: list[float] = []
    for i, j in pairs:
        sim = float(np.dot(emb[i], emb[j]))
        dists.append(1.0 - sim)
    return {
        "mean_cosine_distance": float(np.mean(dists)) if dists else 0.0,
        "pairs_used": float(len(dists)),
    }
