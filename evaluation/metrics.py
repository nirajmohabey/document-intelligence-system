"""ROUGE and optional diversity diagnostics."""

from __future__ import annotations

from math import comb, isqrt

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


def finished_summaries(
    summaries: list[str], references: list[str], doc_ids: list[str]
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Separate documents without a summary, so a failure is counted and not averaged in as a 0.

    Returns the summaries, references and ids that can be scored, then the failed ids.
    """
    done = [i for i, summary in enumerate(summaries) if summary.strip()]
    if not done:
        raise RuntimeError("No document was summarized. See the warnings above for the cause.")
    failed = [doc_id for doc_id, summary in zip(doc_ids, summaries) if not summary.strip()]
    return [summaries[i] for i in done], [references[i] for i in done], [doc_ids[i] for i in done], failed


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


def sample_pairs(n: int, max_pairs: int, seed: int = 42) -> list[tuple[int, int]]:
    """
    Up to max_pairs different (i, j) with i < j < n. All pairs when they fit.

    Draws pair numbers first and works out each pair from its number, so memory follows
    max_pairs and not the number of possible pairs. Pairs are numbered in the order
    (0, 1), (0, 2), ..., (n-2, n-1).
    """
    total = comb(n, 2)
    if max_pairs <= 0 or total == 0:
        return []
    if total <= max_pairs:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    chosen = np.random.default_rng(seed).choice(total, size=max_pairs, replace=False)
    pairs: list[tuple[int, int]] = []
    for number in chosen:
        # Count back from the last pair. The final k(k+1)/2 pairs start at n-1-k or later.
        behind = total - 1 - int(number)
        k = (isqrt(8 * behind + 1) - 1) // 2
        pairs.append((n - 2 - k, n - 1 - (behind - comb(k + 1, 2))))
    return pairs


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
    pairs = sample_pairs(n, max_pairs)
    dists: list[float] = []
    for i, j in pairs:
        sim = float(np.dot(emb[i], emb[j]))
        dists.append(1.0 - sim)
    return {
        "mean_cosine_distance": float(np.mean(dists)) if dists else 0.0,
        "pairs_used": float(len(dists)),
    }
