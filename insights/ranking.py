"""Importance scoring, high-signal flags, and coarse categories."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np


def add_decision_fields(
    records: list[dict[str, Any]],
    *,
    keyword_weight: float,
    compression_weight: float,
    length_weight: float,
    topic_rarity_weight: float,
    high_signal_percentile: float,
) -> list[dict[str, Any]]:
    """
    Adds:
    - importance_score (0..1 after min-max on batch)
    - high_signal (bool)
    - category (slug from dominant topic term)
    """
    if not records:
        return records

    topic_counts = Counter(r["topics"][0]["topic_id"] for r in records)
    n = len(records)

    raw_scores: list[float] = []
    for r in records:
        art_len = max(1, int(r.get("article_char_len", 1)))
        summ_len = max(1, len(r.get("summary", "")))
        compression = min(1.0, summ_len / art_len)
        n_kw = len(r.get("keywords", []))
        kw_norm = min(1.0, n_kw / 10.0)
        len_norm = min(1.0, np.log1p(art_len) / np.log1p(8000.0))
        tid = r["topics"][0]["topic_id"]
        rarity = 1.0 - (topic_counts[tid] / n)
        raw = (
            keyword_weight * kw_norm
            + compression_weight * compression
            + length_weight * len_norm
            + topic_rarity_weight * rarity
        )
        raw_scores.append(float(raw))

    arr = np.asarray(raw_scores, dtype=np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-9:
        norm = [0.5] * n
    else:
        norm = ((arr - lo) / (hi - lo)).tolist()

    thresh = float(np.quantile(arr, high_signal_percentile))
    generic = frozenset(
        {"said", "new", "year", "years", "people", "time", "mr", "mrs", "old", "the", "a"}
    )

    for r, imp, rs in zip(records, norm, raw_scores):
        terms = r["topics"][0].get("label_terms") or ["general"]
        kws = r.get("keywords") or []
        if kws:
            category = str(kws[0]).lower().replace(" ", "_")[:48]
        else:
            category = "general"
            for t in terms:
                slug = str(t).lower().replace(" ", "_")
                if slug and slug not in generic:
                    category = slug[:48]
                    break
        r["importance_score"] = round(float(imp), 4)
        r["importance_raw"] = round(float(rs), 4)
        r["high_signal"] = bool(rs >= thresh)
        r["category"] = category

    return records
