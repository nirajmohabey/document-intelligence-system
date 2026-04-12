"""Assemble per-document structured JSON records."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
from scipy import sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer


def _topk_for_rows(
    X: sp.csr_matrix,
    feats: np.ndarray,
    row_start: int,
    row_end: int,
    top_n: int,
) -> list[list[str]]:
    out: list[list[str]] = []
    for i in range(row_start, row_end):
        row = X.getrow(i)
        coo = row.tocoo()
        if coo.nnz == 0:
            out.append([])
            continue
        data = np.asarray(coo.data).ravel()
        cols = np.asarray(coo.col).ravel()
        order = np.argsort(-data)[:top_n]
        terms = [str(feats[cols[j]]) for j in order]
        out.append(terms)
    return out


def extract_keywords(
    train_corpus: list[str],
    eval_docs: list[str],
    top_n: int,
    ngram_range: tuple[int, int],
    max_features: int = 60_000,
    *,
    max_workers: int = 1,
    min_rows_for_parallel: int = 32,
) -> list[list[str]]:
    """
    Top TF-IDF n-grams per eval document.
    Vectorizer is fit on train_corpus only so IDF statistics do not use test text.
    Row-wise top-k can be parallelized over index ranges (deterministic merge order).
    """
    vec = TfidfVectorizer(
        max_features=max_features,
        stop_words="english",
        ngram_range=ngram_range,
        min_df=1,
        sublinear_tf=True,
    )
    vec.fit(train_corpus)
    X = vec.transform(eval_docs)
    if not sp.isspmatrix_csr(X):
        X = X.tocsr()
    feats = np.array(vec.get_feature_names_out())
    n_docs = X.shape[0]
    if n_docs == 0:
        return []

    workers = max(1, int(max_workers))
    if workers <= 1 or n_docs < int(min_rows_for_parallel):
        return _topk_for_rows(X, feats, 0, n_docs, top_n)

    chunk = max(1, (n_docs + workers - 1) // workers)
    ranges: list[tuple[int, int]] = []
    s = 0
    while s < n_docs:
        e = min(n_docs, s + chunk)
        ranges.append((s, e))
        s = e

    parts: list[tuple[int, list[list[str]]]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_topk_for_rows, X, feats, a, b, top_n): a
            for a, b in ranges
        }
        for fut in as_completed(futs):
            start = futs[fut]
            block = fut.result()
            parts.append((start, block))
    parts.sort(key=lambda x: x[0])
    merged: list[list[str]] = []
    for _start, block in parts:
        merged.extend(block)
    return merged


def build_records(
    doc_ids: list[str],
    articles: list[str],
    summaries: list[str],
    topic_ids: list[int],
    topic_labels: dict[int, list[str]],
    keywords: list[list[str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, did in enumerate(doc_ids):
        tid = int(topic_ids[i])
        label_terms = topic_labels.get(tid, [f"cluster_{tid}"])
        rows.append(
            {
                "document_id": did,
                "summary": summaries[i],
                "topics": [
                    {
                        "topic_id": tid,
                        "label_terms": label_terms,
                    }
                ],
                "keywords": keywords[i],
                "article_char_len": len(articles[i]),
            }
        )
    return rows
