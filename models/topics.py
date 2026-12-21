"""Embedding-based document clustering for thematic topics."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

from models.checkpoints import EMBEDDER, checkpoint


def _encoder_uses_cuda(encoder: SentenceTransformer) -> bool:
    try:
        return next(encoder.parameters()).is_cuda
    except StopIteration:
        return False


class TopicModel:
    def __init__(
        self,
        embedding_model: str,
        n_clusters: int,
        random_state: int,
        max_features_label: int = 12,
    ) -> None:
        self.embedding_model_name = embedding_model
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.max_features_label = max_features_label
        self._encoder = SentenceTransformer(
            checkpoint(embedding_model, EMBEDDER), trust_remote_code=False, local_files_only=True,
            model_kwargs={"use_safetensors": True, "use_kernels": False},
        )
        self._kmeans: KMeans | None = None

    def fit(
        self,
        train_texts: list[str],
        *,
        batch_size: int = 64,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Fit KMeans on training embeddings only."""
        emb = np.asarray(
            self._encoder.encode(
                train_texts,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
            )
        )
        self._kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
        )
        return self._kmeans.fit_predict(emb)

    def predict(
        self,
        texts: list[str],
        *,
        batch_size: int = 64,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if self._kmeans is None:
            raise RuntimeError("TopicModel must be fit on train split before predict.")
        emb = np.asarray(
            self._encoder.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
            )
        )
        return self._kmeans.predict(emb)

    def cluster_keyword_labels(
        self,
        train_texts: list[str],
        train_labels: np.ndarray,
        *,
        max_workers: int = 1,
    ) -> dict[int, list[str]]:
        """TF-IDF terms per cluster (fit on cluster-local corpus only)."""
        if max_workers <= 1:
            return self._cluster_labels_sequential(train_texts, train_labels)

        def one_cluster(c: int) -> tuple[int, list[str]]:
            cluster_texts = [t for t, lab in zip(train_texts, train_labels) if int(lab) == c]
            if not cluster_texts:
                return c, [f"cluster_{c}"]
            vec = TfidfVectorizer(
                max_features=self.max_features_label,
                stop_words="english",
                ngram_range=(1, 2),
            )
            X = vec.fit_transform(cluster_texts)
            scores = np.asarray(X.sum(axis=0)).ravel()
            feats = np.array(vec.get_feature_names_out())
            order = np.argsort(-scores)
            top_k = min(6, len(feats))
            return c, feats[order[:top_k]].tolist()

        out: dict[int, list[str]] = {}
        workers = min(max_workers, self.n_clusters)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(one_cluster, c) for c in range(self.n_clusters)]
            for fut in as_completed(futures):
                c, terms = fut.result()
                out[c] = terms
        return out

    def _cluster_labels_sequential(
        self,
        train_texts: list[str],
        train_labels: np.ndarray,
    ) -> dict[int, list[str]]:
        out: dict[int, list[str]] = {}
        for c in range(self.n_clusters):
            cluster_texts = [t for t, lab in zip(train_texts, train_labels) if int(lab) == c]
            if not cluster_texts:
                out[c] = [f"cluster_{c}"]
                continue
            vec = TfidfVectorizer(
                max_features=self.max_features_label,
                stop_words="english",
                ngram_range=(1, 2),
            )
            X = vec.fit_transform(cluster_texts)
            scores = np.asarray(X.sum(axis=0)).ravel()
            feats = np.array(vec.get_feature_names_out())
            order = np.argsort(-scores)
            top_k = min(6, len(feats))
            out[c] = feats[order[:top_k]].tolist()
        return out

    @property
    def encoder(self) -> SentenceTransformer:
        return self._encoder

    def encoder_on_cuda(self) -> bool:
        return _encoder_uses_cuda(self._encoder)
