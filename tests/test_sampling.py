"""Pair sampling stays small and correct. Document ids point at source rows."""

import itertools
import tracemalloc
import unittest

import numpy as np
from datasets import Dataset, DatasetDict

from evaluation.metrics import compute_diversity, sample_pairs
from pipeline.split import prepare_splits


class PairTests(unittest.TestCase):
    def test_same_pairs_as_listing_them_all(self):
        # The earlier code listed every pair, then drew from the list with this seed.
        for n, cap in [(3, 1), (4, 5), (30, 100), (200, 500)]:
            every = list(itertools.combinations(range(n), 2))
            drawn = np.random.default_rng(42).choice(len(every), size=cap, replace=False)
            self.assertEqual(sample_pairs(n, cap), [every[i] for i in drawn])

    def test_every_pair_can_be_reached_once(self):
        for n in (2, 3, 7, 40):
            every = list(itertools.combinations(range(n), 2))
            self.assertEqual(sample_pairs(n, len(every)), every)
            self.assertLessEqual(set(sample_pairs(n, len(every) - 1)), set(every))
            self.assertEqual(len(set(sample_pairs(n, len(every) - 1))), len(every) - 1)

    def test_too_few_documents_or_no_budget(self):
        self.assertEqual([sample_pairs(0, 5), sample_pairs(1, 5), sample_pairs(9, 0)], [[], [], []])

    def test_large_run_keeps_memory_bounded(self):
        # 200,000 documents have about 20 billion pairs.
        n = 200_000
        tracemalloc.start()
        try:
            pairs = sample_pairs(n, 500)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 5_000_000)
        self.assertEqual(len(set(pairs)), 500)
        self.assertTrue(all(0 <= i < j < n for i, j in pairs))

    def test_diversity_value(self):
        class Encoder:
            def encode(self, texts, **_):
                return [[1.0, 0.0] if t == "a" else [0.0, 1.0] for t in texts]

        result = compute_diversity(["a", "a", "b"], Encoder())
        self.assertAlmostEqual(result["mean_cosine_distance"], 2 / 3)
        self.assertEqual(result["pairs_used"], 3)
        self.assertEqual(compute_diversity(["a"], Encoder())["pairs_used"], 0)


class DocumentIdTests(unittest.TestCase):
    def setUp(self):
        def split(name, rows):
            return Dataset.from_dict({"article": [f"{name} article {i}" for i in range(rows)]})

        self.source = DatasetDict(train=split("train", 50), validation=split("validation", 5), test=split("test", 40))

    def test_ids_name_the_source_row_for_any_seed_and_cap(self):
        for seed, cap in [(42, 8), (42, 20), (7, 8), (7, 0)]:
            train, val, test = prepare_splits(self.source, 10, cap, seed)
            self.assertEqual((len(train), len(val), len(test)), (10, 5, cap or 40))
            for part in (train, val, test):
                for row in part.filter(lambda r: "3" in r["article"] or "1" in r["article"]):
                    split, number = row["document_id"].rsplit("_", 1)
                    self.assertEqual(row["article"], self.source[split][int(number)]["article"])


if __name__ == "__main__":
    unittest.main()
