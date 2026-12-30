"""A document without a summary is counted, not averaged in as a zero."""

import unittest

from evaluation.metrics import compute_rouge, finished_summaries


class FailedSummaryTests(unittest.TestCase):
    def test_failures_are_listed_and_not_scored(self):
        scored, refs, ids, failed = finished_summaries(["a cat sat", "", " "], ["a cat sat", "x", "y"], ["1", "2", "3"])
        self.assertEqual((scored, refs, ids, failed), (["a cat sat"], ["a cat sat"], ["1"], ["2", "3"]))
        self.assertEqual(compute_rouge(scored, refs)["rouge1"]["fmeasure"], 1.0)

    def test_nothing_summarized_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "No document"):
            finished_summaries(["", ""], ["x", "y"], ["1", "2"])


if __name__ == "__main__":
    unittest.main()
