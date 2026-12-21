import unittest

from rag_baseline.evaluate_ragas import summarize


class RagasSummaryTests(unittest.TestCase):
    def test_missing_scores_are_not_zero(self):
        rows = [
            {"scores": {"faithfulness": 1.0, "context_recall": None}, "errors": {"context_recall": "timeout"}},
            {"scores": {"faithfulness": 0.0, "context_recall": 0.5}, "errors": {}},
        ]
        summary = summarize(rows)
        self.assertEqual(summary["metrics"]["faithfulness"]["mean"], 0.5)
        self.assertEqual(summary["metrics"]["context_recall"], {"mean": 0.5, "scored": 1, "unscored": 1})
        self.assertIsNone(summary["metrics"]["answer_relevancy"]["mean"])
        self.assertEqual(summary["questions_with_errors"], 1)


if __name__ == "__main__":
    unittest.main()
