import unittest

from rag_evaluation.compare import compare, index_rows
from rag_evaluation.metrics import answer_scores, supporting_fact_recall
from rag_evaluation.run import evaluate


class SharedEvaluationTests(unittest.TestCase):
    def test_any_system_uses_same_scoring(self):
        label = {"id": "q", "question": "Q?", "answer": "yes",
                 "supporting_facts": [{"document_id": "d", "sentence_id": 0, "evidence": "text"}]}
        def system(question):
            return {"answer": "yes", "retrieved_passages": [
                {"text": "text", "metadata": {"document_id": "d", "sentence_ids": [0]}}]}
        first = evaluate(label, system, "hybrid")
        second = evaluate(label, system, "proposed")
        self.assertEqual(first["supporting_fact_recall"], 1)
        self.assertEqual(answer_scores("The answer", "answer"), (1, 1))
        report = compare(index_rows([first, second]), {})
        self.assertEqual(report["common_successful_questions"], 1)
        self.assertEqual(report["metrics"]["exact_match"]["means"]["proposed"], 1)

    def test_missing_scores_use_common_questions(self):
        rows = [{"system_name": name, "id": "q", "question": "Q", "gold_answer": "A",
                 "exact_match": 1, "error": None} for name in ("a", "b")]
        ragas = {("a", "q"): {"scores": {"faithfulness": 0.5}}}
        report = compare(index_rows(rows), ragas)
        self.assertEqual(report["metrics"]["ragas_faithfulness"]["questions"], 0)

    def test_adapter_error_is_recorded(self):
        def broken(question):
            raise RuntimeError("failed")
        row = evaluate({"id": "q", "question": "Q", "answer": "A", "supporting_facts": []}, broken, "proposed")
        self.assertIn("failed", row["error"])
        self.assertIsNone(row["exact_match"])


if __name__ == "__main__":
    unittest.main()
