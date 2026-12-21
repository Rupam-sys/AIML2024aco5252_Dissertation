import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rag_baseline.evaluate import answer_scores, evaluate_question, supporting_fact_recall, summarize
from rag_baseline.llm import ChatResult
from rag_baseline.retrieval import SearchHit


class EvaluationTests(unittest.TestCase):
    def test_answer_scores(self):
        self.assertEqual(answer_scores("The Eiffel Tower!", "Eiffel Tower"), (1.0, 1.0))
        self.assertEqual(answer_scores("yes indeed", "yes"), (0.0, 0.0))
        self.assertEqual(answer_scores("red blue", "red green"), (0.0, 0.5))

    def test_fact_recall_deduplicates_and_excludes_invalid(self):
        hit = SearchHit("chunk", "text", {"document_id": "doc", "sentence_ids": "[0, 1]"})
        facts = [{"document_id": "doc", "sentence_id": 0, "evidence": "a"},
                 {"document_id": "doc", "sentence_id": 2, "evidence": "b"},
                 {"document_id": "doc", "sentence_id": 9, "evidence": None}]
        self.assertEqual(supporting_fact_recall([hit, hit], facts), (0.5, 1, 2))
        self.assertEqual(supporting_fact_recall([], []), (None, 0, 0))

    @patch("rag_baseline.evaluate.chat_with_usage", return_value=ChatResult("yes", 12, 1))
    @patch("rag_baseline.evaluate.retrieve_dense")
    def test_question_and_summary(self, retrieve, chat):
        retrieve.return_value = [SearchHit("chunk", "evidence", {
            "document_id": "doc", "sentence_ids": "[0]"})]
        label = {"id": "q1", "question": "Question?", "answer": "yes",
                 "supporting_facts": [{"document_id": "doc", "sentence_id": 0, "evidence": "evidence"}]}
        args = SimpleNamespace(mode="dense", top_k=5, model="test", ollama_url="local", timeout=10)
        row = evaluate_question(label, None, args)
        self.assertEqual(row["exact_match"], 1.0)
        self.assertEqual(row["supporting_fact_recall"], 1.0)
        self.assertEqual(row["total_tokens"], 13)
        self.assertEqual(summarize([row])["successful"], 1)
        self.assertNotIn("yes", chat.call_args.args[0][1]["content"])

    @patch("rag_baseline.evaluate.chat_with_usage", side_effect=RuntimeError("offline"))
    @patch("rag_baseline.evaluate.retrieve_dense", return_value=[SearchHit("c", "text", {})])
    def test_generation_error_is_recorded(self, retrieve, chat):
        label = {"id": "q", "question": "Q?", "answer": "yes", "supporting_facts": []}
        args = SimpleNamespace(mode="dense", top_k=5, model="test", ollama_url="local", timeout=10)
        row = evaluate_question(label, None, args)
        self.assertEqual(row["error"], "offline")
        self.assertIsNone(row["exact_match"])
        self.assertEqual(summarize([row])["errors"], 1)


if __name__ == "__main__":
    unittest.main()
