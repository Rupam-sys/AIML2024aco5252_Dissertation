import unittest
from unittest.mock import Mock

from rag_baseline.retrieval import SearchHit
from rag_corrective.layer import CorrectiveLayer


def hit(name):
    return SearchHit(name, name, {"source": name})


class CorrectiveTests(unittest.TestCase):
    def test_correct_does_not_search(self):
        judge, retrieve, external = Mock(), Mock(), Mock()
        judge.score.return_value = [0.9, 0.1]
        layer = CorrectiveLayer(judge, retrieve=retrieve, external_search=external)
        result = layer.apply(None, "question", [hit("a"), hit("b")])
        self.assertEqual([h.text for h in result.hits], ["a"])
        self.assertEqual(result.trace["route"], "correct")
        judge.rewrite.assert_not_called()
        retrieve.assert_not_called()
        external.assert_not_called()

    def test_ambiguous_combines_and_rescores(self):
        judge = Mock()
        judge.score.side_effect = [[0.5], [0.4, 0.9]]
        judge.rewrite.return_value = ["rewrite"]
        retrieve = Mock(return_value=[hit("new")])
        result = CorrectiveLayer(judge, retrieve=retrieve).apply(None, "question", [hit("old")])
        self.assertEqual(result.trace["route"], "ambiguous")
        self.assertEqual([h.text for h in result.hits], ["new", "old"])
        retrieve.assert_called_once_with(None, "rewrite", top_k=5)

    def test_incorrect_discards_initial_and_uses_opt_in_external(self):
        judge = Mock()
        judge.score.side_effect = [[0.1], [0.8, 0.6]]
        judge.rewrite.return_value = ["rewrite"]
        external = Mock(return_value=[hit("external")])
        result = CorrectiveLayer(judge, retrieve=Mock(return_value=[hit("local")]),
                                 external_search=external).apply(None, "question", [hit("old")])
        self.assertEqual(result.trace["route"], "incorrect")
        self.assertTrue(result.trace["external_search_used"])
        self.assertEqual([h.text for h in result.hits], ["local", "external"])
        external.assert_called_once_with("rewrite", limit=5)

    def test_judge_error_falls_back_and_is_recorded(self):
        judge = Mock()
        judge.score.side_effect = RuntimeError("offline")
        result = CorrectiveLayer(judge).apply(None, "question", [hit("old")])
        self.assertEqual(result.trace["route"], "judge_error")
        self.assertEqual(result.hits[0].text, "old")
        self.assertTrue(result.trace["errors"])

    def test_failed_correction_does_not_use_rejected_passages(self):
        judge = Mock()
        judge.score.return_value = [0.1]
        judge.rewrite.side_effect = RuntimeError("rewrite failed")
        result = CorrectiveLayer(judge, retrieve=Mock(return_value=[])).apply(None, "q", [hit("old")])
        self.assertEqual(result.hits, [])
        self.assertEqual(result.trace["queries"], ["q"])

    def test_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            CorrectiveLayer(Mock(), low=0.8, high=0.3)


if __name__ == "__main__":
    unittest.main()
