import json
import tempfile
import unittest
from pathlib import Path

from rag_evaluation.report import collect


class ReportTests(unittest.TestCase):
    def test_partial_ragas_and_missing_values(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run.jsonl"
            ragas = Path(directory) / "ragas.jsonl"
            run.write_text("\n".join(json.dumps(r) for r in [
                {"system_name": "v1", "id": "a", "exact_match": 1, "f1": 0.5},
                {"system_name": "v1", "id": "b", "exact_match": 0, "f1": None},
                {"system_name": "v1", "id": "c", "error": "failed"},
            ]) + "\n")
            ragas.write_text(json.dumps({"id": "a", "scores": {"faithfulness": 0.8}}) + "\n")
            report = collect("v1", [run], [ragas])
            self.assertEqual(report["standard"]["exact_match"], {"mean": 0.5, "n": 2})
            self.assertEqual(report["ragas"]["faithfulness"], {"mean": 0.8, "n": 1})
            self.assertIsNone(report["ragas"]["context_recall"]["mean"])
            self.assertEqual(report["errors"], 1)

    def test_reject_mixed_systems(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text('{"system_name":"other","id":"a"}\n')
            with self.assertRaises(ValueError):
                collect("v1", [path], [])


if __name__ == "__main__":
    unittest.main()
