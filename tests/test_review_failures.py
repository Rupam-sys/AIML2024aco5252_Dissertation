import unittest

from rag_verification.agents import ReviewPipeline


class BrokenVerifier:
    prompt_tokens = 0
    completion_tokens = 0
    usage_complete = True

    def verify(self, *args):
        raise RuntimeError("A supported or contradicted verdict requires a passage quote.")


class ReviewFailureTests(unittest.TestCase):
    def test_invalid_verifier_is_recorded_as_uncertain(self):
        pipeline = ReviewPipeline(None, BrokenVerifier())
        result = pipeline.run("question", "answer", [], adversarial_enabled=False)
        self.assertEqual(result["verdict"]["status"], "uncertain")
        self.assertEqual(len(result["errors"]), 2)

    def test_service_failure_propagates(self):
        class OfflineVerifier(BrokenVerifier):
            def verify(self, *args):
                raise RuntimeError("Corrective model call failed: connection refused")
        with self.assertRaises(RuntimeError):
            ReviewPipeline(None, OfflineVerifier()).run("q", "a", [], adversarial_enabled=False)


if __name__ == "__main__":
    unittest.main()
