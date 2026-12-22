import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from rag_token_bandit.policy import FEATURES, ROUTES, RoutePolicy, features
from rag_token_bandit.runtime import TokenRAG, token_count


class TokenBanditTests(unittest.TestCase):
    def test_features_use_only_question_and_hits(self):
        hit = Mock(text="Who wrote the book", cosine_distance=.4, metadata={"article_title": "Book"})
        x = features("Who wrote the book?", [hit])
        self.assertEqual(len(x), len(FEATURES))
        self.assertTrue(np.isfinite(x).all())

    def test_selected_route_only_is_updated_and_roundtrips(self):
        row = {"question_hash": "q", "features": [1.] + [0.] * (len(FEATURES)-1),
               "routes": {r: {"f1": .5, "em": 0, "recall": .5, "tokens": 100} for r in ROUTES}}
        p = RoutePolicy(.3).fit([row])
        self.assertEqual(sum(p.counts.values()), 1)
        self.assertEqual(p.count, 1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "policy.json"
            p.save(path, {"model": "test"})
            loaded, config = RoutePolicy.load(path)
            self.assertEqual(loaded.excluded, {"q"})
            self.assertEqual(config["model"], "test")

    def test_accept_route_does_not_call_review(self):
        engine = TokenRAG.__new__(TokenRAG)
        engine.env = Mock()
        engine.env.generate.return_value = ("answer", {"prompt_tokens": 10, "completion_tokens": 2})
        result = engine.execute("q", [Mock()], "standard")
        self.assertEqual(result["tokens"], 12)
        engine.env.review.run.assert_not_called()

    def test_review_usage_is_included(self):
        engine = TokenRAG.__new__(TokenRAG)
        engine.env = Mock()
        engine.env.generate.return_value = ("answer", {"prompt_tokens": 10, "completion_tokens": 2})
        engine.env.review.run.return_value = {"usage": {"prompt_tokens": 20, "completion_tokens": 3},
                                               "findings": []}
        result = engine.execute("q", [Mock()], "adversarial")
        self.assertEqual(result["tokens"], 35)


if __name__ == "__main__":
    unittest.main()
