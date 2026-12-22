import unittest

from rag_bandit.policy import ThompsonPolicy
from rag_bandit.reward import DEFAULT_WEIGHTS, calculate_reward
from rag_bandit.tune import reward, score, train
from rag_bandit.collect import VARIANTS


def example(i):
    breakdown = {"delta_f1": .5, "delta_evidence_recall": .25, "cost_units": 1,
                 "harm": 0, "final_f1": .75}
    return {"question_hash": str(i), "features": {v: [1.] + [0.] * 12 for v in VARIANTS},
            "outcomes": {a: {"breakdown": breakdown} for a in
                         ("accept", "retrieve_more", "reformulate", "regenerate")}}


class BanditTuningTests(unittest.TestCase):
    def test_reward_matches_breakdown(self):
        label = {"answer": "Paris", "supporting_facts": []}
        b = calculate_reward("London", "Paris", [], [], label, "regenerate", 1, DEFAULT_WEIGHTS)
        self.assertAlmostEqual(reward(b, DEFAULT_WEIGHTS), b["reward"])

    def test_development_scoring_does_not_update_policy(self):
        rows = [example(i) for i in range(5)]
        policy = train(rows[:3], "bandit_full", DEFAULT_WEIGHTS, 42)
        counts = dict(policy.counts)
        score(policy, rows[3:], "bandit_full", 43)
        self.assertEqual(policy.counts, counts)
        self.assertEqual(policy.training_hashes, {"0", "1", "2"})
        self.assertEqual(sum(counts.values()), 3)

    def test_policy_roundtrip_keeps_development_exclusions(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            policy = ThompsonPolicy()
            policy.development_hashes = {"dev"}
            path = Path(d) / "policy.json"
            policy.save(path, {})
            loaded, _ = ThompsonPolicy.load(path)
            self.assertEqual(loaded.development_hashes, {"dev"})


if __name__ == "__main__":
    unittest.main()
