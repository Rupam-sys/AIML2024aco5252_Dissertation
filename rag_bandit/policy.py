"""Disjoint linear Gaussian Thompson sampling with a ridge prior."""

import hashlib
import json
from pathlib import Path

import numpy as np

ACTIONS = ("accept", "retrieve_more", "reformulate", "regenerate")
FEATURES = ("bias", "question_length", "evidence_count", "max_word_overlap",
            "answer_length", "noanswer", "finding_count", "contradiction_count",
            "missing_count", "supported", "contradicted", "insufficient_or_uncertain",
            "confirmed_count")
VERSION = 2


def question_hash(question):
    return hashlib.sha256(" ".join(question.casefold().split()).encode("utf-8")).hexdigest()


def context_features(question, answer, hits, review):
    q = set(question.casefold().split())
    overlap = max((len(q & set(h.text.casefold().split())) / max(len(q), 1) for h in hits), default=0)
    findings = review["findings"]
    verdict = review["verdict"]
    status = verdict["status"] if verdict else None
    return np.array([
        1, min(len(question.split()) / 40, 1), min(len(hits) / 10, 1), overlap,
        min(len(answer.split()) / 30, 1), float(answer.strip().casefold() == "noanswer"),
        min(len(findings) / 8, 1),
        sum(f["issue"] == "contradiction" for f in findings) / 8,
        sum(f["issue"] == "missing_evidence" for f in findings) / 8,
        float(status == "supported"), float(status == "contradicted"),
        float(status in ("insufficient", "uncertain")), review["confirmed_issue_count"] / 8,
    ], dtype=float)


class ThompsonPolicy:
    """Maintain per-action precision matrices and reward sufficient statistics."""

    def __init__(self, seed=42, prior=1.0, noise=0.5):
        if prior <= 0 or noise <= 0:
            raise ValueError("prior and noise must be positive")
        self.prior, self.noise = prior, noise
        self.rng = np.random.default_rng(seed)
        d = len(FEATURES)
        self.precision = {a: np.eye(d) * prior for a in ACTIONS}
        self.reward_sum = {a: np.zeros(d) for a in ACTIONS}
        self.counts = {a: 0 for a in ACTIONS}
        self.training_hashes = set()
        self.development_hashes = set()

    def select(self, x):
        scores = {}
        for action in ACTIONS:
            matrix = self.precision[action]
            mean = np.linalg.solve(matrix, self.reward_sum[action])
            chol = np.linalg.cholesky(matrix)
            sample = mean + self.noise * np.linalg.solve(chol.T, self.rng.normal(size=len(FEATURES)))
            scores[action] = float(x @ sample)
        return max(scores, key=scores.get), scores

    def update(self, action, x, reward):
        if not np.isfinite(reward):
            raise ValueError("Reward must be finite")
        self.precision[action] += np.outer(x, x)
        self.reward_sum[action] += reward * x
        self.counts[action] += 1

    def save(self, path, settings):
        data = {"version": VERSION, "features": FEATURES, "actions": ACTIONS,
                "prior": self.prior, "noise": self.noise, "settings": settings,
                "precision": {a: v.tolist() for a, v in self.precision.items()},
                "reward_sum": {a: v.tolist() for a, v in self.reward_sum.items()},
                "counts": self.counts, "training_hashes": sorted(self.training_hashes),
                "development_hashes": sorted(self.development_hashes)}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as out:
            json.dump(data, out, indent=2)

    @classmethod
    def load(cls, path, seed=42):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["version"] != VERSION or data["features"] != list(FEATURES) or data["actions"] != list(ACTIONS):
            raise ValueError("Incompatible policy format")
        policy = cls(seed, data["prior"], data["noise"])
        for action in ACTIONS:
            policy.precision[action] = np.array(data["precision"][action], dtype=float)
            policy.reward_sum[action] = np.array(data["reward_sum"][action], dtype=float)
            if (policy.precision[action].shape != (len(FEATURES), len(FEATURES))
                    or policy.reward_sum[action].shape != (len(FEATURES),)):
                raise ValueError("Invalid policy dimensions")
            policy.counts[action] = int(data["counts"][action])
        policy.training_hashes = set(data["training_hashes"])
        policy.development_hashes = set(data.get("development_hashes", []))
        return policy, data["settings"]
