"""A linear contextual policy trained from full-information route outcomes."""
import json
from pathlib import Path

import numpy as np

ROUTES = ("short", "standard", "adversarial")
FEATURES = ("bias", "question_length", "question_overlap_top1", "question_overlap_max",
            "distance_top1", "distance_gap", "distance_spread", "distinct_titles",
            "question_conjunction", "hit_count")


def features(question, hits):
    words = set(question.casefold().split())
    overlap = [len(words & set(h.text.casefold().split())) / max(1, len(words)) for h in hits]
    distances = [h.cosine_distance for h in hits if h.cosine_distance is not None]
    first = distances[0] if distances else 2.
    last = distances[-1] if distances else first
    titles = {h.metadata.get("article_title") for h in hits if h.metadata.get("article_title")}
    return np.array([1., min(len(question.split()) / 40, 1),
                     overlap[0] if overlap else 0., max(overlap, default=0.),
                     np.clip(first / 2, 0, 1),
                     np.clip((distances[1] - first) if len(distances) > 1 else 0., 0, 1),
                     np.clip(last - first, 0, 1), min(len(titles)/5, 1),
                     float(bool(words & {"and", "or", "both", "same", "first", "more"})),
                     min(len(hits)/5, 1)], dtype=float)


class RoutePolicy:
    """Disjoint linear contextual Thompson sampling with a known zero-gain baseline."""
    def __init__(self, cost_weight, evidence_weight=.2, harm_weight=.2, margin=0., seed=42, noise=.15, allowed=ROUTES):
        self.cost_weight, self.evidence_weight, self.harm_weight = cost_weight, evidence_weight, harm_weight
        self.margin, self.seed, self.noise = margin, seed, noise
        self.allowed = tuple(allowed)
        if "standard" not in self.allowed or not set(self.allowed) <= set(ROUTES):
            raise ValueError("Invalid allowed routes")
        self.rng = np.random.default_rng(seed)
        self.precision = {r: np.eye(len(FEATURES)) for r in ROUTES}
        self.reward_sum = {r: np.zeros(len(FEATURES)) for r in ROUTES}
        self.counts = {r: 0 for r in ROUTES}
        self.count = 0
        self.excluded = set()

    def fit(self, rows):
        # Simulate bandit feedback using the recorded outcome of the sampled route.
        for row in rows:
            x = np.array(row["features"])
            route, _ = self.select(x)
            base, o = row["routes"]["standard"], row["routes"][route]
            de = (o["recall"] - base["recall"]) if o["recall"] is not None and base["recall"] is not None else 0.
            harm = float(base["em"] == 1 and o["em"] == 0)
            reward = (o["f1"] - base["f1"] + self.evidence_weight * de
                      - self.cost_weight * (o["tokens"] - base["tokens"]) / 1000
                      - self.harm_weight * harm)
            self.precision[route] += np.outer(x, x)
            self.reward_sum[route] += reward * x
            self.counts[route] += 1
            self.excluded.add(row["question_hash"])
            self.count += 1
        return self

    def select(self, x):
        scores = {"standard": 0.}
        for route in self.allowed:
            if route == "standard":
                continue
            matrix = self.precision[route]
            mean = np.linalg.solve(matrix, self.reward_sum[route])
            chol = np.linalg.cholesky(matrix)
            sample = mean + self.noise * np.linalg.solve(chol.T, self.rng.normal(size=len(FEATURES)))
            scores[route] = float(x @ sample)
        best = max(("standard", *[r for r in self.allowed if r != "standard"]), key=lambda r: scores[r])
        return (best if scores[best] > self.margin else "standard"), scores

    def save(self, path, config):
        data = {"version": 3, "features": FEATURES, "routes": ROUTES, "allowed": self.allowed, "config": config,
                "cost_weight": self.cost_weight, "evidence_weight": self.evidence_weight,
                "harm_weight": self.harm_weight, "margin": self.margin, "seed": self.seed,
                "noise": self.noise, "count": self.count, "counts": self.counts,
                "excluded": sorted(self.excluded),
                "precision": {r: self.precision[r].tolist() for r in ROUTES},
                "reward_sum": {r: self.reward_sum[r].tolist() for r in ROUTES}}
        with Path(path).open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data["version"] != 3 or data["features"] != list(FEATURES) or data["routes"] != list(ROUTES):
            raise ValueError("Incompatible route policy")
        p = cls(data["cost_weight"], data["evidence_weight"], data["harm_weight"],
                data["margin"], data["seed"], data["noise"], data["allowed"])
        p.count, p.counts, p.excluded = data["count"], data["counts"], set(data["excluded"])
        for r in ROUTES:
            p.precision[r] = np.array(data["precision"][r])
            p.reward_sum[r] = np.array(data["reward_sum"][r])
        return p, data["config"]
