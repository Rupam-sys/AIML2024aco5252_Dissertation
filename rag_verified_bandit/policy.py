"""Linear Thompson routing with an optional verifier-derived training reward."""
import numpy as np

from rag_token_bandit.policy import RoutePolicy


class VerifiedRoutePolicy(RoutePolicy):
    def __init__(self, cost_weight, verifier_weight=0., **kwargs):
        super().__init__(cost_weight, **kwargs)
        self.verifier_weight = verifier_weight
        self.verifier_signal_updates = 0
        self.missing_verifier_signals = 0

    def fit(self, rows):
        for row in rows:
            x = np.array(row["features"])
            route, _ = self.select(x)
            base, o = row["routes"]["standard"], row["routes"][route]
            de = (o["recall"] - base["recall"]) if o["recall"] is not None and base["recall"] is not None else 0.
            harm = float(base["em"] == 1 and o["em"] == 0)
            gain = o.get("verifier_gain") if route == "adversarial" else None
            if route == "adversarial":
                if gain is None:
                    # An unavailable or invalid verifier result contributes zero.
                    self.missing_verifier_signals += 1
                else:
                    self.verifier_signal_updates += 1
            reward = (o["f1"] - base["f1"] + self.evidence_weight * de
                      - self.cost_weight * (o["tokens"] - base["tokens"]) / 1000
                      - self.harm_weight * harm
                      + self.verifier_weight * (gain if gain is not None else 0.))
            self.precision[route] += np.outer(x, x)
            self.reward_sum[route] += reward * x
            self.counts[route] += 1
            self.excluded.add(row["question_hash"])
            self.count += 1
        return self
