"""Label-dependent reward calculation for training and offline evaluation."""

import math

from rag_evaluation.metrics import answer_scores, supporting_fact_recall

DEFAULT_WEIGHTS = {"alpha": 1.0, "beta": 0.3, "lambda": 0.05, "gamma": 0.2}


def reward_weights(config):
    if "cost_weight" in config:
        raise ValueError("Replace cost_weight with reward_weights.lambda.")
    supplied = config.get("reward_weights", {})
    if not isinstance(supplied, dict) or set(supplied) - set(DEFAULT_WEIGHTS):
        raise ValueError("Invalid reward_weights.")
    weights = {**DEFAULT_WEIGHTS, **supplied}
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) or v < 0 for v in weights.values()):
        raise ValueError("Reward weights must be finite nonnegative numbers.")
    return weights


def calculate_reward(initial_answer, final_answer, initial_passages, final_passages,
                     label, action, cost_units, weights):
    """Score an observed action using gold labels after the decision."""
    initial_exact, initial_f1 = answer_scores(initial_answer, label["answer"])
    final_exact, final_f1 = answer_scores(final_answer, label["answer"])
    facts = label["supporting_facts"]
    initial_e, _, _ = supporting_fact_recall(initial_passages, facts)
    final_e, _, _ = supporting_fact_recall(final_passages, facts)
    delta_f1 = final_f1 - initial_f1
    # Missing valid annotations contribute no evidence term.
    delta_e = final_e - initial_e if initial_e is not None and final_e is not None else None
    harm = int(action != "accept" and initial_exact == 1 and final_exact == 0)
    answer_term = weights["alpha"] * delta_f1
    evidence_term = weights["beta"] * (delta_e if delta_e is not None else 0)
    cost_penalty = weights["lambda"] * cost_units
    harm_penalty = weights["gamma"] * harm
    return {"reward": answer_term + evidence_term - cost_penalty - harm_penalty,
            "initial_f1": initial_f1, "final_f1": final_f1, "delta_f1": delta_f1,
            "initial_evidence_recall": initial_e, "final_evidence_recall": final_e,
            "delta_evidence_recall": delta_e, "harm": harm, "cost_units": cost_units,
            "answer_term": answer_term, "evidence_term": evidence_term,
            "cost_penalty": cost_penalty, "harm_penalty": harm_penalty}
