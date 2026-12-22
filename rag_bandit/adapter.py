"""Frozen-policy evaluation adapter for the three bandit ablations."""

from dataclasses import asdict

from .policy import ThompsonPolicy, context_features, question_hash
from .runtime import ACTION_COST, combine_usage, open_environment, settings


def create(config):
    policy, trained_settings = ThompsonPolicy.load(config["policy_path"], seed=config.get("seed", 42))
    if trained_settings != settings(config):
        raise ValueError("Policy settings differ from evaluation settings. Train a matching policy.")
    environment = open_environment(config)

    def run(question):
        if question_hash(question) in policy.training_hashes | policy.development_hashes:
            raise ValueError("Evaluation question overlaps policy training or development data.")
        state = environment.prepare(question)
        x = context_features(question, state.answer, state.hits, state.review)
        action, scores = policy.select(x)
        result = environment.act(state, action)
        usage = combine_usage(state.usage, result["usage"])
        p, c = usage["prompt_tokens"], usage["completion_tokens"]
        trace = {"policy": "linear_thompson", "action": action, "sampled_scores": scores,
                 "features": x.tolist(), "initial_answer": state.answer,
                 "initial_chunk_ids": [h.chunk_id for h in state.hits],
                 "initial_passages": [{"metadata": h.metadata} for h in state.hits],
                 "reward_weights": settings(config)["reward_weights"],
                 "action_seconds": result["seconds"], "cost_units": ACTION_COST[action]}
        return {"answer": result["answer"], "retrieved_passages": [asdict(h) for h in result["hits"]],
                "retrieval_seconds": state.retrieval_seconds, "generation_seconds": state.generation_seconds,
                "verification": state.review, "verification_seconds": state.review["seconds"],
                "correction": trace, "prompt_tokens": p, "completion_tokens": c,
                "total_tokens": p + c if p is not None and c is not None else None}

    return run
