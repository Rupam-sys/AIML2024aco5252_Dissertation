"""Train a contextual Thompson policy on a separate labelled question set."""

import argparse
import json
from itertools import islice
from pathlib import Path

from .policy import ThompsonPolicy, context_features, question_hash
from .reward import calculate_reward
from .runtime import ACTION_COST, open_environment, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.offset < 0 or args.limit < 1 or args.policy.exists() or args.log.exists():
        parser.error("Use a positive limit and new policy and log paths.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    env = open_environment(config)
    policy = ThompsonPolicy(seed=args.seed)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.labels.open(encoding="utf-8") as labels, args.log.open("x", encoding="utf-8") as log:
        for line in islice(labels, args.offset, args.offset + args.limit):
            row = json.loads(line)
            question = row["question"]
            digest = question_hash(question)
            if digest in policy.training_hashes:
                continue
            state = env.prepare(question)
            x = context_features(question, state.answer, state.hits, state.review)
            action, scores = policy.select(x)
            outcome = env.act(state, action)
            breakdown = calculate_reward(
                state.answer, outcome["answer"],
                [{"metadata": h.metadata} for h in state.hits],
                [{"metadata": h.metadata} for h in outcome["hits"]],
                row, action, ACTION_COST[action], settings(config)["reward_weights"])
            reward = breakdown["reward"]
            policy.update(action, x, reward)
            policy.training_hashes.add(digest)
            log.write(json.dumps({"id": row["id"], "question_hash": digest, "action": action,
                                  "sampled_scores": scores, "reward_breakdown": breakdown,
                                  "reward": reward, "features": x.tolist()}) + "\n")
            log.flush()
            print(f"Trained on {len(policy.training_hashes)} questions", flush=True)
    if not policy.training_hashes:
        raise SystemExit("No training questions were processed.")
    policy.save(args.policy, settings(config))
    print(f"Saved policy to {args.policy}")


if __name__ == "__main__":
    main()
