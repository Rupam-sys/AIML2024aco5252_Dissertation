"""Collect shared action outcomes for reproducible bandit training and tuning."""
import argparse
import json
import time
from pathlib import Path

from .policy import context_features, question_hash
from .reward import DEFAULT_WEIGHTS, calculate_reward
from .runtime import ACTION_COST, open_environment

VARIANTS = {
    "bandit_only": (False, False),
    "bandit_adversarial": (True, False),
    "bandit_full": (True, True),
}


def collect(env, label):
    # Actions do not use review output. Share generations across configurations.
    state = env.prepare(label["question"])
    review = state.review
    empty = {"findings": [], "verdict": None, "confirmed_issue_count": 0}
    adversarial = {"findings": review["findings"], "verdict": None, "confirmed_issue_count": 0}
    reviews = {"bandit_only": empty, "bandit_adversarial": adversarial, "bandit_full": review}
    features = {name: context_features(label["question"], state.answer, state.hits, r).tolist()
                for name, r in reviews.items()}
    initial = [{"metadata": h.metadata} for h in state.hits]
    outcomes = {}
    for action, cost in ACTION_COST.items():
        result = env.act(state, action)
        passages = [{"metadata": h.metadata} for h in result["hits"]]
        breakdown = calculate_reward(state.answer, result["answer"], initial, passages,
                                     label, action, cost, DEFAULT_WEIGHTS)
        outcomes[action] = {"answer": result["answer"], "breakdown": breakdown,
                            "seconds": result["seconds"]}
    return {"id": label["id"], "question_hash": question_hash(label["question"]),
            "collection_settings": env.config, "initial_answer": state.answer, "features": features, "review": review,
            "outcomes": outcomes, "retrieval_seconds": state.retrieval_seconds,
            "generation_seconds": state.generation_seconds, "usage": state.usage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/policy_collection.json"))
    parser.add_argument("--limit", type=int, default=0, help="Maximum new questions, 0 means all")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config.update(adversarial_enabled=True, verifier_enabled=True)
    labels = [json.loads(line) for line in args.labels.open(encoding="utf-8")]
    expected = {r["id"]: question_hash(r["question"]) for r in labels}
    if len(expected) != len(labels) or len(set(expected.values())) != len(labels):
        parser.error("Duplicate labels.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        with args.output.open(encoding="utf-8") as saved:
            for line in saved:
                row = json.loads(line)
                if expected.get(row["id"]) != row["question_hash"] or row["id"] in done:
                    raise ValueError("Existing output does not match labels.")
                done.add(row["id"])
    env = open_environment(config)
    if args.output.exists():
        with args.output.open(encoding="utf-8") as saved:
            for line in saved:
                if json.loads(line)["collection_settings"] != env.config:
                    raise ValueError("Collection settings differ from saved outcomes.")
    count = 0
    with args.output.open("a", encoding="utf-8") as out:
        for label in labels:
            if label["id"] in done:
                continue
            row = None
            exc_message = ""
            for attempt in range(3):
                try:
                    row = collect(env, label)
                    break
                except (RuntimeError, ValueError, TimeoutError) as exc:
                    exc_message = str(exc)
                    if "Could not connect to Ollama" in str(exc):
                        raise
                    print(f"Retry {label['id']}: {exc}", flush=True)
                    if attempt < 2:
                        time.sleep(2 ** attempt)
            if row is None:
                error_path = args.output.with_suffix(".errors.jsonl")
                with error_path.open("a", encoding="utf-8") as errors:
                    errors.write(json.dumps({"id": label["id"], "error": str(exc_message)}) + "\n")
                continue
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            count += 1
            print(f"{len(done) + count}/{len(labels)} {label['id']}", flush=True)
            if args.limit and count >= args.limit:
                break
    if len(done) + count < len(labels) and not args.limit:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
