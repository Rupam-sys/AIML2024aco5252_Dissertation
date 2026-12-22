"""Replay shared training outcomes and choose common reward weights on development data."""
import argparse
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from .collect import VARIANTS
from .policy import ThompsonPolicy, question_hash
from .reward import DEFAULT_WEIGHTS
from .runtime import settings

# Alpha is fixed to identify the reward scale. Selection uses a fixed objective.
GRID = [
    DEFAULT_WEIGHTS,
    {"alpha": 1., "beta": 0., "lambda": .05, "gamma": .2},
    {"alpha": 1., "beta": .6, "lambda": .05, "gamma": .2},
    {"alpha": 1., "beta": .3, "lambda": .15, "gamma": .2},
    {"alpha": 1., "beta": .3, "lambda": .01, "gamma": .2},
    {"alpha": 1., "beta": .3, "lambda": .05, "gamma": .5},
]


def reward(b, w):
    return (w["alpha"] * b["delta_f1"] + w["beta"] * (b["delta_evidence_recall"] or 0.)
            - w["lambda"] * b["cost_units"] - w["gamma"] * b["harm"])


def read_rows(path, count, labels):
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    if len(rows) != count:
        raise ValueError(f"{path}: expected {count} completed rows, found {len(rows)}")
    if len({r["question_hash"] for r in rows}) != count:
        raise ValueError(f"{path}: duplicate questions")
    expected = [question_hash(json.loads(line)["question"]) for line in labels.open(encoding="utf-8")]
    by_hash = {r["question_hash"]: r for r in rows}
    if len(expected) != count or set(expected) != set(by_hash):
        raise ValueError(f"{path}: outcomes do not match the split labels")
    return [by_hash[h] for h in expected]


def train(rows, variant, weights, seed):
    policy = ThompsonPolicy(seed=seed)
    for row in rows:
        x = np.array(row["features"][variant], dtype=float)
        action, _ = policy.select(x)
        policy.update(action, x, reward(row["outcomes"][action]["breakdown"], weights))
        policy.training_hashes.add(row["question_hash"])
    return policy


def score(policy, rows, variant, seed):
    # Reset sampling for comparable development runs. Never update on dev.
    policy.rng = np.random.default_rng(seed)
    totals = {"objective": 0., "final_f1": 0., "evidence_gain": 0., "cost_units": 0., "harm": 0.}
    for row in rows:
        x = np.array(row["features"][variant], dtype=float)
        action, _ = policy.select(x)
        b = row["outcomes"][action]["breakdown"]
        totals["objective"] += reward(b, DEFAULT_WEIGHTS)
        totals["final_f1"] += b["final_f1"]
        totals["evidence_gain"] += b["delta_evidence_recall"] or 0.
        totals["cost_units"] += b["cost_units"]
        totals["harm"] += b["harm"]
    return {k: v / len(rows) for k, v in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path("data/benchmarks/hotpotqa/policy_splits"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path, default=Path("configs/policy_collection.json"))
    args = parser.parse_args()
    train_count = json.loads((args.splits / "manifest.json").read_text())["train"]
    if train_count not in (500, 1000):
        raise ValueError("Unexpected training count in split manifest.")
    training = read_rows(args.train, train_count, args.splits / "train.jsonl")
    dev = read_rows(args.dev, 200, args.splits / "dev.jsonl")
    train_hashes = {r["question_hash"] for r in training}
    dev_hashes = {r["question_hash"] for r in dev}
    if train_hashes & dev_hashes:
        raise ValueError("Training and development overlap.")
    if args.output_dir.exists():
        parser.error("Choose a new output directory.")
    base = json.loads(args.config.read_text())
    expected = settings({**base, "adversarial_enabled": True, "verifier_enabled": True})
    if any(row["collection_settings"] != expected for row in training + dev):
        raise ValueError("Collected outcomes do not match the experiment settings.")
    results, policies = [], []
    for weights in GRID:
        scores, candidate_policies = {}, {}
        for variant in VARIANTS:
            policy = train(training, variant, weights, args.seed)
            scores[variant] = score(policy, dev, variant, args.seed + 1)
            policy.development_hashes = dev_hashes
            candidate_policies[variant] = policy
        policies.append(candidate_policies)
        results.append({"weights": weights, "scores": scores,
                        "mean_objective": sum(s["objective"] for s in scores.values()) / len(scores)})
    best_index = max(range(len(results)), key=lambda i: results[i]["mean_objective"])
    best_by_variant = {v: max(range(len(results)), key=lambda i: results[i]["scores"][v]["objective"])
                       for v in VARIANTS}
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent, prefix=".tuning-") as tmp:
        staging = Path(tmp) / "tuned"
        staging.mkdir()
        for i, weights in enumerate(GRID):
            candidate_dir = staging / "candidates" / f"weights_{i + 1:02d}"
            candidate_dir.mkdir(parents=True)
            for variant, (adversarial, verifier) in VARIANTS.items():
                relative = Path("candidates") / f"weights_{i + 1:02d}"
                config = {**base, "adversarial_enabled": adversarial,
                          "verifier_enabled": verifier, "reward_weights": weights, "seed": args.seed,
                          "policy_path": str(args.output_dir / relative / f"{variant}.policy.json")}
                policies[i][variant].save(candidate_dir / f"{variant}.policy.json", settings(config))
                (candidate_dir / f"{variant}.json").write_text(json.dumps(config, indent=2) + "\n")
        # Publish one policy per variant using common weights for the main comparison.
        for variant, (adversarial, verifier) in VARIANTS.items():
            config = {**base, "adversarial_enabled": adversarial, "verifier_enabled": verifier,
                      "reward_weights": GRID[best_index], "seed": args.seed,
                      "policy_path": str(args.output_dir / f"{variant}.policy.json")}
            policies[best_index][variant].save(staging / f"{variant}.policy.json", settings(config))
            (staging / f"{variant}.json").write_text(json.dumps(config, indent=2) + "\n")
        baseline_config = {k: base[k] for k in ("persist_dir", "mode", "top_k", "candidate_k",
                            "model", "ollama_url", "timeout") if k in base}
        crag_config = {**baseline_config, "crag": {"enabled": True, "low": 0.3, "high": 0.7,
                                                  "wikipedia": False}}
        (staging / "naive_rag.json").write_text(json.dumps(baseline_config, indent=2) + "\n")
        (staging / "crag.json").write_text(json.dumps(crag_config, indent=2) + "\n")
        systems = {"naive_rag": "rag_evaluation.adapters:chroma_ollama",
                   "crag": "rag_evaluation.adapters:crag_ollama",
                   **{v: "rag_bandit.adapter:create" for v in VARIANTS}}
        plan = {"labels": "data/benchmarks/hotpotqa/validation_gold.jsonl",
                "systems": [{"name": name, "adapter": adapter,
                             "config": str(args.output_dir / f"{name}.json")}
                            for name, adapter in systems.items()]}
        (staging / "comparison_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        report = {"seed": args.seed, "training_questions": len(training), "development_questions": len(dev),
                  "selection": "Mean dev objective across variants with fixed default weights",
                  "objective_weights": DEFAULT_WEIGHTS, "selected_weights": GRID[best_index],
                  "best_common_candidate": best_index + 1,
                  "best_candidate_by_variant": {v: i + 1 for v, i in best_by_variant.items()},
                  "results": results}
        (staging / "tuning.json").write_text(json.dumps(report, indent=2) + "\n")
        staging.rename(args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
