"""Train and tune verifier-guided Thompson routing and its no-verifier ablations."""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from rag_bandit.policy import question_hash
from rag_token_bandit import study as ablation
from rag_token_bandit.policy import RoutePolicy
from rag_token_bandit.runtime import TokenRAG
from .policy import VerifiedRoutePolicy
from .runtime import VerifiedRAG

ROOT = Path("output/verifier_guided_policy_study")
VARIANTS = {
    "only_bandit": ("short", "standard"),
    "adversarial_bandit": ("short", "standard", "adversarial"),
    "full_verifier_bandit": ("short", "standard", "adversarial"),
}
COST_WEIGHTS = (0., .05, .15, .3, .6, 1., 2.)
VERIFIER_WEIGHTS = (0., .1, .25, .5, 1.)
MARGINS = (0., .02, .05, .1, 1e6)


def log(message):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), message, flush=True)


def read(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_manifest(train, dev, config):
    manifest = {"config": config, "train": [question_hash(r["question"]) for r in train],
                "dev": [question_hash(r["question"]) for r in dev],
                "variants": VARIANTS, "cost_weights": COST_WEIGHTS,
                "verifier_weights": VERIFIER_WEIGHTS, "margins": MARGINS,
                "verifier_reward": "post-revision evidence-support change, when both verifier calls are valid"}
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Study manifest changed. Use a new output directory.")
    if not path.exists():
        path.write_text(json.dumps(manifest, indent=2) + "\n")


def collect_verified(engine, labels, split):
    path = ROOT / f"{split}_verified.jsonl"
    saved = read(path)
    expected = {r["id"]: question_hash(r["question"]) for r in labels}
    done = {r["id"] for r in saved}
    if len(done) != len(saved) or any(expected.get(r["id"]) != r["question_hash"] for r in saved):
        raise ValueError("Invalid verifier checkpoint.")
    # Outcomes for the no-verifier routes were produced by the shared ablation run.
    base_rows = {r["id"]: r for r in read(ablation.ROOT / f"{split}_routes.jsonl")}
    if set(base_rows) != set(expected):
        raise ValueError("Complete the shared ablation route collection first.")
    with path.open("a", encoding="utf-8") as out:
        for label in labels:
            if label["id"] in done:
                continue
            old = base_rows[label["id"]]
            if old["question_hash"] != expected[label["id"]]:
                raise ValueError("Ablation question hash mismatch.")
            hits, features = engine.retrieve(label["question"])
            standard = old["routes"]["standard"]
            verified = engine.execute_verified(label["question"], hits, standard)
            verified_outcome = ablation.outcome(verified, label)
            verified_outcome["verifier_gain"] = verified["verifier_gain"]
            verified_outcome["verification"] = verified["verification"]
            old["routes"]["adversarial_unverified"] = old["routes"]["adversarial"]
            old["routes"]["adversarial"] = verified_outcome
            row = {"id": label["id"], "question_hash": expected[label["id"]],
                   "features": features.tolist(), "routes": old["routes"],
                   "verifier_gain": verified["verifier_gain"],
                   "verification": verified["verification"]}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            done.add(label["id"])
            log(f"{split} verifier outcomes {len(done)}/{len(labels)}")


def selected_metrics(policy, rows):
    policy.rng = np.random.default_rng(policy.seed + 1)
    chosen = [(policy.select(np.array(row["features"]))[0], row) for row in rows]
    values = [row["routes"][route] for route, row in chosen]
    recalls = [item["recall"] for item in values if item["recall"] is not None]
    gains = [item["verifier_gain"] for item in values
             if item.get("verifier_gain") is not None]
    return {"f1": float(np.mean([item["f1"] for item in values])),
            "recall": float(np.mean(recalls)) if recalls else None,
            "tokens": float(np.mean([item["tokens"] for item in values])),
            "actions": dict(Counter(route for route, _ in chosen)),
            "verifier_gain": float(np.mean(gains)) if gains else None,
            "valid_verifier_signals": len(gains)}


def tune(train_labels, dev_labels, config):
    train = read(ROOT / "train_verified.jsonl")
    dev = read(ROOT / "dev_verified.jsonl")
    for rows, labels in ((train, train_labels), (dev, dev_labels)):
        if len(rows) != len(labels) or {row["question_hash"] for row in rows} != {
                question_hash(label["question"]) for label in labels}:
            raise ValueError("Incomplete or overlapping verified route data.")
    baseline = {"f1": float(np.mean([r["routes"]["standard"]["f1"] for r in dev])),
                "tokens": float(np.mean([r["routes"]["standard"]["tokens"] for r in dev]))}
    baseline_recall = [r["routes"]["standard"]["recall"] for r in dev
                       if r["routes"]["standard"]["recall"] is not None]
    baseline["recall"] = float(np.mean(baseline_recall)) if baseline_recall else None
    report = {"baseline": baseline, "variants": {}}
    for name, allowed in VARIANTS.items():
        # Keep the adversarial ablation's reward and answer free of verifier calls.
        # Only the full method reads the verified route and its verifier reward.
        if name == "adversarial_bandit":
            train_rows = [{**r, "routes": {**r["routes"],
                          "adversarial": r["routes"]["adversarial_unverified"]}} for r in train]
            dev_rows = [{**r, "routes": {**r["routes"],
                        "adversarial": r["routes"]["adversarial_unverified"]}} for r in dev]
        else:
            train_rows, dev_rows = train, dev
        candidates = []
        verifier_grid = VERIFIER_WEIGHTS if name == "full_verifier_bandit" else (0.,)
        for cost_weight in COST_WEIGHTS:
            for verifier_weight in verifier_grid:
                for margin in MARGINS:
                    if name == "full_verifier_bandit":
                        policy = VerifiedRoutePolicy(cost_weight, verifier_weight=verifier_weight,
                            margin=margin, allowed=allowed).fit(train_rows)
                    else:
                        policy = RoutePolicy(cost_weight, margin=margin, allowed=allowed).fit(train_rows)
                    metrics = selected_metrics(policy, dev_rows)
                    feasible = metrics["f1"] >= baseline["f1"] - .01 and (
                        baseline["recall"] is None or metrics["recall"] is not None and
                        metrics["recall"] >= baseline["recall"] - .02)
                    candidates.append((policy, {"cost_weight": cost_weight,
                        "verifier_weight": verifier_weight, "margin": margin,
                        "metrics": metrics, "feasible": feasible}))
        eligible = [i for i, (_, item) in enumerate(candidates) if item["feasible"]]
        best = min(eligible, key=lambda i: (candidates[i][1]["metrics"]["tokens"],
                     -candidates[i][1]["metrics"]["f1"])) if eligible else min(
                     range(len(candidates)), key=lambda i: (-candidates[i][1]["metrics"]["f1"],
                     candidates[i][1]["metrics"]["tokens"]))
        policy, selected = candidates[best]
        policy.excluded.update(r["question_hash"] for r in dev)
        policy_config = {**config, "policy_variant": name,
                         "verifier_weight": selected["verifier_weight"]}
        policy.save(ROOT / f"{name}.policy.json", policy_config)
        signals = ({"valid_updates": policy.verifier_signal_updates,
                    "missing_updates": policy.missing_verifier_signals}
                   if isinstance(policy, VerifiedRoutePolicy) else None)
        report["variants"][name] = {"selected": selected,
                                    "candidate_count": len(candidates),
                                    "verifier_training_updates": signals}
    (ROOT / "tuning.json").write_text(json.dumps(report, indent=2) + "\n")
    log("Trained and tuned all three policies")


def run():
    # Continue the original shared routes from their checkpoint first.
    train, dev, _, config = ablation.initialize()
    write_manifest(train, dev, config)
    base_engine = TokenRAG(config)
    ablation.collect(base_engine, train, "train")
    ablation.collect(base_engine, dev, "dev")
    verified_engine = VerifiedRAG(config)
    collect_verified(verified_engine, train, "train")
    collect_verified(verified_engine, dev, "dev")
    tune(train, dev, config)


if __name__ == "__main__":
    run()
