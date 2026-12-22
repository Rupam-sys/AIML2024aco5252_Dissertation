"""Train, tune and evaluate a pre-generation token-aware contextual policy."""
import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from itertools import islice
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from rag_bandit.policy import question_hash
from rag_evaluation.metrics import answer_scores, supporting_fact_recall
from rag_evaluation.run import evaluate
from .policy import ROUTES, RoutePolicy
from .runtime import TokenRAG, token_count

ROOT = Path("output/token_ablation_study")
CACHE = Path("output/token_bandit_study/train_routes.jsonl")
VARIANTS = {"bandit_only": ("short", "standard"),
            "bandit_adversarial": ("short", "standard", "adversarial")}
CONFIG = Path("configs/token_bandit.json")
SPLITS = Path("data/benchmarks/hotpotqa/policy_splits")
GOLD = Path("data/benchmarks/hotpotqa/validation_gold.jsonl")
WEIGHTS = (0., .05, .15, .3, .6, 1., 2.)
MARGINS = (0., .02, .05, .1, 1e6)
F1_TOLERANCE = .01
RECALL_TOLERANCE = .02


def read(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def log(message):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), message, flush=True)


def append(out, row):
    out.write(json.dumps(row, ensure_ascii=False) + "\n")
    out.flush()


def initialize():
    train, dev = read(SPLITS / "train.jsonl"), read(SPLITS / "dev.jsonl")
    with GOLD.open(encoding="utf-8") as f:
        test = [json.loads(l) for l in islice(f, 250, 400)]
    groups = [{question_hash(r["question"]) for r in rows} for rows in (train, dev, test)]
    if list(map(len, (train, dev, test))) != [500, 200, 150] or any(
            groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("Invalid or overlapping study splits.")
    config = json.loads(CONFIG.read_text())
    manifest = {"config": config, "train": [question_hash(r["question"]) for r in train],
                "dev": [question_hash(r["question"]) for r in dev],
                "test": [question_hash(r["question"]) for r in test],
                "test_source": str(GOLD), "test_offset": 250, "test_count": 150,
                "weights": WEIGHTS, "margins": MARGINS, "variants": VARIANTS, "f1_tolerance": F1_TOLERANCE, "recall_tolerance": RECALL_TOLERANCE}
    manifest = json.loads(json.dumps(manifest))
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Study inputs changed. Use a new output directory.")
    if not path.exists():
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    return train, dev, test, config


def outcome(result, label):
    passages = [{"metadata": h.metadata} for h in result["hits"]]
    em, f1 = answer_scores(result["answer"], label["answer"])
    recall, _, _ = supporting_fact_recall(passages, label["supporting_facts"])
    return {"answer": result["answer"], "em": em, "f1": f1, "recall": recall,
            "tokens": result["tokens"]}


def collect(engine, labels, split):
    path = ROOT / f"{split}_routes.jsonl"
    saved = read(path)
    expected = {r["id"]: question_hash(r["question"]) for r in labels}
    done = {r["id"] for r in saved}
    if len(done) != len(saved) or any(expected.get(r["id"]) != r["question_hash"] for r in saved):
        raise ValueError("Invalid route checkpoint.")
    cache = {r["id"]: r for r in read(CACHE)} if split == "train" else {}
    with path.open("a", encoding="utf-8") as out:
        for label in labels:
            if label["id"] in done:
                continue
            hits, x = engine.retrieve(label["question"])
            old = cache.get(label["id"])
            if old and old["question_hash"] == expected[label["id"]]:
                short, standard = old["routes"]["short"], old["routes"]["standard"]
            else:
                short = outcome(engine.execute(label["question"], hits, "short"), label)
                standard = outcome(engine.execute(label["question"], hits, "standard"), label)
            adversarial = engine.execute(label["question"], hits, "adversarial", standard=standard)
            review = adversarial["review"]
            routes = {"short": short, "standard": standard, "adversarial": outcome(adversarial, label)}
            append(out, {"id": label["id"], "question_hash": expected[label["id"]],
                         "features": x.tolist(), "routes": routes,
                         "review_findings": len(review["findings"]), "review_errors": review.get("errors", [])})
            done.add(label["id"])
            log(f"{split} routes {len(done)}/{len(labels)}")


def summarize_policy(policy, rows):
    policy.rng = np.random.default_rng(policy.seed + 1)
    chosen = [(policy.select(np.array(r["features"]))[0], r) for r in rows]
    vals = [r["routes"][a] for a, r in chosen]
    recall = [v["recall"] for v in vals if v["recall"] is not None]
    return {"f1": float(np.mean([v["f1"] for v in vals])),
            "recall": float(np.mean(recall)) if recall else None,
            "tokens": float(np.mean([v["tokens"] for v in vals])),
            "actions": dict(Counter(a for a, _ in chosen))}


def tune(train_labels, dev_labels, config):
    train, dev = read(ROOT / "train_routes.jsonl"), read(ROOT / "dev_routes.jsonl")
    for rows, labels in ((train, train_labels), (dev, dev_labels)):
        if len(rows) != len(labels) or {r["question_hash"] for r in rows} != {
                question_hash(r["question"]) for r in labels}:
            raise ValueError("Incomplete route data.")
    def ordered(rows, labels):
        index = {r["id"]: r for r in rows}
        return [index[r["id"]] for r in labels]
    train, dev = ordered(train, train_labels), ordered(dev, dev_labels)
    baseline = {"f1": float(np.mean([r["routes"]["standard"]["f1"] for r in dev])),
                "tokens": float(np.mean([r["routes"]["standard"]["tokens"] for r in dev]))}
    recalls = [r["routes"]["standard"]["recall"] for r in dev if r["routes"]["standard"]["recall"] is not None]
    baseline["recall"] = float(np.mean(recalls)) if recalls else None
    report = {"baseline": baseline, "variants": {}}
    selected = {}
    for name, allowed in VARIANTS.items():
        candidates = []
        for weight in WEIGHTS:
            for margin in MARGINS:
                p = RoutePolicy(weight, margin=margin, allowed=allowed).fit(train)
                stats = summarize_policy(p, dev)
                feasible = stats["f1"] >= baseline["f1"] - F1_TOLERANCE and (
                    baseline["recall"] is None or stats["recall"] is not None and
                    stats["recall"] >= baseline["recall"] - RECALL_TOLERANCE)
                candidates.append((p, {"weight": weight, "margin": margin,
                                       "metrics": stats, "feasible": feasible}))
        eligible = [i for i, (_, c) in enumerate(candidates) if c["feasible"]]
        best = min(eligible, key=lambda i: (candidates[i][1]["metrics"]["tokens"],
                                            -candidates[i][1]["metrics"]["f1"]))
        policy = candidates[best][0]
        policy.excluded.update(r["question_hash"] for r in dev)
        selected[name] = policy
        report["variants"][name] = {"selected": candidates[best][1], "candidates": [c for _, c in candidates]}
    for name, policy in selected.items():
        path = ROOT / f"{name}.policy.json"
        if path.exists():
            path.unlink()  # Only incomplete, unpublished tuning artifacts are replaced on resume.
        policy.save(path, config)
    (ROOT / "tuning.json").write_text(json.dumps(report, indent=2) + "\n")
    log("Tuned both ablations")


def evaluate_test(engine, labels, config):
    systems = {"naive_rag": engine.system()}
    for name, allowed in VARIANTS.items():
        policy, saved_config = RoutePolicy.load(ROOT / f"{name}.policy.json")
        if saved_config != config or policy.allowed != allowed or any(
                question_hash(r["question"]) in policy.excluded for r in labels):
            raise ValueError("Policy configuration mismatch or held-out overlap.")
        systems[name] = engine.system(policy)
    folder = ROOT / "generation"
    folder.mkdir(exist_ok=True)
    for name, system in systems.items():
        path = folder / f"{name}.jsonl"
        saved = read(path)
        done = {r["id"] for r in saved}
        if len(done) != len(saved) or not done <= {r["id"] for r in labels}:
            raise ValueError("Invalid evaluation checkpoint.")
        with path.open("a", encoding="utf-8") as out:
            for label in labels:
                if label["id"] in done:
                    continue
                row = evaluate(label, system, name)
                if row["error"]:
                    raise RuntimeError(f"{name} {label['id']}: {row['error']}")
                append(out, row)
                done.add(label["id"])
                log(f"heldout {name} {len(done)}/{len(labels)}")


def score_ragas():
    from rag_evaluation.ragas import make_scorers, score_row
    from rag_baseline.llm import DEFAULT_BASE_URL, DEFAULT_MODEL
    scorers = make_scorers(DEFAULT_MODEL, DEFAULT_BASE_URL)
    folder = ROOT / "ragas"
    folder.mkdir(exist_ok=True)
    with asyncio.Runner() as runner:
        for name in ("naive_rag", *VARIANTS):
            rows = read(ROOT / "generation" / f"{name}.jsonl")[:50]
            path = folder / f"{name}.jsonl"
            saved = read(path)
            done = {r["id"] for r in saved}
            if len(rows) != 50 or len(done) != len(saved) or not done <= {r["id"] for r in rows}:
                raise ValueError("Invalid RAGAS checkpoint.")
            with path.open("a", encoding="utf-8") as out:
                for row in rows:
                    if row["id"] in done:
                        continue
                    with urlopen(DEFAULT_BASE_URL + "/api/tags", timeout=15) as response:
                        response.read()
                    scored = runner.run(score_row(row, scorers))
                    missing = {k: v for k, v in scorers.items() if scored["scores"].get(k) is None}
                    if missing:
                        retry = runner.run(score_row(row, missing))
                        for key, value in retry["scores"].items():
                            scored["scores"][key] = value
                            if value is not None:
                                scored["errors"].pop(key, None)
                            elif key in retry["errors"]:
                                scored["errors"][key] = retry["errors"][key]
                    append(out, scored)
                    done.add(row["id"])
                    log(f"RAGAS {name} {len(done)}/50 errors={len(scored['errors'])}")


def report():
    from rag_evaluation.compare import compare, index_rows
    from .ablation_plots import make_report
    names = ("naive_rag", *VARIANTS)
    outputs = index_rows(r for n in names for r in read(ROOT / "generation" / f"{n}.jsonl"))
    ragas = index_rows(r for n in names for r in read(ROOT / "ragas" / f"{n}.jsonl"))
    if len(outputs) != 450 or len(ragas) != 150:
        raise ValueError("Incomplete evaluation.")
    result = compare(outputs, ragas)
    result["notes"] = ["150 matched held-out questions. RAGAS uses the first 50 per system.",
                       "Policies frozen. RAGAS means use paired scored questions.",
                       "Token counts include all model calls. Local timing depends on machine load."]
    result["ragas_coverage"] = {n: {k: sum(r.get("scores", {}).get(k) is not None
        for (name, _), r in ragas.items() if name == n)
        for k in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")} for n in names}
    result["routes"] = {name: dict(Counter(r["correction"]["route"] for (n, _), r in outputs.items()
        if n == name)) for name in VARIANTS}
    (ROOT / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    make_report(result, ROOT)
    log("Study completed; comparison and graphs saved")


def worker():
    train, dev, test, config = initialize()
    if (ROOT / "report.md").exists():
        return
    engine = TokenRAG(config)
    if not (ROOT / "tuning.json").exists():
        collect(engine, train, "train")
        collect(engine, dev, "dev")
        # Recover an interrupted policy write before publishing the tuning result.
        if (ROOT / "policy.json").exists():
            raise ValueError("Incomplete tuning output. Inspect policy.json before resuming.")
        tune(train, dev, config)
    evaluate_test(engine, test, config)
    score_ragas()
    report()


def progress():
    return sum(sum(1 for _ in p.open()) for p in ROOT.rglob("*.jsonl")) if ROOT.exists() else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker()
        return
    stalled = 0
    while True:
        before = progress()
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        code = subprocess.run([sys.executable, "-m", "rag_token_bandit.study", "--worker"], env=env).returncode
        if code == 0:
            return
        stalled = 0 if progress() > before else stalled + 1
        if stalled >= 10:
            raise SystemExit("Stopped after 10 attempts without progress. Inspect log.")
        delay = min(30 * 2**max(0, stalled-1), 300)
        log(f"Worker exited {code}; resuming in {delay}s")
        time.sleep(delay)


if __name__ == "__main__":
    main()
