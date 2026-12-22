"""Run a resumable, matched four-system golden evaluation and local RAGAS scoring."""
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

from rag_bandit.policy import question_hash
from rag_evaluation.run import evaluate, load_system

ROOT = Path("output/golden_pilot_150")
TUNED = Path("output/policy_study/tuned")
SYSTEMS = {
    "naive_rag": "rag_evaluation.adapters:chroma_ollama",
    "crag": "rag_evaluation.adapters:crag_ollama",
    "bandit_only": "rag_bandit.adapter:create",
    "bandit_adversarial": "rag_bandit.adapter:create",
}
LABELS = Path("data/benchmarks/hotpotqa/validation_gold.jsonl")
# 37 common questions plus two additional scores, for 150 system-question pairs.
RAGAS_COUNTS = {"naive_rag": 38, "crag": 38, "bandit_only": 37, "bandit_adversarial": 37}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def log(message):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), message, flush=True)


def initialize():
    with LABELS.open(encoding="utf-8") as f:
        labels = [json.loads(line) for line in islice(f, 100, 250)]
    if len(labels) != 150 or len({question_hash(r["question"]) for r in labels}) != 150:
        raise ValueError("Expected 150 unique golden questions.")
    hashes = {}
    for name in SYSTEMS:
        path = TUNED / f"{name}.json"
        hashes[str(path)] = digest(path)
        config = json.loads(path.read_text())
        if "policy_path" in config:
            policy_path = Path(config["policy_path"])
            hashes[str(policy_path)] = digest(policy_path)
    manifest = {"source": str(LABELS), "offset": 100, "count": 150,
                "systems": SYSTEMS, "config_and_policy_sha256": hashes,
                "question_hashes": [question_hash(r["question"]) for r in labels],
                "ragas_judge": "llama3.2:3b", "ragas_url": "http://localhost:11434"}
    # The project's local Ollama endpoint is configured in the saved system configs.
    from rag_baseline.llm import DEFAULT_BASE_URL
    manifest["ragas_url"] = DEFAULT_BASE_URL
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Study inputs changed. Use a new output directory.")
    else:
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    return labels, manifest


def generate(labels):
    folder = ROOT / "generation"
    folder.mkdir(exist_ok=True)
    expected = {r["id"]: r for r in labels}
    for name, adapter in SYSTEMS.items():
        path = folder / f"{name}.jsonl"
        saved = read(path)
        done = {r["id"] for r in saved}
        if len(done) != len(saved) or any(r["id"] not in expected or
                r["question"] != expected[r["id"]]["question"] or r.get("error") for r in saved):
            raise ValueError(f"Invalid checkpoint {path}")
        if len(done) == len(labels):
            continue
        config = json.loads((TUNED / f"{name}.json").read_text())
        system = load_system(adapter, config)
        with path.open("a", encoding="utf-8") as out:
            for label in labels:
                if label["id"] in done:
                    continue
                for attempt in range(5):
                    row = evaluate(label, system, name)
                    if not row["error"]:
                        break
                    log(f"{name} {label['id']} attempt {attempt+1}: {row['error']}")
                    time.sleep(min(15 * 2**attempt, 120))
                if row["error"]:
                    raise RuntimeError(f"{name}: failed {label['id']}: {row['error']}")
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                done.add(label["id"])
                log(f"Generation {name} {len(done)}/150")


def ragas_score(labels, manifest):
    from rag_evaluation.ragas import make_scorers, score_row
    folder = ROOT / "ragas_150_total"
    folder.mkdir(exist_ok=True)
    plan = {"total_system_question_pairs": sum(RAGAS_COUNTS.values()),
            "counts": RAGAS_COUNTS, "selection": "First 37 common questions; two extra on Naive RAG and CRAG",
            "question_ids": {name: [r["id"] for r in labels[:count]] for name, count in RAGAS_COUNTS.items()}}
    plan_path = ROOT / "ragas_sample_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("RAGAS sample plan changed.")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    scorers = make_scorers(manifest["ragas_judge"], manifest["ragas_url"])
    with asyncio.Runner() as runner:
        for name, count in RAGAS_COUNTS.items():
            source = read(ROOT / "generation" / f"{name}.jsonl")
            if len(source) != len(labels):
                raise ValueError(f"Incomplete generation for {name}")
            source = source[:count]
            wanted = {r["id"] for r in source}
            path = folder / f"{name}.jsonl"
            saved = read(path)
            done = {r["id"] for r in saved}
            if len(done) != len(saved) or not done <= wanted:
                raise ValueError(f"Invalid checkpoint {path}")
            # Reuse previously computed scores for the same judge and inputs.
            legacy = ROOT / "ragas" / f"{name}.jsonl"
            with path.open("a", encoding="utf-8") as out:
                for result in read(legacy):
                    if result["id"] in wanted and result["id"] not in done:
                        out.write(json.dumps(result, ensure_ascii=False) + "\n")
                        out.flush()
                        done.add(result["id"])
                for row in source:
                    if row["id"] in done:
                        continue
                    with urlopen(manifest["ragas_url"].rstrip("/") + "/api/tags", timeout=15) as response:
                        response.read()
                    result = runner.run(score_row(row, scorers))
                    missing = {k: v for k, v in scorers.items() if result["scores"].get(k) is None}
                    if missing:
                        retry = runner.run(score_row(row, missing))
                        for key, value in retry["scores"].items():
                            result["scores"][key] = value
                            if value is not None:
                                result["errors"].pop(key, None)
                            elif key in retry["errors"]:
                                result["errors"][key] = retry["errors"][key]
                    out.write(json.dumps(result, ensure_ascii=False) + "\n")
                    out.flush()
                    done.add(row["id"])
                    log(f"RAGAS {name} {len(done)}/{count} unscored={len(result['errors'])}")


def report(labels):
    from rag_evaluation.compare import compare, index_rows
    from rag_bandit.golden_plots import make_plots
    outputs = index_rows(r for name in SYSTEMS for r in read(ROOT / "generation" / f"{name}.jsonl"))
    ragas = index_rows(r for name in SYSTEMS for r in read(ROOT / "ragas_150_total" / f"{name}.jsonl"))
    expected = {(name, r["id"]) for name in SYSTEMS for r in labels}
    ragas_expected = {(name, r["id"]) for name, count in RAGAS_COUNTS.items() for r in labels[:count]}
    if set(outputs) != expected or set(ragas) != ragas_expected:
        raise ValueError("Cannot publish a complete comparison with missing questions.")
    result = compare(outputs, ragas)
    result["notes"] = [
        "150 matched validation questions, offsets 100–249 in file order.",
        "Policies frozen. RAGAS uses 150 system-question pairs, including 37 common questions.",
        "RAGAS means use paired scored questions for each metric; two extra scores are unpaired.",
        "Pipeline seconds include agent and action overhead. Local timing depends on machine load.",
    ]
    result["ragas_coverage"] = {}
    for name in SYSTEMS:
        result["ragas_coverage"][name] = dict(Counter(
            key for (system, _), row in ragas.items() if system == name
            for key, value in row.get("scores", {}).items() if value is not None))
    (ROOT / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    make_plots(result, ROOT)
    log("Comparison and graphs saved")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.worker:
        stalled = 0
        def progress():
            return sum(sum(1 for _ in p.open()) for p in ROOT.glob("*/*.jsonl"))
        while True:
            before = progress()
            env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
            code = subprocess.run([sys.executable, "-m", "rag_bandit.golden_pilot", "--worker"], env=env).returncode
            if code == 0:
                return
            stalled = 0 if progress() > before else stalled + 1
            if stalled >= 10:
                raise SystemExit("Stopped after 10 attempts without progress. Inspect the log.")
            delay = min(30 * 2**max(0, stalled-1), 300)
            log(f"Worker exited {code}; resuming in {delay}s")
            time.sleep(delay)
    labels, manifest = initialize()
    generate(labels)
    ragas_score(labels, manifest)
    report(labels)


if __name__ == "__main__":
    main()
