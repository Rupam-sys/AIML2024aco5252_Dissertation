"""Evaluate the newly tuned ablations on the existing Naive/CRAG 150-question slice."""
import asyncio
import hashlib
import json
import time
from itertools import islice
from pathlib import Path

import numpy as np

from rag_bandit.golden_plots import bars, cost_plot
from rag_bandit.policy import question_hash
from rag_evaluation.compare import compare, index_rows
from rag_evaluation.run import evaluate
from rag_evaluation.ragas import make_scorers, score_row
from rag_token_bandit.policy import RoutePolicy
from rag_token_bandit.runtime import TokenRAG

GOLD = Path("data/benchmarks/hotpotqa/validation_gold.jsonl")
PILOT = Path("output/golden_pilot_150")
POLICY_ROOT = Path("output/token_ablation_study")
ROOT = Path("output/golden_pilot_150_retrained_ablations")
SYSTEMS = ("naive_rag", "crag", "bandit_only", "bandit_adversarial")


def read(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append(path, row):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()


def evaluate_ablations():
    labels = [json.loads(line) for line in islice(GOLD.open(encoding="utf-8"), 100, 250)]
    old_ids = {row["id"] for row in read(PILOT / "generation" / "naive_rag.jsonl")}
    if len(labels) != 150 or {row["id"] for row in labels} != old_ids:
        raise ValueError("The selected questions do not match the original 150-question pilot.")
    config = json.loads(Path("configs/token_bandit.json").read_text())
    train = read(Path("data/benchmarks/hotpotqa/policy_splits/train.jsonl"))
    dev = read(Path("data/benchmarks/hotpotqa/policy_splits/dev.jsonl"))
    pilot_hashes = {question_hash(row["question"]) for row in labels}
    if pilot_hashes & ({question_hash(r["question"]) for r in train} |
                       {question_hash(r["question"]) for r in dev}):
        raise ValueError("Pilot questions overlap training or development.")
    ROOT.mkdir(parents=True, exist_ok=True)
    policy_data = {}
    policies = {}
    for name in SYSTEMS[2:]:
        policy_path = POLICY_ROOT / f"{name}.policy.json"
        policy, saved_config = RoutePolicy.load(policy_path)
        if saved_config != config or any(question_hash(r["question"]) in policy.excluded for r in labels):
            raise ValueError(f"Policy mismatch or pilot leakage for {name}.")
        policy_data[name] = hashlib.sha256(policy_path.read_bytes()).hexdigest()
        policies[name] = policy
    manifest = {"source": str(GOLD), "offset": 100, "count": 150,
                "systems": SYSTEMS, "pilot_question_ids": [r["id"] for r in labels],
                "pilot_hashes": sorted(pilot_hashes), "policy_sha256": policy_data,
                "ragas_plan": "Reuse the original pilot's 37 common RAGAS question IDs per system."}
    manifest_path = ROOT / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Evaluation manifest changed.")
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    generation = ROOT / "generation"
    generation.mkdir(exist_ok=True)
    engine = TokenRAG(config)
    for name in SYSTEMS[2:]:
        path = generation / f"{name}.jsonl"
        saved = read(path)
        by_id = {r["id"]: r for r in saved}
        expected = {r["id"] for r in labels}
        if len(saved) != len(by_id) or not set(by_id) <= expected:
            raise ValueError(f"Invalid evaluation checkpoint for {name}.")
        system = engine.system(policies[name])
        for label in labels:
            if label["id"] in by_id and not by_id[label["id"]].get("error"):
                continue
            result = evaluate(label, system, name)
            if result["error"]:
                raise RuntimeError(f"{name} {label['id']}: {result['error']}")
            append(path, result)
            by_id[label["id"]] = result
            print(f"{name} {len(by_id)}/150", flush=True)
    return labels


def score_shared_ragas(labels):
    old_plan = json.loads((PILOT / "ragas_sample_plan.json").read_text())
    sets = [set(old_plan["question_ids"][name]) for name in SYSTEMS]
    common = set.intersection(*sets)
    if len(common) != 37:
        raise ValueError(f"Expected 37 paired RAGAS questions, got {len(common)}.")
    reference = {}
    for name in SYSTEMS[:2]:
        for row in read(PILOT / "ragas_150_total" / f"{name}.jsonl"):
            if row["id"] in common:
                reference[name, row["id"]] = row
    folder = ROOT / "ragas"
    folder.mkdir(exist_ok=True)
    source_rows = {name: {row["id"]: row for row in read(ROOT / "generation" / f"{name}.jsonl")}
                   for name in SYSTEMS[2:]}
    scorer = make_scorers("llama3.2:3b", "http://localhost:11434")
    with asyncio.Runner() as runner:
        for name in SYSTEMS[2:]:
            path = folder / f"{name}.jsonl"
            scored = {row["id"]: row for row in read(path)}
            with path.open("a", encoding="utf-8") as out:
                for label in labels:
                    if label["id"] not in common or label["id"] in scored:
                        continue
                    row = runner.run(score_row(source_rows[name][label["id"]], scorer))
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    scored[label["id"]] = row
                    print(f"RAGAS {name} {len(scored)}/37 errors={len(row.get('errors', {}))}", flush=True)
    ragas = list(reference.values()) + [row for name in SYSTEMS[2:]
            for row in read(folder / f"{name}.jsonl") if row["id"] in common]
    return ragas, common


def make_outputs(ragas, common):
    output_rows = [row for name in SYSTEMS[:2] for row in read(PILOT / "generation" / f"{name}.jsonl")]
    output_rows += [row for name in SYSTEMS[2:] for row in read(ROOT / "generation" / f"{name}.jsonl")]
    result = compare(index_rows(output_rows), index_rows(ragas))
    result["notes"] = ["All four systems use the same 150 validation questions (offsets 100–249).",
        "Naive RAG and CRAG generations are reused unchanged from the original pilot.",
        "The two Bandit ablations use the newly trained and tuned frozen policies.",
        "The full verifier-guided method is not included."]
    if ragas:
        result["notes"].append("RAGAS is paired on the original 37 common questions per system (148 pairs total).")
        result["ragas_coverage"] = {name: {metric: sum(r.get("scores", {}).get(metric) is not None
            for (system, _), r in index_rows(ragas).items() if system == name)
            for metric in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")}
            for name in SYSTEMS}
    else:
        result["notes"].append("RAGAS was deferred by request and has not been scored for the retrained ablations.")
        result["ragas_coverage"] = {}
    result["routes"] = {name: dict(__import__("collections").Counter(
        row["correction"]["route"] for row in read(ROOT / "generation" / f"{name}.jsonl")))
        for name in SYSTEMS[2:]}
    (ROOT / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    import rag_bandit.golden_plots as plots
    plots.NAMES = {"naive_rag": "Naive RAG", "crag": "CRAG",
                   "bandit_only": "Only Bandit", "bandit_adversarial": "Adversarial → Bandit"}
    plots.COLORS = {"naive_rag": "#2266ad", "crag": "#c05b23",
                    "bandit_only": "#087f75", "bandit_adversarial": "#7651a5"}
    chart = ROOT / "plots"
    chart.mkdir(exist_ok=True)
    plots.bars(result, [("exact_match", "Exact Match"), ("f1", "Answer F1"),
        ("supporting_fact_recall", "Supporting fact recall")], "Standard metrics", chart / "standard_metrics.png")
    if ragas:
        plots.bars(result, [("ragas_faithfulness", "Faithfulness"),
            ("ragas_answer_relevancy", "Answer relevancy"),
            ("ragas_context_precision", "Context precision"),
            ("ragas_context_recall", "Context recall")], "RAGAS metrics", chart / "ragas_metrics.png")
    cost_plot(result, chart / "quality_vs_cost.png")
    ragas_note = ("RAGAS is compared on 37 shared questions per system."
                  if ragas else "RAGAS scoring is deferred.")
    lines = ["# Matched 150-question RAG ablation comparison", "",
        "Naive RAG and CRAG results are reused from the existing pilot. The two Bandit systems use the newly tuned frozen policies. All standard metrics use the same 150 questions. " + ragas_note, "",
        "| Metric | Naive RAG | CRAG | Only Bandit | Adversarial → Bandit | Paired n |",
        "|---|---:|---:|---:|---:|---:|"]
    keys = ["exact_match", "f1", "supporting_fact_recall", "pipeline_seconds", "total_tokens"]
    if ragas:
        keys += ["ragas_faithfulness", "ragas_answer_relevancy", "ragas_context_precision", "ragas_context_recall"]
    for key in keys:
        m = result["metrics"][key]
        vals = ["—" if m["means"].get(n) is None else f'{m["means"][n]:.4f}' for n in SYSTEMS]
        lines.append(f"| {key} | " + " | ".join(vals) + f" | {m['questions']} |")
    note = ("The RAGAS subset follows the original pilot’s common 37-question plan. RAGAS failures are left unscored. "
            if ragas else "RAGAS was not run, per request. ")
    lines += ["", note + "This compares the new ablation policies with the original Naive RAG and CRAG generations, not a newly repeated baseline run.",
        "", "![Standard metrics](plots/standard_metrics.png)", "",
        "![Quality versus cost](plots/quality_vs_cost.png)", ""]
    if ragas:
        lines.insert(-2, "![RAGAS metrics](plots/ragas_metrics.png)")
    (ROOT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved paired comparison for {len(result['systems'])} systems, "
          f"{result['common_successful_questions']} standard questions and {len(common)} RAGAS questions.", flush=True)


def run():
    labels = evaluate_ablations()
    ragas, common = score_shared_ragas(labels)
    make_outputs(ragas, common)


if __name__ == "__main__":
    run()
