"""Compare systems on the same questions, optionally including RAGAS scores."""

import argparse
import json
from pathlib import Path

from .metrics import summarize
from .ragas import METRICS


def read_rows(paths):
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def index_rows(rows):
    indexed = {}
    for row in rows:
        name = row.get("system_name")
        if not name:
            raise ValueError("Each row needs system_name. Use the shared runner or add names to legacy results.")
        key = (name, row["id"])
        if key in indexed:
            raise ValueError(f"Duplicate system/question pair: {key}")
        indexed[key] = row
    return indexed


def compare(outputs, ragas):
    systems = sorted({name for name, _ in outputs})
    if len(systems) < 2:
        raise ValueError("At least two systems are required for comparison.")
    common = set.intersection(*[{qid for name, qid in outputs if name == system
                                 and not outputs[name, qid].get("error")} for system in systems])
    for qid in common:
        if len({(outputs[s, qid]["question"], outputs[s, qid]["gold_answer"]) for s in systems}) != 1:
            raise ValueError(f"Question or reference mismatch for {qid}")
    coverage = {s: {"successful": sum(name == s and not row.get("error") for (name, _), row in outputs.items()),
                    "failed": sum(name == s and bool(row.get("error")) for (name, _), row in outputs.items())}
                for s in systems}
    report = {"systems": systems, "coverage": coverage, "common_successful_questions": len(common), "metrics": {}}
    for metric in ("exact_match", "f1", "supporting_fact_recall", "generation_seconds",
                   "retrieval_seconds", "verification_seconds", "action_seconds", "pipeline_seconds",
                   "initial_f1", "f1_gain", "correction_applied", "correction_improved",
                   "correction_harmed", "corrected_initially_exact", "reward", "evidence_gain", "total_tokens"):
        ids = {qid for qid in common if all(outputs[s, qid].get(metric) is not None for s in systems)}
        report["metrics"][metric] = {"questions": len(ids), "means": {
            s: sum(outputs[s, qid][metric] for qid in ids) / len(ids) if ids else None for s in systems}}
    if ragas:
        for metric in METRICS:
            ids = {qid for qid in common if all((s, qid) in ragas and
                   ragas[s, qid].get("scores", {}).get(metric) is not None for s in systems)}
            report["metrics"]["ragas_" + metric] = {"questions": len(ids), "means": {
                s: sum(ragas[s, qid]["scores"][metric] for qid in ids) / len(ids) if ids else None
                for s in systems}}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--ragas", type=Path, nargs="+", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists.")
    try:
        report = compare(index_rows(read_rows(args.runs)), index_rows(read_rows(args.ragas)))
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
