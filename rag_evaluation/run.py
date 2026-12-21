"""Evaluate any RAG system through a Python adapter factory."""

import argparse
import importlib
import json
import time
from itertools import islice
from pathlib import Path

from .metrics import answer_scores, supporting_fact_recall, summarize


def load_system(spec, config):
    module, separator, factory = spec.partition(":")
    if not separator:
        raise ValueError("System adapter must be specified as module:factory")
    return getattr(importlib.import_module(module), factory)(config)


def evaluate(label, system, system_name):
    """The system callable receives a question and returns an answer and passages."""
    started = time.perf_counter()
    row = {"system_name": system_name, "id": label["id"], "question": label["question"],
           "gold_answer": label["answer"], "answer": None, "retrieved_passages": [],
           "exact_match": None, "f1": None, "supporting_fact_recall": None,
           "generation_seconds": None, "retrieval_seconds": None, "prompt_tokens": None,
           "completion_tokens": None, "total_tokens": None, "correction": None,
           "verification": None, "verification_seconds": None, "error": None}
    try:
        result = system(label["question"])
        if result.get("error"):
            raise RuntimeError(str(result["error"]))
        for key in ("answer", "retrieved_passages", "generation_seconds", "retrieval_seconds",
                    "prompt_tokens", "completion_tokens", "total_tokens", "correction",
                    "verification", "verification_seconds"):
            if key in result:
                row[key] = result[key]
        if not isinstance(row["answer"], str):
            raise ValueError("Adapter must return an answer string")
        if row["total_tokens"] is None and row["prompt_tokens"] is not None and row["completion_tokens"] is not None:
            row["total_tokens"] = row["prompt_tokens"] + row["completion_tokens"]
        recall, matched, total = supporting_fact_recall(row["retrieved_passages"], label["supporting_facts"])
        row.update(supporting_fact_recall=recall, matched_supporting_facts=matched,
                   total_supporting_facts=total, excluded_supporting_facts=len(label["supporting_facts"]) - total)
        row["exact_match"], row["f1"] = answer_scores(row["answer"], label["answer"])
        trace = row["correction"]
        if isinstance(trace, dict) and trace.get("policy") == "linear_thompson":
            if "reward_weights" in trace:
                from rag_bandit.reward import calculate_reward
                row["reward_breakdown"] = calculate_reward(
                    trace["initial_answer"], row["answer"], trace["initial_passages"],
                    row["retrieved_passages"], label, trace["action"],
                    trace["cost_units"], trace["reward_weights"])
                row["reward"] = row["reward_breakdown"]["reward"]
                row["evidence_gain"] = row["reward_breakdown"]["delta_evidence_recall"]
            _, initial_f1 = answer_scores(trace["initial_answer"], label["answer"])
            row["initial_f1"] = initial_f1
            row["f1_gain"] = row["f1"] - initial_f1
            row["action_seconds"] = trace["action_seconds"]
            row["correction_applied"] = float(trace["action"] != "accept")
            row["correction_improved"] = float(trace["action"] != "accept" and row["f1_gain"] > 0)
            row["correction_harmed"] = float(trace["action"] != "accept" and row["f1_gain"] < 0)
            row["corrected_initially_exact"] = float(
                trace["action"] != "accept" and answer_scores(trace["initial_answer"], label["answer"])[0] == 1)
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
    row["pipeline_seconds"] = time.perf_counter() - started
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", required=True, help="Importable module:factory")
    parser.add_argument("--system-name", required=True)
    parser.add_argument("--config", type=Path, help="JSON object passed to the factory")
    parser.add_argument("--labels", type=Path, default=Path("data/benchmarks/hotpotqa/validation_gold.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=100, help="0 evaluates all remaining questions")
    args = parser.parse_args()
    if args.offset < 0 or args.limit < 0 or not args.labels.is_file():
        parser.error("Invalid range or missing labels.")
    summary_path = args.output.with_suffix(".summary.json")
    if args.output.exists() or summary_path.exists():
        parser.error("Output already exists.")
    config = json.loads(args.config.read_text()) if args.config else {}
    system = load_system(args.system, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        with args.labels.open(encoding="utf-8") as labels, args.output.open("x", encoding="utf-8") as out:
            stop = args.offset + args.limit if args.limit else None
            for line in islice(labels, args.offset, stop):
                row = evaluate(json.loads(line), system, args.system_name)
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(f"[{len(rows)}] {row['id']} {'ERROR' if row['error'] else 'done'}", flush=True)
    finally:
        summary = {"system_name": args.system_name, "adapter": args.system, "config": config,
                   "labels": str(args.labels), "offset": args.offset, "limit": args.limit, **summarize(rows)}
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
    if any(row["error"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
