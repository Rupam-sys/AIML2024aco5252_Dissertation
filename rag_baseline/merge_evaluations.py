"""Combine baseline shards in validation order and check coverage."""

import argparse
import json
from pathlib import Path

from .evaluate import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("data/benchmarks/hotpotqa/validation_gold.jsonl"))
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    summary_path = args.output.with_suffix(".summary.json")
    if args.output.exists() or summary_path.exists():
        parser.error("Output already exists.")
    with args.labels.open(encoding="utf-8") as f:
        ids = [json.loads(line)["id"] for line in f]
    expected = set(ids)
    if len(expected) != len(ids):
        parser.error("Duplicate IDs in validation labels.")
    by_id = {}
    for path in args.input:
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["id"] not in expected:
                    parser.error(f"Unknown question ID in {path}: {row['id']}")
                previous = by_id.get(row["id"])
                if previous is None or (previous["error"] and not row["error"]):
                    by_id[row["id"]] = row
    rows = [by_id[i] for i in ids if i in by_id and not by_id[i]["error"]]
    if len(rows) != len(ids) and not args.allow_partial:
        parser.error(f"Only {len(rows)}/{len(ids)} questions completed. Use --allow-partial for a snapshot.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"expected_questions": len(ids), "missing_or_failed": len(ids) - len(rows),
               "inputs": [str(p) for p in args.input], **summarize(rows)}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
