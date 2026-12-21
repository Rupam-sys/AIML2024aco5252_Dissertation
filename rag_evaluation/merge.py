"""Combine retries and shards for one system in validation order."""

import argparse
import json
from pathlib import Path

from .metrics import summarize
from .compare import read_rows


def merge(system, labels, paths):
    ids = [row["id"] for row in read_rows([labels])]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate validation IDs.")
    expected = set(ids)
    rows = {}
    for row in read_rows(paths):
        if row.get("system_name") != system or row["id"] not in expected:
            raise ValueError("Unexpected system name or question ID.")
        old = rows.get(row["id"])
        if old is None or (old.get("error") and not row.get("error")):
            rows[row["id"]] = row
    ordered = [rows[qid] for qid in ids if qid in rows]
    return ordered, len(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-name", required=True)
    parser.add_argument("--labels", type=Path, default=Path("data/benchmarks/hotpotqa/validation_gold.jsonl"))
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    summary = args.output.with_suffix(".summary.json")
    if args.output.exists() or summary.exists():
        parser.error("Output already exists.")
    try:
        rows, expected = merge(args.system_name, args.labels, args.input)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    missing = expected - len(rows)
    if not args.allow_partial and (missing or any(r.get("error") for r in rows)):
        parser.error("Incomplete or failed questions remain. Use --allow-partial for a snapshot.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    result = {"system_name": args.system_name, "expected_questions": expected,
              "missing_questions": missing, "inputs": [str(p) for p in args.input], **summarize(rows)}
    summary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
