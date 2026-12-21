"""Add a system name to previously saved evaluation records."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--system-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or any(not p.is_file() for p in args.input):
        parser.error("Input must exist and output must be new.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for path in args.input:
            with path.open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    if row.get("system_name") and row["system_name"] != args.system_name:
                        raise ValueError("Input already has a different system name.")
                    row["system_name"] = args.system_name
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
