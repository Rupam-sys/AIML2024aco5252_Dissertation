"""Collect the fixed study splits and tune policies after the experiment index is built."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from rag_baseline.ingest import COLLECTION_NAME, load_file, split_into_chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=Path("data/benchmarks/hotpotqa/policy_splits"))
    parser.add_argument("--output", type=Path, default=Path("output/policy_study"))
    parser.add_argument("--config", type=Path, default=Path("configs/policy_collection.json"))
    args = parser.parse_args()
    import chromadb

    config = json.loads(args.config.read_text())
    collection = chromadb.PersistentClient(path=config["persist_dir"]).get_collection(COLLECTION_NAME)
    source = args.splits / "documents" / "hotpotqa_corpus.jsonl"
    expected = len(split_into_chunks(load_file(source, source.parent)))
    actual = len(collection.get(where={"source": "policy_train/" + source.name}, include=[])["ids"])
    if actual != expected:
        raise SystemExit(f"Experiment index incomplete. Expected {expected} training chunks, found {actual}.")
    args.output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    def run(*command):
        subprocess.run([sys.executable, "-m", *map(str, command)], check=True, env=env)
    for split in ("train", "dev"):
        for attempt in range(3):
            result = subprocess.run([sys.executable, "-m", "rag_bandit.collect",
                "--labels", str(args.splits / f"{split}.jsonl"),
                "--output", str(args.output / f"{split}_outcomes.jsonl"),
                "--config", str(args.config)], env=env)
            if result.returncode == 0:
                break
            if result.returncode != 2 or attempt == 2:
                raise SystemExit(result.returncode)
    run("rag_bandit.tune", "--train", args.output / "train_outcomes.jsonl",
        "--dev", args.output / "dev_outcomes.jsonl", "--output-dir", args.output / "tuned",
        "--config", args.config, "--splits", args.splits)


if __name__ == "__main__":
    main()
