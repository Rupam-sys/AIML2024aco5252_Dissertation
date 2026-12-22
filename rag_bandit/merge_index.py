"""Merge separately embedded HotpotQA collections into a fresh experiment copy."""
import argparse
import shutil
from pathlib import Path

from rag_baseline.ingest import COLLECTION_NAME


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("data/chroma_hotpotqa"))
    parser.add_argument("--training", type=Path, default=Path("data/chroma_policy_train_staging"))
    parser.add_argument("--output", type=Path, default=Path("data/chroma_policy_experiment"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output must be a new directory.")
    import chromadb

    shutil.copytree(args.base, args.output)
    source = chromadb.PersistentClient(path=str(args.training)).get_collection(COLLECTION_NAME)
    target = chromadb.PersistentClient(path=str(args.output)).get_collection(COLLECTION_NAME)
    count = source.count()
    for offset in range(0, count, 256):
        batch = source.get(limit=256, offset=offset, include=["embeddings", "documents", "metadatas"])
        metadata = [{**m, "source": "policy_train/hotpotqa_corpus.jsonl"} for m in batch["metadatas"]]
        target.upsert(ids=batch["ids"], embeddings=batch["embeddings"].tolist(),
                      documents=batch["documents"], metadatas=metadata)
        print(f"Merged {min(offset + 256, count)}/{count}", flush=True)


if __name__ == "__main__":
    main()
