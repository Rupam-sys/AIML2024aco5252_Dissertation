"""Prepare disjoint HotpotQA train/development samples from the official train split."""
import argparse
import json
import random
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

from rag_baseline.hotpotqa_corpus import document_id
from .policy import question_hash

SOURCE = "https://datasets-server.huggingface.co/rows"
DATASET = "hotpotqa/hotpot_qa"


def fetch_page(offset):
    query = urlencode({"dataset": DATASET, "config": "distractor", "split": "train",
                       "offset": offset, "length": 100})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{SOURCE}?{query}", timeout=90) as response:
                return json.load(response)["rows"]
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/benchmarks/hotpotqa/policy_splits"))
    parser.add_argument("--golden", type=Path, default=Path("data/benchmarks/hotpotqa/validation_gold.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-count", type=int, choices=(500, 1000), default=500)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists. Choose a new directory.")
    golden = [json.loads(line) for line in args.golden.open(encoding="utf-8")]
    excluded_ids = {r["id"] for r in golden}
    excluded_questions = {question_hash(r["question"]) for r in golden}
    rows, offset = [], 0
    while len(rows) < 1200:
        page = fetch_page(offset)
        if not page:
            raise RuntimeError("Not enough unique training questions.")
        offset += len(page)
        for item in page:
            row = item["row"]
            digest = question_hash(row["question"])
            if row["id"] in excluded_ids or digest in excluded_questions:
                continue
            excluded_ids.add(row["id"])
            excluded_questions.add(digest)
            rows.append(row)
            if len(rows) == 1200:
                break
    random.Random(args.seed).shuffle(rows)
    docs, labels = {}, []
    for row in rows:
        context = row["context"]
        by_title = dict(zip(context["title"], context["sentences"]))
        for title, sentences in by_title.items():
            if title and sentences:
                docs[document_id(title, sentences)] = {"document_id": document_id(title, sentences),
                                                       "title": title, "sentences": sentences}
        facts = row["supporting_facts"]
        supporting = []
        for title, sid in zip(facts["title"], facts["sent_id"]):
            sentences = by_title.get(title, [])
            supporting.append({"title": title, "document_id": document_id(title, sentences) if sentences else None,
                               "sentence_id": sid, "evidence": sentences[sid] if 0 <= sid < len(sentences) else None})
        labels.append({"id": row["id"], "question": row["question"], "answer": row["answer"],
                       "supporting_facts": supporting})
    args.output.mkdir(parents=True)
    for name, records in (("train.jsonl", labels[:args.train_count]), ("dev.jsonl", labels[1000:]),
                          ("documents/hotpotqa_corpus.jsonl", docs.values())):
        path = args.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as out:
            for record in records:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {"dataset": DATASET, "config": "distractor", "split": "train",
                "selection": "first 1200 unique non-golden questions, shuffled", "seed": args.seed,
                "train": args.train_count, "original_train_pool": 1000, "dev": 200, "documents": len(docs), "golden": str(args.golden)}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
