"""Export HotpotQA validation paragraphs for ingestion and gold labels for scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from .hotpotqa_corpus import document_id


DEFAULT_PARQUET = Path("data/raw/hotpotqa/hotpotqa_distractor_validation.parquet")
DEFAULT_DOCUMENTS = Path("data/documents/hotpotqa")
DEFAULT_LABELS = Path("data/benchmarks/hotpotqa/validation_gold.jsonl")
DOCUMENTS_PER_FILE = 500


def context_items(context: Any) -> list[tuple[str, list[str]]]:
    """Normalize HotpotQA context from either Arrow struct representation."""
    if isinstance(context, dict):
        titles = context.get("title") or []
        sentences = context.get("sentences") or []
        return [
            (str(title), [str(sentence) for sentence in para_sentences or []])
            for title, para_sentences in zip(titles, sentences)
        ]

    items: list[tuple[str, list[str]]] = []
    for item in context or []:
        if isinstance(item, dict):
            title = item.get("title", "")
            sentences = item.get("sentences", [])
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            title, sentences = item[0], item[1]
        else:
            continue
        items.append((str(title), [str(sentence) for sentence in sentences or []]))
    return items


def supporting_fact_items(facts: Any) -> list[tuple[str, int]]:
    """Normalize supporting facts from Arrow struct or sequence representation."""
    if isinstance(facts, dict):
        titles = facts.get("title") or []
        sentence_ids = facts.get("sent_id") or []
        return [(str(title), int(sentence_id)) for title, sentence_id in zip(titles, sentence_ids)]

    items: list[tuple[str, int]] = []
    for item in facts or []:
        if isinstance(item, dict):
            title = item.get("title", "")
            sentence_id = item.get("sent_id", -1)
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            title, sentence_id = item[0], item[1]
        else:
            continue
        items.append((str(title), int(sentence_id)))
    return items


def export_dataset(
    parquet_path: Path,
    documents_dir: Path,
    labels_path: Path,
) -> tuple[int, int]:
    table = parquet.read_table(parquet_path)
    rows = table.to_pylist()
    documents: dict[tuple[str, tuple[str, ...]], None] = {}
    labels: list[dict[str, Any]] = []

    for row in rows:
        context = context_items(row.get("context"))
        for title, sentences in context:
            if title and sentences:
                documents[(title, tuple(sentences))] = None

        context_by_title = {title: sentences for title, sentences in context}
        supporting_facts = []
        for title, sentence_id in supporting_fact_items(row.get("supporting_facts")):
            sentences = context_by_title.get(title, [])
            evidence = sentences[sentence_id] if 0 <= sentence_id < len(sentences) else None
            supporting_facts.append(
                {"title": title, "document_id": document_id(title, sentences) if sentences else None,
                 "sentence_id": sentence_id, "evidence": evidence}
            )

        labels.append(
            {
                "id": str(row.get("id", row.get("_id", ""))),
                "question": str(row.get("question", "")),
                "answer": str(row.get("answer", "")),
                "supporting_facts": supporting_facts,
            }
        )

    documents_dir.mkdir(parents=True, exist_ok=True)
    sorted_documents = sorted(documents)
    with (documents_dir / "hotpotqa_corpus.jsonl").open("w", encoding="utf-8", newline="\n") as corpus:
        for title, sentences in sorted_documents:
            record = {"document_id": document_id(title, sentences), "title": title,
                      "sentences": list(sentences)}
            corpus.write(json.dumps(record, ensure_ascii=False) + "\n")

    for old_shard in documents_dir.glob("hotpotqa-validation-*.md"):
        old_shard.unlink()
    for start in range(0, len(sorted_documents), DOCUMENTS_PER_FILE):
        shard_index = start // DOCUMENTS_PER_FILE + 1
        path = documents_dir / f"hotpotqa-validation-{shard_index:04d}.md"
        shard = sorted_documents[start : start + DOCUMENTS_PER_FILE]
        sections = [
            f"## {title}\n\n{' '.join(sentences)}"
            for title, sentences in shard
        ]
        content = "\n\n".join(sections) + "\n"
        path.write_text(content, encoding="utf-8")

    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with labels_path.open("w", encoding="utf-8", newline="\n") as output:
        for label in labels:
            output.write(json.dumps(label, ensure_ascii=False) + "\n")

    return len(documents), len(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--documents-dir", type=Path, default=DEFAULT_DOCUMENTS)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    args = parser.parse_args()

    if not args.parquet.is_file():
        parser.error(f"Parquet file not found: {args.parquet}")

    document_count, question_count = export_dataset(args.parquet, args.documents_dir, args.labels)
    shard_count = (document_count + DOCUMENTS_PER_FILE - 1) // DOCUMENTS_PER_FILE
    print(f"Exported {document_count} deduplicated paragraphs to {args.documents_dir / 'hotpotqa_corpus.jsonl'}")
    print(f"Exported {shard_count} Markdown bundles for reading")
    print(f"Exported {question_count} question labels to {args.labels}")


if __name__ == "__main__":
    main()
