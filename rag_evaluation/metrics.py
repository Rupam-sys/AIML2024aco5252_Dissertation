"""Benchmark metrics shared by every evaluated system."""

import json
import re
import string
from collections import Counter


def normalize_answer(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def answer_scores(prediction, gold):
    prediction, gold = normalize_answer(prediction), normalize_answer(gold)
    exact = float(prediction == gold)
    if prediction in {"yes", "no", "noanswer"} or gold in {"yes", "no", "noanswer"}:
        return exact, exact
    predicted, expected = prediction.split(), gold.split()
    common = sum((Counter(predicted) & Counter(expected)).values())
    if not common:
        return exact, 0.0
    precision, recall = common / len(predicted), common / len(expected)
    return exact, 2 * precision * recall / (precision + recall)


def supporting_fact_recall(passages, facts):
    """Match document and sentence IDs in canonical passage metadata."""
    valid = {(f["document_id"], f["sentence_id"]) for f in facts
             if f.get("document_id") and f.get("evidence") is not None
             and isinstance(f.get("sentence_id"), int) and f["sentence_id"] >= 0}
    found = set()
    for passage in passages:
        metadata = passage.get("metadata") or {}
        ids = metadata.get("sentence_ids", [])
        if isinstance(ids, str):
            ids = json.loads(ids)
        found.update((metadata.get("document_id"), sid) for sid in ids)
    matched = len(valid & found)
    return (matched / len(valid) if valid else None, matched, len(valid))


def summarize(rows):
    keys = ("exact_match", "f1", "supporting_fact_recall", "generation_seconds",
            "retrieval_seconds", "verification_seconds", "action_seconds", "initial_f1", "f1_gain",
            "correction_applied", "correction_improved", "correction_harmed", "corrected_initially_exact",
            "reward", "evidence_gain",
            "prompt_tokens", "completion_tokens", "total_tokens")
    means = {}
    for key in keys:
        values = [r[key] for r in rows if r.get(key) is not None]
        means["mean_" + key] = sum(values) / len(values) if values else None
    applied = sum(r.get("correction_applied", 0) for r in rows)
    return {"correction_success_rate": sum(r.get("correction_improved", 0) for r in rows) / applied
            if applied else None,
            "questions_recorded": len(rows), "successful": sum(not r.get("error") for r in rows),
            "errors": sum(bool(r.get("error")) for r in rows),
            "excluded_supporting_facts": sum(r.get("excluded_supporting_facts", 0) for r in rows),
            **means}
