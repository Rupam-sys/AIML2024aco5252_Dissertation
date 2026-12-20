"""Stable identifiers for HotpotQA Wikipedia paragraphs."""

import hashlib
import json


def document_id(title: str, sentences: list[str] | tuple[str, ...]) -> str:
    """Identify a paragraph by its original title and ordered sentences."""
    content = json.dumps([title, list(sentences)], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()
