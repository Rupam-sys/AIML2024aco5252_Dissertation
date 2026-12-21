"""Adaptive, optional corrective retrieval around the Naive RAG retriever."""

from dataclasses import dataclass

from rag_baseline.retrieval import SearchHit, retrieve_dense


@dataclass
class CorrectionResult:
    hits: list[SearchHit]
    trace: dict


def unique_hits(hits):
    seen = set()
    result = []
    for hit in hits:
        key = " ".join(hit.text.casefold().split())
        if key and key not in seen:
            seen.add(key)
            result.append(hit)
    return result


class CorrectiveLayer:
    def __init__(self, judge, *, low=0.3, high=0.7, top_k=5, external_search=None,
                 retrieve=retrieve_dense):
        if not 0 <= low < high <= 1 or top_k < 1:
            raise ValueError("Require 0 <= low < high <= 1 and top_k >= 1.")
        self.judge, self.low, self.high, self.top_k = judge, low, high, top_k
        self.external_search, self.retrieve = external_search, retrieve

    def apply(self, collection, question, initial):
        """Evaluate once and only search again for weak or ambiguous retrieval."""
        trace = {"enabled": True, "route": None, "initial_scores": [], "queries": [],
                 "external_search_used": False, "errors": []}
        try:
            scores = self.judge.score(question, initial)
        except RuntimeError as error:
            trace.update(route="judge_error", errors=[str(error)])
            return CorrectionResult(initial[:self.top_k], trace)
        trace["initial_scores"] = scores
        best = max(scores, default=0)
        route = "correct" if best >= self.high else "incorrect" if best < self.low else "ambiguous"
        trace["route"] = route
        if route == "correct":
            ranked = sorted(zip(initial, scores, strict=True), key=lambda pair: -pair[1])
            return CorrectionResult([h for h, score in ranked if score >= self.low][:self.top_k], trace)

        candidates = (
            [h for h, score in zip(initial, scores, strict=True) if score >= self.low]
            if route == "ambiguous" else []
        )
        try:
            queries = self.judge.rewrite(question)
        except RuntimeError as error:
            trace["errors"].append(str(error))
            queries = [question]
        trace["queries"] = queries
        for query in queries:
            try:
                candidates.extend(self.retrieve(collection, query, top_k=self.top_k))
            except Exception as error:
                trace["errors"].append(f"Local retrieval: {error}")
        if self.external_search is not None:
            trace["external_search_used"] = True
            try:
                candidates.extend(self.external_search(queries[0], limit=min(self.top_k, 5)))
            except Exception as error:
                trace["errors"].append(f"External search: {error}")
        candidates = unique_hits(candidates)
        if not candidates:
            return CorrectionResult([], trace)
        try:
            scores = self.judge.score(question, candidates)
        except RuntimeError as error:
            trace["errors"].append(str(error))
            return CorrectionResult([], trace)
        trace["corrected_scores"] = scores
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda pair: -pair[1])
        return CorrectionResult([h for h, score in ranked if score >= self.low][:self.top_k], trace)
