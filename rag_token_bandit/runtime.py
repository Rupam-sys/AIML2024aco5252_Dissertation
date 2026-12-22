"""Choose a route from retrieval-only features before any generation or review."""
from dataclasses import asdict
from time import perf_counter

from rag_bandit.runtime import combine_usage, open_environment
from .policy import features


def token_count(usage):
    p, c = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if p is None or c is None:
        raise RuntimeError("Ollama did not report token usage.")
    return p + c


class TokenRAG:
    def __init__(self, config):
        self.env = open_environment({**config, "adversarial_enabled": True, "verifier_enabled": False})
        self.config = config

    def retrieve(self, question):
        hits = self.env.retrieve(question, 5)
        return hits, features(question, hits)

    def execute(self, question, hits, route, standard=None):
        if route not in ("short", "standard", "adversarial"):
            raise ValueError("Unknown route")
        selected = hits[:2] if route == "short" else hits
        if standard is None or route == "short":
            answer, usage = self.env.generate(question, selected)
            tokens = token_count(usage)
        else:
            answer, tokens = standard["answer"], standard["tokens"]
        review = None
        if route == "adversarial":
            review = self.env.review.run(question, answer, selected,
                                         adversarial_enabled=True, verifier_enabled=False)
            tokens += token_count(review["usage"])
            if review["findings"] and selected:
                answer, extra = self.env.generate(question, selected, previous=answer)
                tokens += token_count(extra)
        return {"answer": answer, "hits": selected, "tokens": tokens, "review": review}

    def system(self, policy=None):
        def run(question):
            started = perf_counter()
            hits, x = self.retrieve(question)
            route, scores = policy.select(x) if policy else ("standard", {})
            retrieval_seconds = perf_counter() - started
            started = perf_counter()
            result = self.execute(question, hits, route)
            elapsed = perf_counter() - started
            return {"answer": result["answer"], "retrieved_passages": [asdict(h) for h in result["hits"]],
                    "retrieval_seconds": retrieval_seconds, "generation_seconds": elapsed,
                    "verification": result["review"],
                    "verification_seconds": result["review"]["seconds"] if result["review"] else 0.,
                    "total_tokens": result["tokens"],
                    "correction": {"route": route, "scores": scores}}
        return run
