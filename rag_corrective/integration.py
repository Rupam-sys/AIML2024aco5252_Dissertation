"""Connect corrective retrieval to the existing generation and evaluation paths."""

from rag_baseline.llm import DEFAULT_BASE_URL, DEFAULT_MODEL
from .judge import CorrectiveJudge
from .layer import CorrectiveLayer


def correct(collection, question, hits, config):
    judge = CorrectiveJudge(model=config.get("model", DEFAULT_MODEL),
                            base_url=config.get("ollama_url", DEFAULT_BASE_URL),
                            timeout=config.get("timeout", 120))
    external = None
    if config.get("wikipedia", False):
        from .wikipedia import search_wikipedia
        external = search_wikipedia
    layer = CorrectiveLayer(judge, low=config.get("low", 0.3), high=config.get("high", 0.7),
                            top_k=config.get("top_k", 5), external_search=external)
    result = layer.apply(collection, question, hits)
    usage = {"prompt_tokens": judge.prompt_tokens if judge.usage_complete else None,
             "completion_tokens": judge.completion_tokens if judge.usage_complete else None}
    return result.hits, result.trace, usage
