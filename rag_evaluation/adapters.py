"""Adapters for existing RAG implementations."""

from dataclasses import asdict


def chroma_ollama(config):
    import chromadb
    from rag_baseline.evaluate import evaluation_messages
    from rag_baseline.ingest import COLLECTION_NAME
    from rag_baseline.llm import DEFAULT_BASE_URL, DEFAULT_MODEL, chat_with_usage
    from rag_baseline.retrieval import retrieve_dense, retrieve_hybrid
    import time

    client = chromadb.PersistentClient(path=config.get("persist_dir", "data/chroma_hotpotqa"))
    collection = client.get_collection(COLLECTION_NAME)
    mode = config.get("mode", "dense")
    if mode not in ("dense", "hybrid"):
        raise ValueError("mode must be dense or hybrid")

    def run(question):
        start = time.perf_counter()
        if mode == "hybrid":
            hits = retrieve_hybrid(collection, question, config.get("top_k", 5), config.get("candidate_k", 20))
        else:
            hits = retrieve_dense(collection, question, config.get("top_k", 5))
        correction = None
        usage = None
        crag = config.get("crag", {})
        if crag is True:
            crag = {"enabled": True}
        if crag and crag.get("enabled", False):
            from rag_corrective.integration import correct
            options = {"model": config.get("model", DEFAULT_MODEL),
                       "ollama_url": config.get("ollama_url", DEFAULT_BASE_URL),
                       "timeout": config.get("timeout", 120), "top_k": config.get("top_k", 5), **crag}
            hits, correction, usage = correct(collection, question, hits, options)
        retrieval_time = time.perf_counter() - start
        start = time.perf_counter()
        response = chat_with_usage(evaluation_messages(question, hits), model=config.get("model", DEFAULT_MODEL),
                                   base_url=config.get("ollama_url", DEFAULT_BASE_URL),
                                   timeout=config.get("timeout", 120)) if hits else None
        prompt = response.prompt_tokens if response else 0
        completion = response.completion_tokens if response else 0
        if usage is not None:
            prompt = prompt + usage["prompt_tokens"] if prompt is not None and usage["prompt_tokens"] is not None else None
            completion = (completion + usage["completion_tokens"]
                          if completion is not None and usage["completion_tokens"] is not None else None)
        return {"answer": response.text if response else "noanswer",
                "retrieved_passages": [asdict(hit) for hit in hits],
                "retrieval_seconds": retrieval_time, "generation_seconds": time.perf_counter() - start,
                "prompt_tokens": prompt if response or usage else None,
                "completion_tokens": completion if response or usage else None,
                "total_tokens": prompt + completion
                if (response or usage) and prompt is not None and completion is not None else None,
                "correction": correction}
    return run


def crag_ollama(config):
    """Evaluate the same base system with adaptive corrective retrieval enabled."""
    options = dict(config)
    crag = options.get("crag", {})
    options["crag"] = {**(crag if isinstance(crag, dict) else {}), "enabled": True}
    return chroma_ollama(options)
