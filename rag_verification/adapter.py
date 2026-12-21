"""Evaluate initial RAG answers with adversarial review and verification."""

from dataclasses import asdict
from time import perf_counter

from rag_baseline.llm import DEFAULT_BASE_URL, DEFAULT_MODEL, chat_with_usage
from .agents import AdversarialReviewer, EvidenceVerifier, ReviewPipeline


def create(config):
    import chromadb
    from rag_baseline.evaluate import evaluation_messages
    from rag_baseline.ingest import COLLECTION_NAME
    from rag_baseline.retrieval import retrieve_dense, retrieve_hybrid

    client = chromadb.PersistentClient(path=config.get("persist_dir", "data/chroma_hotpotqa"))
    collection = client.get_collection(COLLECTION_NAME)
    mode = config.get("mode", "dense")
    if mode not in ("dense", "hybrid"):
        raise ValueError("mode must be dense or hybrid")
    model = config.get("model", DEFAULT_MODEL)
    url = config.get("ollama_url", DEFAULT_BASE_URL)
    timeout = config.get("timeout", 120)
    options = {"base_url": url, "timeout": timeout}
    review = ReviewPipeline(
        AdversarialReviewer(model=config.get("reviewer_model", model), **options),
        EvidenceVerifier(model=config.get("verifier_model", model), **options),
    )

    def run(question):
        start = perf_counter()
        if mode == "hybrid":
            hits = retrieve_hybrid(collection, question, config.get("top_k", 5),
                                   config.get("candidate_k", 20))
        else:
            hits = retrieve_dense(collection, question, config.get("top_k", 5))
        retrieval_seconds = perf_counter() - start
        start = perf_counter()
        response = chat_with_usage(evaluation_messages(question, hits), model=model,
                                   base_url=url, timeout=timeout) if hits else None
        generation_seconds = perf_counter() - start
        answer = response.text if response else "noanswer"
        verification = review.run(question, answer, hits)
        usage = verification["usage"]
        prompt = response.prompt_tokens if response else 0
        completion = response.completion_tokens if response else 0
        prompt = prompt + usage["prompt_tokens"] if prompt is not None and usage["prompt_tokens"] is not None else None
        completion = (completion + usage["completion_tokens"]
                      if completion is not None and usage["completion_tokens"] is not None else None)
        return {"answer": answer, "retrieved_passages": [asdict(hit) for hit in hits],
                "retrieval_seconds": retrieval_seconds, "generation_seconds": generation_seconds,
                "verification_seconds": verification["seconds"], "verification": verification,
                "prompt_tokens": prompt, "completion_tokens": completion,
                "total_tokens": prompt + completion if prompt is not None and completion is not None else None}

    return run
