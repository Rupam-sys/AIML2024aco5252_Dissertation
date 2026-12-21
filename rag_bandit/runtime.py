"""Shared initial RAG, review and corrective actions for training and inference."""

from dataclasses import asdict, dataclass
from time import perf_counter

from rag_baseline.llm import DEFAULT_BASE_URL, DEFAULT_MODEL, chat_with_usage
from rag_baseline.retrieval import retrieve_dense, retrieve_hybrid
from rag_corrective.judge import CorrectiveJudge
from rag_corrective.layer import unique_hits
from rag_verification.agents import AdversarialReviewer, EvidenceVerifier, ReviewPipeline
from .reward import reward_weights

ACTION_COST = {"accept": 0, "retrieve_more": 2, "reformulate": 4, "regenerate": 1}


def settings(config):
    model = config.get("model", DEFAULT_MODEL)
    return {"persist_dir": config.get("persist_dir", "data/chroma_hotpotqa"),
            "mode": config.get("mode", "dense"), "top_k": config.get("top_k", 5),
            "candidate_k": config.get("candidate_k", 20), "model": model,
            "reviewer_model": config.get("reviewer_model", model),
            "verifier_model": config.get("verifier_model", model),
            "ollama_url": config.get("ollama_url", DEFAULT_BASE_URL),
            "adversarial_enabled": config.get("adversarial_enabled", False),
            "verifier_enabled": config.get("verifier_enabled", False),
            "reward_weights": reward_weights(config)}


def combine_usage(*items):
    result = {}
    for key in ("prompt_tokens", "completion_tokens"):
        values = [item.get(key) for item in items]
        result[key] = sum(values) if all(v is not None for v in values) else None
    return result


def response_usage(response):
    return {"prompt_tokens": response.prompt_tokens if response else 0,
            "completion_tokens": response.completion_tokens if response else 0}


@dataclass
class State:
    question: str
    answer: str
    hits: list
    review: dict
    retrieval_seconds: float
    generation_seconds: float
    usage: dict


class RAGEnvironment:
    def __init__(self, collection, config):
        self.collection = collection
        self.config = settings(config)
        if self.config["mode"] not in ("dense", "hybrid") or self.config["top_k"] < 1:
            raise ValueError("Invalid retrieval settings")
        timeout = config.get("timeout", 600)
        options = {"base_url": self.config["ollama_url"], "timeout": timeout}
        self.generation_options = {"model": self.config["model"], **options}
        self.review = ReviewPipeline(
            AdversarialReviewer(model=self.config["reviewer_model"], **options),
            EvidenceVerifier(model=self.config["verifier_model"], **options))
        self.rewriter = CorrectiveJudge(model=self.config["model"], **options)

    def retrieve(self, question, top_k):
        if self.config["mode"] == "hybrid":
            return retrieve_hybrid(self.collection, question, top_k, max(top_k, self.config["candidate_k"]))
        return retrieve_dense(self.collection, question, top_k)

    def generate(self, question, hits, previous=None):
        from rag_baseline.evaluate import evaluation_messages

        if not hits:
            return "noanswer", response_usage(None)
        messages = evaluation_messages(question, hits)
        if previous is not None:
            messages[0]["content"] += " Reconsider the previous answer and check each claim against the evidence."
            messages[1]["content"] += f"\nPrevious answer: {previous}"
        response = chat_with_usage(messages, **self.generation_options)
        return response.text, response_usage(response)

    def prepare(self, question):
        start = perf_counter()
        hits = self.retrieve(question, self.config["top_k"])
        retrieval_seconds = perf_counter() - start
        start = perf_counter()
        answer, usage = self.generate(question, hits)
        generation_seconds = perf_counter() - start
        review = self.review.run(question, answer, hits,
                                 adversarial_enabled=self.config["adversarial_enabled"],
                                 verifier_enabled=self.config["verifier_enabled"])
        return State(question, answer, hits, review, retrieval_seconds, generation_seconds,
                     combine_usage(usage, review["usage"]))

    def act(self, state, action):
        start = perf_counter()
        hits, answer = state.hits, state.answer
        usage = response_usage(None)
        if action == "retrieve_more":
            hits = self.retrieve(state.question, self.config["top_k"] * 2)
            answer, usage = self.generate(state.question, hits)
        elif action == "reformulate":
            p, c = self.rewriter.prompt_tokens, self.rewriter.completion_tokens
            queries = self.rewriter.rewrite(state.question)
            rewrite_usage = {"prompt_tokens": self.rewriter.prompt_tokens - p if self.rewriter.usage_complete else None,
                             "completion_tokens": self.rewriter.completion_tokens - c if self.rewriter.usage_complete else None}
            candidates = [hit for query in queries for hit in self.retrieve(query, self.config["top_k"])]
            hits = unique_hits(candidates + state.hits)[:self.config["top_k"]]
            answer, generation_usage = self.generate(state.question, hits)
            usage = combine_usage(rewrite_usage, generation_usage)
        elif action == "regenerate":
            answer, usage = self.generate(state.question, hits, previous=state.answer)
        elif action != "accept":
            raise ValueError(f"Unknown action {action}")
        return {"answer": answer, "hits": hits, "usage": usage, "seconds": perf_counter() - start}


def open_environment(config):
    import chromadb
    from rag_baseline.ingest import COLLECTION_NAME

    client = chromadb.PersistentClient(path=config.get("persist_dir", "data/chroma_hotpotqa"))
    return RAGEnvironment(client.get_collection(COLLECTION_NAME), config)
