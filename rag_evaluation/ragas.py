"""Score saved outputs from any RAG system with a local RAGAS judge."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from itertools import chain, islice
from pathlib import Path

# Keep evaluation data local unless the user explicitly configures tracing.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def make_scorers(model: str, base_url: str):
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
    from langchain_core.embeddings import Embeddings
    from langchain_ollama import ChatOllama
    from ragas.embeddings.base import LangchainEmbeddingsWrapper
    from ragas.llms.base import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference, LLMContextRecall
    from ragas.run_config import RunConfig

    class StructuredOllamaJudge(LangchainLLMWrapper):
        """Constrain Ollama output to the schema supplied by each RAGAS prompt."""

        async def agenerate_text(self, prompt, n=1, temperature=None, stop=None, callbacks=None):
            marker = "following schema as specified in JSON Schema:\n"
            text = prompt.to_string()
            if marker not in text:
                return await super().agenerate_text(prompt, n, temperature, stop, callbacks)
            schema, _ = json.JSONDecoder().raw_decode(text.split(marker, 1)[1])
            model = self.langchain_llm.model_copy(update={"format": schema})
            result = await model.agenerate_prompt(prompts=[prompt] * n, stop=stop, callbacks=callbacks)
            result.generations = [[g[0] for g in result.generations]]
            return result

    class ChromaEmbeddings(Embeddings):
        def __init__(self):
            self.encoder = ONNXMiniLM_L6_V2()

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [v.tolist() for v in self.encoder(texts)] if texts else []

        def embed_query(self, text: str) -> list[float]:
            return self.embed_documents([text])[0]

    config = RunConfig(timeout=90, max_retries=1, max_workers=1)
    judge = StructuredOllamaJudge(
        ChatOllama(model=model, base_url=base_url, temperature=0,
                   num_predict=512, num_ctx=8192),
        run_config=config,
    )
    embeddings = LangchainEmbeddingsWrapper(ChromaEmbeddings())
    return {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": ResponseRelevancy(llm=judge, embeddings=embeddings),
        "context_precision": LLMContextPrecisionWithReference(llm=judge),
        "context_recall": LLMContextRecall(llm=judge),
    }


async def score_row(row: dict, scorers: dict, timeout: int = 90, system_name: str | None = None) -> dict:
    from ragas import SingleTurnSample

    result = {"system_name": row.get("system_name") or system_name, "id": row["id"],
              "question": row["question"], "scores": {}, "errors": {}}
    contexts = [p["text"] for p in row.get("retrieved_passages", [])]
    if row.get("error") or row.get("answer") is None or not contexts:
        result["errors"]["input"] = "Answer or retrieved context unavailable."
        return result
    sample = SingleTurnSample(user_input=row["question"], response=row["answer"],
                              retrieved_contexts=contexts, reference=row["gold_answer"])
    for name, scorer in scorers.items():
        try:
            print(f"  Scoring {name}", flush=True)
            value = float(await scorer.single_turn_ascore(sample, timeout=timeout))
            if not math.isfinite(value):
                raise ValueError("RAGAS returned a non-finite score")
            result["scores"][name] = value
        except Exception as error:
            result["scores"][name] = None
            result["errors"][name] = f"{type(error).__name__}: {error}"
    return result


def summarize(rows: list[dict]) -> dict:
    metrics = {}
    for name in METRICS:
        values = [r["scores"][name] for r in rows if r["scores"].get(name) is not None]
        metrics[name] = {"mean": sum(values) / len(values) if values else None,
                         "scored": len(values), "unscored": len(rows) - len(values)}
    return {"questions_recorded": len(rows), "metrics": metrics,
            "questions_with_errors": sum(bool(r["errors"]) for r in rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Evaluation JSONL files")
    parser.add_argument("--system-name", help="System name for older results without system_name")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100, help="Maximum rows, 0 means all")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--metric-timeout", type=int, default=90)
    parser.add_argument("--model", default=os.getenv("RAGAS_JUDGE_MODEL", "llama3.2:3b"))
    parser.add_argument("--ollama-url", default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    args = parser.parse_args()
    if args.limit < 0 or args.offset < 0 or args.metric_timeout < 1 or any(not p.is_file() for p in args.input):
        parser.error("Input files must exist and limit and offset must be nonnegative.")
    summary_path = args.output.with_suffix(".summary.json")
    if args.output.exists() or summary_path.exists():
        parser.error("Output exists. Choose a new path to preserve previous scores.")
    scorers = make_scorers(args.model, args.ollama_url)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        with args.output.open("x", encoding="utf-8") as output, asyncio.Runner() as runner:
            lines = chain.from_iterable(p.read_text(encoding="utf-8").splitlines() for p in args.input)
            stop = args.offset + args.limit if args.limit else None
            for line in islice(lines, args.offset, stop):
                source = json.loads(line)
                if not source.get("system_name") and not args.system_name:
                    raise ValueError("Input lacks system_name. Supply --system-name for legacy results.")
                row = runner.run(score_row(source, scorers, args.metric_timeout, args.system_name))
                rows.append(row)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                print(f"[{len(rows)}] {row['id']} errors={len(row['errors'])}", flush=True)
    finally:
        systems = sorted({r["system_name"] for r in rows})
        summary = {"settings": {"input": [str(p) for p in args.input], "model": args.model,
                                "ollama_url": args.ollama_url, "offset": args.offset, "limit": args.limit,
                                "embedding": "Chroma ONNX all-MiniLM-L6-v2", "ragas": "0.3.9",
                                "metric_timeout_seconds": args.metric_timeout},
                   "systems": {name: summarize([r for r in rows if r["system_name"] == name]) for name in systems},
                   "questions_recorded": len(rows)}
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
