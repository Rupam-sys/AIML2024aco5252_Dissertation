"""Produce paired comparison figures for the token-aware study."""
import json
from pathlib import Path

from rag_bandit import golden_plots as plot


def make_report(result, root: Path):
    plot.NAMES = {"naive_rag": "Naive RAG", "token_bandit": "Token-aware Thompson Bandit"}
    plot.COLORS = {"naive_rag": "#2266ad", "token_bandit": "#087f75"}
    folder = root / "plots"
    folder.mkdir(exist_ok=True)
    plot.bars(result, [("exact_match", "Exact Match"), ("f1", "Answer F1"),
                       ("supporting_fact_recall", "Supporting recall")],
              "Standard metrics", folder / "standard_metrics.png")
    plot.bars(result, [("ragas_faithfulness", "Faithfulness"), ("ragas_answer_relevancy", "Answer relevancy"),
                       ("ragas_context_precision", "Context precision"), ("ragas_context_recall", "Context recall")],
              "RAGAS metrics", folder / "ragas_metrics.png")
    plot.cost_plot(result, folder / "quality_vs_cost.png")
    lines = ["# Token-aware contextual Thompson Bandit — held-out evaluation", "",
             "150 matched held-out questions. Policies are frozen during evaluation. "
             "RAGAS uses the first 75 questions per system, with paired means per metric.", "",
             "| Metric | Naive RAG | Token-aware Bandit | Paired n |",
             "|---|---:|---:|---:|"]
    for key in ("exact_match", "f1", "supporting_fact_recall", "pipeline_seconds", "total_tokens",
                "ragas_faithfulness", "ragas_answer_relevancy", "ragas_context_precision", "ragas_context_recall"):
        m = result["metrics"][key]
        values = ["—" if m["means"][n] is None else f'{m["means"][n]:.4f}' for n in plot.NAMES]
        lines.append(f"| {key} | {values[0]} | {values[1]} | {m['questions']} |")
    lines += ["", f"Route counts — {result['routes']}.", "",
              "Token counts include generation, review and any corrective calls. "
              "Time includes retrieval and enabled processing. RAGAS failures remain unscored. "
              "The development quality tolerances are selection rules, and held-out quality may differ.",
              "", "## RAGAS coverage", "", f"```json\n{json.dumps(result['ragas_coverage'], indent=2)}\n```",
              "", "![Standard metrics](plots/standard_metrics.png)", "",
              "![RAGAS metrics](plots/ragas_metrics.png)", "",
              "![Quality versus cost](plots/quality_vs_cost.png)", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")
