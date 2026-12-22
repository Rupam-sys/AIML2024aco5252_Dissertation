"""Render the matched Naive RAG and token-aware ablation comparison."""
import json
from pathlib import Path

from rag_bandit import golden_plots as plot


def make_report(result, root: Path):
    plot.NAMES = {"naive_rag": "Naive RAG", "bandit_only": "Only Bandit",
                  "bandit_adversarial": "Adversarial → Bandit"}
    plot.COLORS = {"naive_rag": "#2266ad", "bandit_only": "#087f75", "bandit_adversarial": "#7651a5"}
    folder = root / "plots"
    folder.mkdir(exist_ok=True)
    plot.bars(result, [("exact_match", "Exact Match"), ("f1", "Answer F1"),
                       ("supporting_fact_recall", "Supporting recall")],
              "Standard metrics", folder / "standard_metrics.png")
    plot.bars(result, [("ragas_faithfulness", "Faithfulness"), ("ragas_answer_relevancy", "Answer relevancy"),
                       ("ragas_context_precision", "Context precision"), ("ragas_context_recall", "Context recall")],
              "RAGAS metrics", folder / "ragas_metrics.png")
    plot.cost_plot(result, folder / "quality_vs_cost.png")
    lines = ["# Token-aware contextual Thompson Bandit — ablation evaluation", "",
             "150 matched held-out questions. Policies remain frozen during evaluation. "
             "RAGAS uses 50 common questions per system, before metric failures.", "",
             "| Metric | Naive RAG | Only Bandit | Adversarial → Bandit | Paired n |",
             "|---|---:|---:|---:|---:|"]
    for key in ("exact_match", "f1", "supporting_fact_recall", "pipeline_seconds", "total_tokens",
                "ragas_faithfulness", "ragas_answer_relevancy", "ragas_context_precision", "ragas_context_recall"):
        metric = result["metrics"][key]
        values = ["—" if metric["means"][n] is None else f'{metric["means"][n]:.4f}' for n in plot.NAMES]
        lines.append(f"| {key} | " + " | ".join(values) + f" | {metric['questions']} |")
    lines += ["", "## Route counts", "", f"```json\n{json.dumps(result['routes'], indent=2)}\n```",
              "", "## RAGAS coverage", "", f"```json\n{json.dumps(result['ragas_coverage'], indent=2)}\n```",
              "", "Tokens include all generation and enabled review calls. The adversarial route "
              "may regenerate once when the reviewer reports findings. No verifier or full proposed "
              "method is evaluated. Local load affects timing. RAGAS failures remain unscored.",
              "", "![Standard metrics](plots/standard_metrics.png)", "",
              "![RAGAS metrics](plots/ragas_metrics.png)", "",
              "![Quality versus cost](plots/quality_vs_cost.png)", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")
