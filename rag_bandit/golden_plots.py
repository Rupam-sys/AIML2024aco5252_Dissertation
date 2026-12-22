"""Render comparison figures and a readable summary from paired golden metrics."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

NAMES = {"naive_rag": "Naive RAG", "crag": "CRAG", "bandit_only": "Only Bandit",
         "bandit_adversarial": "Adversarial → Bandit"}
COLORS = dict(zip(NAMES, ("#2266ad", "#c05b23", "#087f75", "#7651a5")))
INK, MUTED, GRID = "#182b40", "#526578", "#dce4ec"


def font(size):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except OSError:
        return ImageFont.truetype("DejaVuSans.ttf", size)


def canvas(title, subtitle, height):
    im = Image.new("RGB", (1500, height), "#f5f7fa")
    d = ImageDraw.Draw(im)
    d.text((45, 22), title, font=font(39), fill=INK)
    d.text((47, 76), subtitle, font=font(21), fill=MUTED)
    return im, d


def legend(d, y):
    for i, (key, name) in enumerate(NAMES.items()):
        x = 48 + i * 360
        d.rounded_rectangle((x, y, x+19, y+19), radius=4, fill=COLORS[key])
        d.text((x+28, y-2), name, font=font(20), fill=INK)


def bars(result, metrics, title, path):
    height = 170 + len(metrics) * 155
    im, d = canvas(title, "HotpotQA • paired means • sample counts shown per metric", height)
    legend(d, 116)
    x0, x1 = 360, 1390
    for j, (key, label) in enumerate(metrics):
        top = 165 + j * 155
        metric = result["metrics"][key]
        d.text((45, top+3), label, font=font(23), fill=INK)
        d.text((45, top+34), f"n = {metric['questions']}", font=font(17), fill=MUTED)
        for i in range(5):
            x = x0 + (x1-x0)*i/4
            d.line((x, top, x, top+121), fill=GRID, width=1)
        for i, system in enumerate(NAMES):
            value = metric["means"][system]
            if value is None:
                continue
            y = top + i*29
            x = x0 + (x1-x0)*max(0, min(1, value))
            d.rounded_rectangle((x0, y+2, max(x0+1, x), y+23), radius=4, fill=COLORS[system])
            d.text((x+7, y+1), f"{value:.3f}", font=font(17), fill=INK)
    for i in range(5):
        x = x0 + (x1-x0)*i/4
        d.text((x, height-28), f"{i/4:.2f}", font=font(17), fill=MUTED, anchor="mm")
    im.save(path)


def cost_plot(result, path):
    im, d = canvas("Quality versus cost", "HotpotQA • matched golden evaluation • F1 higher is better", 750)
    legend(d, 115)
    metrics = result["metrics"]
    for box, key, title, unit in [((45, 165, 735, 690), "total_tokens", "Token cost", "Tokens / question"),
                                  ((765, 165, 1455, 690), "pipeline_seconds", "Elapsed time", "Seconds / question")]:
        l, t, r, b = box
        d.rounded_rectangle(box, radius=15, fill="white", outline=GRID, width=2)
        d.text((l+22, t+15), title, font=font(26), fill=INK)
        x0, x1, y0, y1 = l+72, r-30, t+83, b-65
        values = [metrics[key]["means"][s] for s in NAMES]
        xmax = max([v for v in values if v is not None] or [1]) * 1.2 or 1
        ymax = min(1, max([v for v in metrics["f1"]["means"].values() if v is not None] or [0.5]) * 1.25)
        for i in range(5):
            x = x0 + (x1-x0)*i/4
            y = y1 - (y1-y0)*i/4
            d.line((x, y0, x, y1), fill=GRID)
            d.line((x0, y, x1, y), fill=GRID)
            d.text((x, y1+9), f"{xmax*i/4:.1f}" if key != "total_tokens" else f"{xmax*i/4:.0f}",
                   font=font(15), fill=MUTED, anchor="mt")
            d.text((x0-8, y), f"{100*ymax*i/4:.0f}%", font=font(15), fill=MUTED, anchor="rm")
        d.text(((x0+x1)/2, b-19), unit, font=font(19), fill=INK, anchor="mm")
        d.text((x0+4, y0-23), "F1", font=font(16), fill=MUTED)
        for i, system in enumerate(NAMES):
            x, y = metrics[key]["means"][system], metrics["f1"]["means"][system]
            if x is None or y is None:
                continue
            px, py = x0+(x1-x0)*x/xmax, y1-(y1-y0)*y/ymax
            rad = 10-i
            d.ellipse((px-rad, py-rad, px+rad, py+rad), fill=COLORS[system], outline="white", width=2)
    d.text((47, 711), "Elapsed time includes retrieval, generation and enabled review/action stages. Local load affects timing.",
           font=font(18), fill=MUTED)
    im.save(path)


def make_plots(result, root: Path):
    folder = root / "plots"
    folder.mkdir(exist_ok=True)
    bars(result, [("exact_match", "Exact Match"), ("f1", "Answer F1"),
                  ("supporting_fact_recall", "Supporting recall")],
         "Standard metrics", folder / "standard_metrics.png")
    bars(result, [("ragas_faithfulness", "Faithfulness"), ("ragas_answer_relevancy", "Answer relevancy"),
                  ("ragas_context_precision", "Context precision"), ("ragas_context_recall", "Context recall")],
         "RAGAS metrics", folder / "ragas_metrics.png")
    cost_plot(result, folder / "quality_vs_cost.png")
    lines = ["# Golden evaluation — 150 matched questions", "",
             "Policies are frozen. Standard metrics use 150 matched questions. RAGAS uses 150 system-question pairs, with 37 common questions before metric failures.", "",
             "| Metric | " + " | ".join(NAMES.values()) + " | Paired n |",
             "|---|" + "---:|" * 5]
    for key, metric in result["metrics"].items():
        if key not in ("exact_match", "f1", "supporting_fact_recall", "total_tokens", "pipeline_seconds") and not key.startswith("ragas_"):
            continue
        vals = ["—" if metric["means"][s] is None else f"{metric['means'][s]:.4f}" for s in NAMES]
        lines.append("| " + key + " | " + " | ".join(vals) + f" | {metric['questions']} |")
    lines += ["", "## RAGAS coverage", ""]
    for system, counts in result["ragas_coverage"].items():
        lines.append(f"- {NAMES[system]} — {counts}")
    lines += ["", "Latency reflects local machine load. RAGAS judge failures remain unscored. "
              "Review the paired counts before interpreting differences.", "",
              "![Standard metrics](plots/standard_metrics.png)", "",
              "![RAGAS metrics](plots/ragas_metrics.png)", "",
              "![Quality versus cost](plots/quality_vs_cost.png)", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")
