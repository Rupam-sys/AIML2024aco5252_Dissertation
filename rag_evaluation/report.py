"""Create a PDF and PNG report for any saved RAG evaluation."""

import argparse
import json
import math
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


STANDARD = (("exact_match", "Exact Match"), ("f1", "Answer F1"),
            ("supporting_fact_recall", "Supporting-fact recall"))
RAGAS = (("faithfulness", "Faithfulness"), ("answer_relevancy", "Answer relevancy"),
         ("context_precision", "Context precision"), ("context_recall", "Context recall"))


def read_records(paths):
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    if not line.endswith("\n"):
                        print(f"Skipping incomplete final line in {path}")
                        continue
                    raise ValueError(f"Invalid JSON in {path}, line {number}")


def collect(system, runs, ragas):
    records = {}
    for row in read_records(runs):
        if row.get("system_name", system) != system:
            raise ValueError("Run contains a different system name.")
        if row["id"] in records:
            raise ValueError(f"Duplicate run question {row['id']}")
        records[row["id"]] = row
    if not records:
        raise ValueError("No run records found.")
    valid = {qid: row for qid, row in records.items() if not row.get("error")}
    scores = {}
    for row in read_records(ragas):
        if row.get("system_name", system) != system or row["id"] not in valid:
            continue
        if row["id"] in scores:
            raise ValueError(f"Duplicate RAGAS question {row['id']}")
        scores[row["id"]] = row.get("scores", {})

    def mean(values):
        values = [float(v) for v in values if isinstance(v, (float, int)) and math.isfinite(v)]
        return {"mean": sum(values) / len(values) if values else None, "n": len(values)}

    standard = {key: mean(row.get(key) for row in valid.values()) for key, _ in STANDARD}
    ragas_scores = {key: mean(row.get(key) for row in scores.values()) for key, _ in RAGAS}
    efficiency = {key: mean(row.get(key) for row in valid.values()) for key in
                  ("generation_seconds", "retrieval_seconds", "total_tokens")}
    return {"recorded": len(records), "successful": len(valid), "errors": len(records) - len(valid),
            "ragas_records": len(scores), "standard": standard, "ragas": ragas_scores,
            "efficiency": efficiency}


def render_pdf(path, system, data, runs, ragas, title="RAG evaluation report"):
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    import reportlab

    font_dir = Path(reportlab.__file__).parent / "fonts"
    pdfmetrics.registerFont(TTFont("ReportVera", str(font_dir / "Vera.ttf")))
    pdfmetrics.registerFont(TTFont("ReportVeraBold", str(font_dir / "VeraBd.ttf")))
    width, height = A4
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle(f"{title} - {system}")
    ink, muted, pale = "#17283E", "#52677B", "#E6EDF3"
    teal, violet, dark = "#087E83", "#6556B8", "#13283E"

    def box(x, y, w, h, color, radius=0):
        c.setFillColor(HexColor(color))
        if radius:
            c.roundRect(x, height - y - h, w, h, radius, stroke=0, fill=1)
        else:
            c.rect(x, height - y - h, w, h, stroke=0, fill=1)

    def label(x, y, text, size=10, color=ink, bold=False, max_width=None):
        font = "ReportVeraBold" if bold else "ReportVera"
        text = str(text)
        if max_width:
            while text and pdfmetrics.stringWidth(text, font, size) > max_width:
                text = text[:-2].rstrip() + "…" if not text.endswith("…") else text[:-2] + "…"
        c.setFont(font, size)
        c.setFillColor(HexColor(color))
        c.drawString(x, height - y - size, text)

    def section(y, title, subtitle, color):
        box(42, y + 3, 4, 20, color, 2)
        label(54, y, title, 16, ink, True)
        label(54, y + 24, subtitle, 9, muted)

    def bars(y, definitions, values, color):
        for i, (key, title) in enumerate(definitions):
            yy = y + 34 * i
            item = values[key]
            value = item["mean"]
            label(43, yy, title, 10, ink)
            box(230, yy + 4, 210, 9, pale, 4)
            if value is not None and value > 0:
                box(230, yy + 4, 210 * min(1, value), 9, color, 4)
            label(450, yy, f"{value:.3f}" if value is not None else "N/A", 10, ink, True)
            label(520, yy, f"n={item['n']}", 9, muted)

    now = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y, %H:%M IST")
    box(0, 0, width, 124, dark)
    box(42, 24, 28, 4, "#52C3BC", 2)
    label(42, 37, title, 23, "#FFFFFF", True, 510)
    label(42, 72, system, 14, "#B8E9E5", True, 500)
    label(42, 98, f"{now}  |  {data['successful']} successful / {data['recorded']} recorded", 9, "#D5E4F0")

    section(145, "Standard metrics", "Mean scores on successful questions · scale 0 to 1", teal)
    bars(197, STANDARD, data["standard"], teal)
    box(42, 302, width - 84, 1, pale)
    section(319, "RAGAS metrics",
            f"{data['ragas_records']} matching RAGAS records · scale usually 0 to 1", violet)
    bars(371, RAGAS, data["ragas"], violet)
    box(42, 510, width - 84, 1, pale)
    section(526, "Efficiency", "Means per successful question", teal)
    cards = (("generation_seconds", "Generation", " s"), ("retrieval_seconds", "Retrieval", " s"),
             ("total_tokens", "Total tokens", ""))
    for i, (key, title, unit) in enumerate(cards):
        x = 42 + i * 172
        item = data["efficiency"][key]
        box(x, 563, 164, 66, "#F0F5F8", 7)
        label(x + 10, 570, title, 9, muted)
        label(x + 10, 586, f"{item['mean']:.2f}{unit}" if item["mean"] is not None else "N/A", 15, ink, True)
        label(x + 10, 611, f"n={item['n']}", 8, muted)

    box(42, 650, width - 84, 1, pale)
    label(42, 663, "Reading this report", 11, ink, True)
    label(42, 684, f"Run errors: {data['errors']}. Missing scores are excluded from each mean.", 9, muted, max_width=510)
    label(42, 701, "RAGAS coverage may be partial. Bars are bounded to the 0-1 display range.", 9, muted, max_width=510)
    label(42, 718, "Check judge settings and run conditions before comparing versions.", 9, muted, max_width=510)
    label(42, 741, "Run: " + ", ".join(p.name for p in runs), 8, muted, max_width=510)
    label(42, 756, "RAGAS: " + (", ".join(p.name for p in ragas) or "not supplied"), 8, muted, max_width=510)
    box(42, 794, width - 84, 1, pale)
    label(42, 804, "Dissertation evaluation", 8, muted)
    label(width - 80, 804, "1 / 1", 8, muted)
    c.showPage()
    c.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-name", required=True)
    parser.add_argument("--display-name", help="Name shown on the report, if different from the run ID")
    parser.add_argument("--title", default="RAG evaluation report")
    parser.add_argument("--run", type=Path, nargs="+", required=True, help="Run JSONL files for this system")
    parser.add_argument("--ragas", type=Path, nargs="*", default=[], help="RAGAS JSONL files")
    parser.add_argument("--output", type=Path, required=True, help="New PDF path; PNG uses the same stem")
    parser.add_argument("--pdf-only", action="store_true")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pdf":
        parser.error("--output must end in .pdf")
    png = args.output.with_suffix(".png")
    if args.output.exists() or (png.exists() and not args.pdf_only):
        parser.error("Output exists. Choose a new filename.")
    if not args.pdf_only and not shutil.which("pdftoppm"):
        parser.error("Install Poppler for PNG export, or use --pdf-only.")
    try:
        data = collect(args.system_name, args.run, args.ragas)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    render_pdf(args.output, args.display_name or args.system_name, data, args.run, args.ragas, args.title)
    if not args.pdf_only:
        subprocess.run(["pdftoppm", "-png", "-singlefile", "-r", "150", str(args.output),
                        str(png.with_suffix(""))], check=True)
    print(args.output)
    if not args.pdf_only:
        print(png)


if __name__ == "__main__":
    main()
