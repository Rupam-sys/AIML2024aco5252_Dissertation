"""Plot matched Naive RAG and CRAG pilot quality against measured costs."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("output/evaluation/naive_vs_crag_standard_100.json"))
    parser.add_argument("--output", type=Path, default=Path("output/plots/quality_vs_cost_naive_crag_100.png"))
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    m = data["metrics"]
    systems = [("dense_v1", "Naive RAG", "#1769aa"), ("crag_local_v1", "CRAG", "#c45a18")]
    font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
    def font(size):
        try:
            return ImageFont.truetype(font_path, size)
        except OSError:
            return ImageFont.truetype("DejaVuSans.ttf", size)
    im = Image.new("RGB", (1600, 790), "#f5f7fa")
    d = ImageDraw.Draw(im)
    ink, muted, grid = "#172638", "#536477", "#dce3eb"
    d.text((55, 30), "Quality vs computational cost", font=font(43), fill=ink)
    d.text((57, 87), f"HotpotQA validation pilot  |  {data['common_successful_questions']} matched questions",
           font=font(23), fill=muted)
    def panel(box, title, xlabel, xmax, ticks, cost, fmt):
        left, top, right, bottom = box
        d.rounded_rectangle((left, top, right, bottom), radius=18, fill="white", outline=grid, width=2)
        d.text((left+25, top+20), title, font=font(27), fill=ink)
        x0, y0, x1, y1 = left+75, top+82, right-32, bottom-75
        def xy(x, y):
            return (x0+(x1-x0)*x/xmax, y1-(y1-y0)*y/40)
        for y in (0, 10, 20, 30, 40):
            _, py = xy(0, y)
            d.line((x0, py, x1, py), fill=grid, width=2)
            d.text((x0-13, py), str(y), font=font(19), fill=muted, anchor="rm")
        for x in ticks:
            px, _ = xy(x, 0)
            d.line((px, y0, px, y1), fill=grid, width=1)
            d.text((px, y1+12), str(x), font=font(18), fill=muted, anchor="mt")
        d.line((x0, y0, x0, y1, x1, y1), fill=muted, width=2)
        d.text(((x0+x1)/2, bottom-19), xlabel, font=font(21), fill=ink, anchor="ms")
        d.text((x0+8, y0-26), "F1 (%)", font=font(16), fill=muted)
        for key, label, color in systems:
            x = cost(key)
            y = m["f1"]["means"][key]*100
            px, py = xy(x, y)
            d.ellipse((px-9, py-9, px+9, py+9), fill=color, outline="white", width=2)
            text = f"{label}  {y:.1f}% | {fmt(x)}"
            # Keep labels inside the chart and separate from the markers.
            width = d.textlength(text, font=font(19))
            tx = min(max(px-width/2, x0+4), x1-width-4)
            ty = py-34 if key == "crag_local_v1" else py+15
            d.text((tx, ty), text, font=font(19), fill=color)
    panel((45, 140, 785, 685), "Token cost", "Mean tokens / question", 1400,
          (0, 350, 700, 1050, 1400), lambda k: m["total_tokens"]["means"][k], lambda x: f"{x:,.0f}")
    panel((815, 140, 1555, 685), "Measured time", "Retrieval + generation (seconds)", 25,
          (0, 5, 10, 15, 20, 25),
          lambda k: m["retrieval_seconds"]["means"][k]+m["generation_seconds"]["means"][k],
          lambda x: f"{x:.1f}s")
    d.text((55, 712), "Source  ·  naive_vs_crag_standard_100.json", font=font(18), fill=muted)
    d.text((55, 741), "Timing reflects the recorded local runs. Higher F1 is better. Lower cost is better.",
           font=font(18), fill=muted)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    im.save(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
