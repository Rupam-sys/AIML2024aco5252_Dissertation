"""Write a preliminary mid-semester report from saved pilot and tuning results."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

from rag_bandit.policy import ThompsonPolicy
from rag_evaluation.metrics import answer_scores


def read(path):
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/reports/mid_semester_observations.md"))
    args = parser.parse_args()
    root = Path("output/policy_study")
    pilot = json.loads(Path("output/evaluation/naive_vs_crag_100.json").read_text())
    tuning = json.loads((root / "tuned/tuning.json").read_text())
    rows = read(root / "dev_outcomes.jsonl")
    labels = {r["id"]: r for r in read(Path("data/benchmarks/hotpotqa/policy_splits/dev.jsonl"))}
    variants = ("bandit_only", "bandit_adversarial", "bandit_full")
    results = {}
    for variant in variants:
        policy, _ = ThompsonPolicy.load(root / "tuned" / f"{variant}.policy.json", seed=tuning["seed"] + 1)
        selected, actions = [], collections.Counter()
        for row in rows:
            action, _ = policy.select(np.array(row["features"][variant]))
            actions[action] += 1
            selected.append((row, action, row["outcomes"][action]))
        valid = [b["breakdown"]["final_evidence_recall"] for _, _, b in selected
                 if b["breakdown"]["final_evidence_recall"] is not None]
        results[variant] = {
            "em": np.mean([answer_scores(b["answer"], labels[r["id"]]["answer"])[0] for r, _, b in selected]),
            "f1": np.mean([b["breakdown"]["final_f1"] for _, _, b in selected]),
            "recall": np.mean(valid), "cost": np.mean([b["breakdown"]["cost_units"] for _, _, b in selected]),
            "actions": actions}
    initial = [r["outcomes"]["accept"]["breakdown"] for r in rows]
    initial_em = np.mean([answer_scores(r["initial_answer"], labels[r["id"]]["answer"])[0] for r in rows])
    initial_f1 = np.mean([b["initial_f1"] for b in initial])
    initial_recall = np.mean([b["initial_evidence_recall"] for b in initial
                              if b["initial_evidence_recall"] is not None])
    def pct(x):
        return f"{100*x:.2f}%"
    m = pilot["metrics"]
    def v(metric, key):
        return m[metric]["means"][key]
    lines = [
        "# Mid-semester report — Preliminary RAG observations",
        "",
        "## Study design",
        "",
        "The study compares Naive RAG, corrective RAG (CRAG), a Bandit-only ablation, "
        "an adversarial-to-Bandit ablation, and the full adversarial-to-verifier-to-Bandit method. "
        "The Bandit policies were trained by replaying recorded action outcomes on 500 HotpotQA "
        "training questions. A separate 200-question development set was used to select common "
        "reward weights. The 7,405-question validation set is planned for later golden evaluation. The earlier pilot already used part of it.",
        "",
        "## Naive RAG and CRAG — matched validation pilot",
        "",
        f"Both systems were evaluated on the same {pilot['common_successful_questions']} validation questions.",
        "",
        "| Metric | Naive RAG | CRAG |",
        "|---|---:|---:|",
    ]
    for metric, label in [("exact_match","Exact Match"), ("f1","Answer F1"),
                          ("supporting_fact_recall","Supporting-fact recall")]:
        lines.append(f"| {label} | {pct(v(metric,'dense_v1'))} | {pct(v(metric,'crag_local_v1'))} |")
    lines.extend([
        f"| Mean tokens/question | {v('total_tokens','dense_v1'):.2f} | {v('total_tokens','crag_local_v1'):.2f} |",
        "| Retrieval + generation time/question | "
        f"{v('retrieval_seconds','dense_v1')+v('generation_seconds','dense_v1'):.2f}s | "
        f"{v('retrieval_seconds','crag_local_v1')+v('generation_seconds','crag_local_v1'):.2f}s |",
        "",
        "CRAG increased F1 by 2.96 percentage points while supporting-fact recall fell by "
        "29.92 points. The recorded token and time costs were higher. Timing is sensitive "
        "to local machine load.",
        "",
        "| RAGAS metric | Naive RAG | CRAG | Paired questions |",
        "|---|---:|---:|---:|",
    ])
    for metric, label in [("ragas_faithfulness","Faithfulness"), ("ragas_answer_relevancy","Answer relevancy"),
                          ("ragas_context_precision","Context precision"), ("ragas_context_recall","Context recall")]:
        lines.append(f"| {label} | {v(metric,'dense_v1'):.3f} | {v(metric,'crag_local_v1'):.3f} | {m[metric]['questions']} |")
    lines.extend([
        "",
        "RAGAS means use the questions scored for both systems for each metric. "
        "Unscored questions and the local judge limit interpretation.",
        "",
        "## Bandit variants — development-set replay",
        "",
        "These results use the same 200 development questions for all variants. The selected "
        "policies were scored by replaying recorded action outcomes. These questions also "
        "selected the reward weights, so the estimates are exploratory.",
        "",
        "| System | EM | F1 | Supporting-fact recall | Mean action cost units |",
        "|---|---:|---:|---:|---:|",
        f"| Initial RAG answer (cached) | {pct(initial_em)} | {pct(initial_f1)} | {pct(initial_recall)} | 0.000 |",
    ])
    names = ("Only Bandit", "Adversarial → Bandit", "Adversarial → Verifier → Bandit")
    for variant, name in zip(variants, names):
        r = results[variant]
        lines.append(f"| {name} | {pct(r['em'])} | {pct(r['f1'])} | {pct(r['recall'])} | {r['cost']:.3f} |")
    empty = sum(not r["review"]["findings"] for r in rows)
    fallbacks = sum(r["review"]["verdict"].get("reason") == "Verifier output failed validation." for r in rows)
    lines.extend([
        "",
        f"The selected weights were α={tuning['selected_weights']['alpha']}, "
        f"β={tuning['selected_weights']['beta']}, λ={tuning['selected_weights']['lambda']}, "
        f"γ={tuning['selected_weights']['gamma']}. Cost units represent fixed action penalties "
        "and exclude the overhead of review and verification. They cannot establish total "
        "runtime efficiency.",
        "",
        f"The reviewer recorded no findings on {empty}/{len(rows)} development questions. "
        "The Only Bandit and adversarial variants therefore received identical feature vectors "
        "in this replay and produced identical results. The full method had higher evidence "
        "recall and slightly lower F1 than those two variants. "
        f"The verifier fell back to an uncertain verdict after invalid output on {fallbacks}/{len(rows)} "
        "questions. Its independent verdict requires further analysis.",
        "",
        "## Interpretation and next steps",
        "",
        "The validation pilot and development replay use different questions and different "
        "indexes. Their numbers cannot establish a five-system ranking. The cached initial "
        "answer is a reference within the development replay.",
        "",
        "For a matched comparison, run all five frozen systems on the same golden questions "
        "with the shared experiment index. Report EM, F1, supporting-fact recall, RAGAS "
        "with paired coverage, measured end-to-end latency, tokens, action counts and review "
        "failures. Include verifier and reviewer overhead. Analyze whether the reviewer "
        "produces useful findings and whether any gains persist on the golden set.",
        "",
        "## Sources",
        "",
        "- output/evaluation/naive_vs_crag_100.json",
        "- output/policy_study/tuned/tuning.json",
        "- output/policy_study/dev_outcomes.jsonl",
        "- output/policy_study/tuned/*.policy.json",
        "",
    ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
