# Mid-semester report — Preliminary RAG observations

## Study design

The study compares Naive RAG, corrective RAG (CRAG), a Bandit-only ablation, an adversarial-to-Bandit ablation, and the full adversarial-to-verifier-to-Bandit method. The Bandit policies were trained by replaying recorded action outcomes on 500 HotpotQA training questions. A separate 200-question development set was used to select common reward weights. The 7,405-question validation set is planned for later golden evaluation. The earlier pilot already used part of it.

## Naive RAG and CRAG — matched validation pilot

Both systems were evaluated on the same 100 validation questions.

| Metric | Naive RAG | CRAG |
|---|---:|---:|
| Exact Match | 22.00% | 26.00% |
| Answer F1 | 29.60% | 32.57% |
| Supporting-fact recall | 61.08% | 31.17% |
| Mean tokens/question | 663.27 | 1186.08 |
| Retrieval + generation time/question | 2.71s | 21.78s |

CRAG increased F1 by 2.96 percentage points while supporting-fact recall fell by 29.92 points. The recorded token and time costs were higher. Timing is sensitive to local machine load.

| RAGAS metric | Naive RAG | CRAG | Paired questions |
|---|---:|---:|---:|
| Faithfulness | 0.568 | 0.442 | 76 |
| Answer relevancy | 0.288 | 0.227 | 80 |
| Context precision | 0.771 | 0.717 | 80 |
| Context recall | 0.720 | 0.667 | 50 |

RAGAS means use the questions scored for both systems for each metric. Unscored questions and the local judge limit interpretation.

## Bandit variants — development-set replay

These results use the same 200 development questions for all variants. The selected policies were scored by replaying recorded action outcomes. These questions also selected the reward weights, so the estimates are exploratory.

| System | EM | F1 | Supporting-fact recall | Mean action cost units |
|---|---:|---:|---:|---:|
| Initial RAG answer (cached) | 20.50% | 27.78% | 59.04% | 0.000 |
| Only Bandit | 21.00% | 28.42% | 59.21% | 0.175 |
| Adversarial → Bandit | 21.00% | 28.42% | 59.21% | 0.175 |
| Adversarial → Verifier → Bandit | 21.50% | 28.21% | 59.54% | 0.280 |

The selected weights were α=1.0, β=0.3, λ=0.15, γ=0.2. Cost units represent fixed action penalties and exclude the overhead of review and verification. They cannot establish total runtime efficiency.

The reviewer recorded no findings on 200/200 development questions. The Only Bandit and adversarial variants therefore received identical feature vectors in this replay and produced identical results. The full method had higher evidence recall and slightly lower F1 than those two variants. The verifier fell back to an uncertain verdict after invalid output on 29/200 questions. Its independent verdict requires further analysis.

## Interpretation and next steps

The validation pilot and development replay use different questions and different indexes. Their numbers cannot establish a five-system ranking. The cached initial answer is a reference within the development replay.

For a matched comparison, run all five frozen systems on the same golden questions with the shared experiment index. Report EM, F1, supporting-fact recall, RAGAS with paired coverage, measured end-to-end latency, tokens, action counts and review failures. Include verifier and reviewer overhead. Analyze whether the reviewer produces useful findings and whether any gains persist on the golden set.

## Sources

- output/evaluation/naive_vs_crag_100.json
- output/policy_study/tuned/tuning.json
- output/policy_study/dev_outcomes.jsonl
- output/policy_study/tuned/*.policy.json
