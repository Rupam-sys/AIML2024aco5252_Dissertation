# Matched 150-question RAG ablation comparison

Naive RAG and CRAG results are reused from the existing pilot. The two Bandit systems use the newly tuned frozen policies. All standard metrics use the same 150 questions. RAGAS scoring is deferred.

| Metric | Naive RAG | CRAG | Only Bandit | Adversarial → Bandit | Paired n |
|---|---:|---:|---:|---:|---:|
| exact_match | 0.1400 | 0.1533 | 0.1800 | 0.1200 | 150 |
| f1 | 0.2151 | 0.2178 | 0.2544 | 0.1995 | 150 |
| supporting_fact_recall | 0.5804 | 0.2771 | 0.5604 | 0.5804 | 150 |
| pipeline_seconds | 3.4577 | 8.8513 | 5.5137 | 7.2508 | 150 |
| total_tokens | 714.3933 | 1210.9333 | 598.5867 | 708.4333 | 150 |

RAGAS was not run, per request. This compares the new ablation policies with the original Naive RAG and CRAG generations, not a newly repeated baseline run.

![Standard metrics](plots/standard_metrics.png)

![Quality versus cost](plots/quality_vs_cost.png)
