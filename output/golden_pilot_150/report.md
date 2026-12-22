# Golden evaluation — 150 matched questions

Policies are frozen. Standard metrics use 150 matched questions. RAGAS uses 150 system-question pairs, with 37 common questions before metric failures.

| Metric | Naive RAG | CRAG | Only Bandit | Adversarial → Bandit | Paired n |
|---|---:|---:|---:|---:|---:|
| exact_match | 0.1400 | 0.1533 | 0.1400 | 0.1400 | 150 |
| f1 | 0.2151 | 0.2178 | 0.2016 | 0.2051 | 150 |
| supporting_fact_recall | 0.5804 | 0.2771 | 0.5838 | 0.5838 | 150 |
| pipeline_seconds | 3.4577 | 8.8513 | 4.0527 | 10.6095 | 150 |
| total_tokens | 714.3933 | 1210.9333 | 797.2000 | 1600.8533 | 150 |
| ragas_faithfulness | 0.7191 | 0.4660 | 0.7302 | 0.6821 | 27 |
| ragas_answer_relevancy | 0.2579 | 0.2275 | 0.2354 | 0.2546 | 30 |
| ragas_context_precision | 0.7904 | 0.6833 | 0.7737 | 0.7737 | 30 |
| ragas_context_recall | 0.7321 | 0.5000 | 0.7776 | 0.7776 | 22 |

## RAGAS coverage

- Naive RAG — {'faithfulness': 36, 'answer_relevancy': 38, 'context_precision': 38, 'context_recall': 28}
- CRAG — {'faithfulness': 31, 'answer_relevancy': 31, 'context_precision': 31, 'context_recall': 30}
- Only Bandit — {'faithfulness': 35, 'answer_relevancy': 37, 'context_precision': 37, 'context_recall': 28}
- Adversarial → Bandit — {'faithfulness': 35, 'answer_relevancy': 37, 'context_precision': 37, 'context_recall': 27}

Latency reflects local machine load. RAGAS judge failures remain unscored. Review the paired counts before interpreting differences.

![Standard metrics](plots/standard_metrics.png)

![RAGAS metrics](plots/ragas_metrics.png)

![Quality versus cost](plots/quality_vs_cost.png)
