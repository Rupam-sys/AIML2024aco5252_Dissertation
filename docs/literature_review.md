# Literature review — adaptive, cost-aware RAG

## Motivation

Retrieval-augmented generation combines a retriever with a generator. Passing a
fixed number of passages to the generator can consume unnecessary tokens, and
retrieved passages can omit evidence needed for multi-hop questions. The
research problem is to select an appropriate amount of context and optional
review while measuring the resulting answer quality, evidence coverage and
total computational cost.

## Comparison of existing approaches

| Work | Main mechanism | Relevance to this study | Difference to investigate |
|---|---|---|---|
| CRAG, Yan et al. (2024) [1] | Evaluates retrieved content and corrects or supplements it. | Establishes corrective retrieval as a strong comparison. | The local CRAG baseline uses relevance-based correction. The proposed routing study measures total token cost, including review. |
| Self-RAG, Asai et al. (2024) [2] | Trains a model to retrieve and critique using reflection tokens. | Demonstrates learned retrieval and critique. | This study uses a separate contextual routing policy and a fixed generator. |
| Adaptive-RAG, Jeong et al. (2024) [3] | Selects among QA strategies according to question complexity. | Establishes query-dependent strategy selection. | The proposed policy also uses retrieval-side features and sampled reward estimates. |
| RECOMP, Xu et al. (2024) [4] | Compresses retrieved context and can omit unhelpful context. | Establishes context reduction as a token-saving approach. | The present short route selects passages rather than training a compressor. |
| MBA-RAG, Tang et al. (2025) [5] | Uses a multi-armed bandit and an accuracy–cost reward for retrieval strategy selection. | The closest bandit-based comparison. Its published algorithm uses epsilon-greedy exploration. | This study tests linear contextual Thompson sampling, measured total tokens and conditional adversarial review. These design differences require empirical comparison. |
| Safe Adaptive Context / TACER, Lopez et al. (2026) [6] | Routes between compact and broader evidence using retrieval-side and evidence-coverage signals. | Particularly close to the proposed pre-generation context routing. | The study adds a learned Thompson policy and a conditional review route. Check whether these additions improve the quality–cost trade-off under matched conditions. |
| AB-RAG (2026 preprint) [7] | Uses confidence signals to stop or retrieve again under a retrieval budget. | Connects adaptive retrieval with budget control. | It uses answer-confidence feedback; the current router chooses a route before generation. |
| When Should Active RAG Retrieve? (2026 preprint) [8] | Studies utility, calibration and cost under budget-aware evaluation. | Highlights the need to compare realized budgets and router overhead. | Its evaluation principles motivate reporting actual tokens and matched quality alongside route decisions. |

Linear contextual Thompson sampling is an established algorithmic family [9].
Its use here is an implementation choice. RAGAS [10] provides complementary
faithfulness, relevance and context metrics, while HotpotQA answer EM, F1 and
supporting-fact recall give reference-based measures.

## Research question and scope

Can a lightweight contextual Thompson policy select compact context or
conditional review so that total token use decreases while answer quality and
supporting evidence remain within prespecified tolerances?

The current implementation retrieves five passages, computes question and
retrieval features, and selects a route before generation. The short route
uses two passages, the standard route uses five, and the adversarial route
adds review and can regenerate once when findings are reported. The two
ablation policies allow short/standard routes and short/standard/adversarial
routes respectively. The full verifier-based method is outside the current
ablation experiment.

Training replays recorded route outcomes with Thompson selection and updates
the selected route. Development data select a reward penalty and conservative
margin under quality tolerances. Held-out policies are frozen. The reward
includes answer and evidence gains, measured token differences and harm.
The study counts tokens spent by review and regeneration.

## Evaluation and limitations

Use the same held-out questions, corpus, generator and retrieval settings for
all systems. Report EM, F1, supporting-fact recall, RAGAS scores with paired
coverage, total prompt and completion tokens, latency, and route frequencies.
Compare against Naive RAG and CRAG, and include the bandit-only and
adversarial-bandit ablations. Add a fixed top-two baseline and a simple
retrieval-score gate to test whether learning improves on simpler routing.
Report training cost separately from inference cost. Examine failures,
reviewer usefulness and sensitivity to reward weights and random seeds.

A controlled evaluation on additional datasets and stronger models would
help assess generalization. The initial HotpotQA results are exploratory.
The earlier pilot found no established F1 gain for the bandits and substantial
overhead from always-on adversarial review. Conditional review is a hypothesis
to test. A novelty claim requires a closer full-text comparison, especially
with MBA-RAG and TACER, and should remain provisional.

## References

1. Yan et al. *Corrective Retrieval Augmented Generation*. 2024.
   https://arxiv.org/abs/2401.15884
2. Asai et al. *Self-RAG: Learning to Retrieve, Generate, and Critique through
   Self-Reflection*. ICLR 2024. https://arxiv.org/abs/2310.11511
3. Jeong et al. *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large
   Language Models through Question Complexity*. NAACL 2024.
   https://aclanthology.org/2024.naacl-long.389/
4. Xu et al. *RECOMP: Improving Retrieval-Augmented LMs with Context
   Compression and Selective Augmentation*. ICLR 2024.
   https://proceedings.iclr.cc/paper_files/paper/2024/hash/bda88ed2892f5e61c9a9bf215c566913-Abstract-Conference.html
5. Tang et al. *MBA-RAG: a Bandit Approach for Adaptive Retrieval-Augmented
   Generation through Question Complexity*. COLING 2025.
   https://aclanthology.org/2025.coling-main.218/
6. Lopez et al. *Safe Adaptive Context and TACER: Task-Aware Evidence Routing
   for Token-Efficient Retrieval-Augmented Generation*. GroundLM 2026.
   https://aclanthology.org/2026.groundlm-1.33/
7. *AB-RAG: Adaptive Budgeted Retrieval-Augmented Generation for Reliable
   Question Answering*. 2026 preprint. https://arxiv.org/abs/2606.29090
8. *When Should Active RAG Retrieve? A Budget-Aware Evaluation of Utility,
   Calibration, and Cost*. 2026 preprint. https://arxiv.org/abs/2607.24010
9. Agrawal and Goyal. *Thompson Sampling for Contextual Bandits with Linear
   Payoffs*. 2013. https://proceedings.mlr.press/v28/agrawal13.pdf
10. Es et al. *RAGAs: Automated Evaluation of Retrieval Augmented Generation*.
    https://arxiv.org/abs/2309.15217
