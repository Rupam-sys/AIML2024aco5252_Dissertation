# Dissertation RAG evaluation

## Contextual Thompson sampling and ablations

The optional `rag_bandit` pipeline selects accept, retrieve more, reformulate or
regenerate after the initial answer. A disjoint linear Gaussian Thompson
policy samples one reward model per action using query, evidence and answer
features. The configurations share the same feature layout and action set.

| Configuration | Adversarial reviewer | Verifier |
| --- | --- | --- |
| `configs/bandit_only.json` | Off | Off |
| `configs/bandit_adversarial.json` | On | Off |
| `configs/bandit_full.json` | On | On |

Train each policy on the same labelled training questions. Only the selected
action receives a reward. The reward is

```text
R = alpha * (F1_final - F1_initial)
  + beta * (evidence_recall_final - evidence_recall_initial)
  - lambda * action_cost_units
  - gamma * harm
```

Evidence recall uses the HotpotQA supporting document and sentence IDs.
`harm` is 1 when a corrective action changes an initially exact answer into
an incorrect one. If no valid supporting facts are available, the evidence
term is omitted and the recall values are null. The default weights are
`alpha=1.0`, `beta=0.3`, `lambda=0.05` and `gamma=0.2`. Adjust them under
`reward_weights` in each configuration using development data. Action cost
units approximate extra work and are separate from measured wall time and
token usage. The training log records the chosen action, sampled scores and
reward breakdown. Evaluation records the same breakdown after the decision.
Evaluation
loads a frozen policy and never uses gold answers to choose actions.

Policies trained with the previous reward are incompatible. Train new
policies with fresh output filenames or move the old policy and log files
before running the commands below.

For a quick pilot with the available validation labels, use the first 100
questions for training and evaluate from offset 100. For final experiments,
prefer a separate training split and an untouched evaluation split. The
adapter rejects questions whose normalized text appears in the policy's
training set. Use new output paths for each run.

```powershell
foreach ($name in @("bandit_only", "bandit_adversarial", "bandit_full")) {
  python -m rag_bandit.train `
    --labels data/benchmarks/hotpotqa/validation_gold.jsonl `
    --config "configs/$name.json" --policy "output/policies/$name.json" `
    --log "output/policies/$name.training.jsonl" --limit 100 --seed 42
  if ($LASTEXITCODE -ne 0) { break }
}
```

After training, run the same held-out questions for each configuration

```powershell
foreach ($name in @("bandit_only", "bandit_adversarial", "bandit_full")) {
  python -m rag_evaluation.run `
    --system rag_bandit.adapter:create --system-name $name `
    --config "configs/$name.json" --offset 100 --limit 100 `
    --output "output/evaluation/$name.jsonl"
  if ($LASTEXITCODE -ne 0) { break }
}
```

Use the same offset and limit for Naive RAG and the CRAG-inspired baseline.
The shared runner records initial and final answers, selected actions, review
signals, F1 gain, correction outcomes, timings and token usage. The summary's
correction success rate is the fraction of applied corrections with positive
F1 gain. `corrected_initially_exact` marks corrections to initially exact
answers. The compare command pairs successful question IDs across systems.

The policy seed controls posterior sampling. Ollama generation can still
vary between runs. For stronger conclusions, repeat with multiple seeds,
record model versions and inspect action coverage during training. The
verifier can make mistakes and the same model is used for both review roles
by default. The three configurations measure the incremental value of the
review stages. A separate fixed-rule comparison can isolate the value of
learning the action policy.

## Adversarial review and evidence verification

The optional `rag_verification` pipeline runs after initial answer generation.
The reviewer proposes contradictions, missing support, irrelevant evidence or
ambiguities. The verifier checks the answer against the retrieved passages and
adjudicates each proposed finding. It can dismiss objections or mark them
unresolved. Supported and contradicted verdicts require a verbatim passage
quote with a valid source ID. The quote check confirms provenance only.
The model's judgment can still be wrong.

The pipeline returns findings, a verdict, confirmed issue count, elapsed time
and token usage. It does not change the answer or choose a corrective action.
The planned contextual Thompson sampling policy can consume these signals in a
later stage. No gold answers or supporting-fact labels are sent to the agents.
Both agents use the same local model by default. Separate calls do not guarantee
independent errors. Set `reviewer_model` and `verifier_model` in the configuration
to use different installed models.

With the HotpotQA index and Ollama running, evaluate a small sample using
PowerShell

```powershell
python -m rag_evaluation.run `
  --system rag_verification.adapter:create `
  --system-name verified_v1 --config configs/verification_local.json `
  --limit 10 --output output/evaluation/verified_v1_sample10.jsonl
```

The evaluation records the review under `verification` and reports
`verification_seconds` separately. Token totals include both agents when
Ollama provides usage counts. Invalid structured responses or untraceable
quotes produce an evaluation error. Use a fresh output filename for each run.
Compare the same question IDs with Naive RAG to assess review cost. Answer
quality should be unchanged in principle because this stage only reviews the
initial answer. Evaluate correction gains once the policy is integrated.

## Optional Corrective RAG layer

The existing Naive RAG remains available unchanged when correction is off.
The optional layer in `rag_corrective` evaluates the initial passages with a
local Ollama judge. It uses the highest passage relevance score to choose a
route.

| Route | Default rule | Action |
| --- | --- | --- |
| Correct | score at least 0.7 | Rank and retain relevant initial passages |
| Ambiguous | score from 0.3 to below 0.7 | Keep eligible passages, rewrite the query, retrieve again and rescore |
| Incorrect | score below 0.3 | Discard initial passages, rewrite the query, retrieve again and rescore |

The local version searches the existing Chroma collection again. Wikipedia
search can be enabled separately for weak or ambiguous retrieval. It sends the
rewritten query to Wikipedia and adds relevant results after rescoring. No
external search is made by default. If the initial judge fails, the layer
returns the original passages and records the failure. If correction cannot
find acceptable passages, generation is skipped.

This is a local adaptation of [Corrective RAG](https://arxiv.org/abs/2401.15884).
The thresholds are initial settings to tune on development data. The judge
runs on every query when correction is enabled, while additional retrieval
runs only for ambiguous or incorrect results.

Ask with Naive RAG or enable correction for a query

```bash
python -m rag_baseline.ask "Your question" --mode dense --crag off --persist-dir data/chroma_hotpotqa
python -m rag_baseline.ask "Your question" --crag auto --persist-dir data/chroma_hotpotqa
python -m rag_baseline.ask "Your question" --crag auto --crag-wikipedia --persist-dir data/chroma_hotpotqa
```

Evaluate the local variant through the shared framework

```bash
python -m rag_evaluation.run --system rag_evaluation.adapters:crag_ollama \
  --system-name crag_local_v1 --config configs/crag_local.json \
  --limit 100 --output output/evaluation/crag_local_v1.jsonl
```

The `chroma_ollama` adapter also accepts `crag.enabled` in its configuration.
With correction off, the base adapter uses dense retrieval. Each evaluated
row records the correction route, scores, rewrites and errors. Retrieval time
includes correction work, and token totals include judge calls when available.
Compare versions on the same question IDs with the standard and RAGAS evaluators.
Keep Wikipedia disabled for a corpus-only comparison. External results may
contain benchmark answers and lack the original HotpotQA sentence IDs needed
for supporting-fact recall. Report external-search experiments separately.

The proposed method can also call
`rag_corrective.integration.correct(collection, question, hits, config)`
after its initial retrieval. The function returns the selected hits, a route
trace and token usage. Set `wikipedia` to true only when external queries
are intended.

## Shared evaluation framework

Use `rag_evaluation` to evaluate any RAG version, including the proposed
method. Give each version a distinct system name and run it against the same
validation questions. The framework records answers, passages, answer scores,
supporting-fact recall, timing and token usage. RAGAS scores the saved outputs
using the same judge settings for every system.

Run the existing Chroma/Ollama implementation as one comparison system

```bash
python -m rag_evaluation.run --system rag_evaluation.adapters:chroma_ollama \
  --system-name dense_v1 --limit 100 --output output/evaluation/dense_v1.jsonl
```

Pass `--config path/to/config.json` for adapter settings such as
`{"mode":"hybrid","top_k":5}`. Use `--limit 0` for the full validation set.

To evaluate your proposed method, expose a factory in your implementation.
The factory receives the configuration dictionary and returns a callable
that accepts a question. Its result follows this structure

```python
def create(config):
    def run(question):
        # Call your RAG implementation here.
        return {
            "answer": "...",
            "retrieved_passages": [
                {"text": "...", "metadata": {
                    "document_id": "...", "sentence_ids": [0, 1]
                }}
            ],
            "retrieval_seconds": None,
            "generation_seconds": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        }
    return run
```

For example, after implementing `my_method.adapter:create`

```bash
python -m rag_evaluation.run --system my_method.adapter:create \
  --system-name proposed_v1 --limit 100 --output output/evaluation/proposed_v1.jsonl
```

Use the original HotpotQA document and sentence IDs for supporting-fact
recall. Unknown timing or token counts can be left null. Pass the same
question set and use distinct names for ablations and other versions.

Score both saved runs with RAGAS after installing
`requirements-ragas.txt` in a separate environment as described below

```bash
.venv-ragas/bin/python -m rag_evaluation.ragas \
  --input output/evaluation/dense_v1.jsonl output/evaluation/proposed_v1.jsonl \
  --output output/evaluation/ragas_comparison.jsonl --limit 0

python -m rag_evaluation.compare \
  --runs output/evaluation/dense_v1.jsonl output/evaluation/proposed_v1.jsonl \
  --ragas output/evaluation/ragas_comparison.jsonl \
  --output output/evaluation/comparison.json
```

The comparison uses shared successful question IDs and reports the number
of paired scores for each metric. RAGAS metrics with missing scores are
excluded from that metric's comparison. Existing result files can be named
with `python -m rag_evaluation.tag --input OLD.jsonl --system-name NAME --output NEW.jsonl`.
The earlier `rag_baseline` evaluation commands remain available for existing
runs.

### Export a PDF and image for any version

Install the report dependency and make sure Poppler's `pdftoppm` is available.
Then point the report command at a run and its RAGAS results

```bash
python -m pip install -r requirements-reports.txt
python -m rag_evaluation.report --system-name dense_v1 \
  --display-name "Naive RAG" --title "Naive RAG evaluation" \
  --run output/evaluation/dense_v1.jsonl \
  --ragas output/evaluation/ragas_100.jsonl \
  --output output/pdf/naive_rag_evaluation.pdf
```

The command writes a PDF and a 150-DPI PNG with the same filename stem.
Replace the system name and paths for any proposed version or ablation.
Multiple run or RAGAS shards can be supplied after their respective flags.
Omit `--ragas` to show RAGAS as unavailable. Use `--pdf-only` if Poppler is
unavailable. Choose a new output filename for each snapshot.

Reports show the number of scored questions beside each metric. If a run is
still active, the report captures the records available at export time.
RAGAS scores are matched to the run by question ID and system name. For older
unnamed files, `--system-name` supplies the name. Regenerate the report after
the run finishes for final results.

---

This project starts with a small, local ingestion pipeline using Chroma as the
vector database. It reads text, Markdown, and text-based PDF files, splits them
into overlapping word chunks, and stores their text and metadata in a persistent
Chroma collection. Chroma's default embedding function embeds the text locally
when it is added, and Chroma embeds search queries when they are queried.

## 1. Create an environment and install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The first run downloads Chroma's default embedding model (`all-MiniLM-L6-v2`)
and its required runtime. Embeddings are generated locally after download.

## 2. Add source documents

Put `.txt`, `.md`, or text-based `.pdf` files in `data/documents/`. PDFs made
from scanned images need OCR, which this first version does not perform.

### Prepare the HotpotQA validation corpus

The HotpotQA distractor validation Parquet file from the
[official Hugging Face dataset](https://huggingface.co/datasets/hotpotqa/hotpot_qa)
includes each question, its answer and supporting-fact labels, and its
candidate Wikipedia paragraphs. HotpotQA is distributed under CC BY-SA 4.0;
cite [the HotpotQA paper](https://aclanthology.org/D18-1259/) when reporting
results.
Install the project dependencies, then export the structured paragraphs and
gold labels separately.

```powershell
python -m rag_baseline.prepare_hotpotqa
```

The searchable paragraphs are written to
`data/documents/hotpotqa/hotpotqa_corpus.jsonl`, one paragraph per record.
Each record contains the Wikipedia title, original ordered sentences and a
stable document ID derived from the title and sentences. Markdown bundles are
also exported for reading and are skipped during ingestion.
Questions, answers, and supporting facts are written to
`data/benchmarks/hotpotqa/validation_gold.jsonl` for evaluation. They are not
included in the searchable documents. The export deduplicates identical
title-and-paragraph pairs.

HotpotQA chunks stay within a single paragraph. Chroma metadata includes
`article_title`, `document_id` and `sentence_ids`, with the original zero-based
sentence indices encoded as a JSON string. Supporting facts in the gold file
carry the same document ID and a `sentence_id`. Match the document ID and
sentence index to measure evidence retrieval. A sentence split across word
windows can appear in more than one chunk. Re-run preparation to update older
exports before ingesting. A separate Chroma directory keeps benchmark runs
isolated from other documents.

The validation export contains one supporting-fact sentence index outside its
paragraph's bounds. Its `evidence` is `null`. Exclude that annotation from
sentence-level scoring and report the exclusion when evaluating.

```powershell
python -m rag_baseline.ingest --source-dir data/documents/hotpotqa --persist-dir data/chroma_hotpotqa --verbose
```

## 3. Run ingestion

```powershell
python -m rag_baseline.ingest --verbose
```

By default, the pipeline reads `data/documents/` and writes the Chroma database
to `data/chroma/`. You can override paths and chunk settings:

```powershell
python -m rag_baseline.ingest `
  --source-dir data/documents `
  --persist-dir data/chroma `
  --chunk-words 160 `
  --overlap-words 30
```

## Search the collection

```powershell
python -m rag_baseline.search "What evidence supports the answer?" --top-k 5
```

Chroma embeds the query text and returns the nearest stored chunks with their
source/page metadata and cosine distances. The ingester records a fingerprint
for each source file, including its content and chunking/model settings. On
later runs, unchanged files are skipped. New files are added, and changed files
are refreshed with obsolete chunks removed. Keep the same embedding function
and distance setting for a collection; create a new collection if those
settings change.

### Hybrid retrieval

```powershell
python -m rag_baseline.search "What evidence supports the answer?" `
  --mode hybrid `
  --top-k 5 `
  --candidate-k 20
```

Hybrid mode runs Chroma dense search and a transparent local BM25 pass over the
stored chunks, then fuses both rankings with reciprocal-rank fusion (RRF). The
CLI prints each result's dense rank, BM25 rank, and fusion score so we can
inspect how the two retrieval signals contributed. This first version scans
the local collection to calculate BM25 for each query, which is suitable for
the small dissertation prototype; for a larger corpus, the lexical index
should be built once and reused.

### Generate a grounded answer with local Llama

Install [Ollama](https://ollama.com/download/mac) on macOS, then download the
small Llama 3.2 3B model:

```bash
ollama pull llama3.2:3b
```

Keep Ollama running, then ask a question against the ingested Chroma collection:

```powershell
python -m rag_baseline.ask "What does the document say about eligibility?" --mode hybrid
```

This step retrieves evidence with hybrid search and sends the question plus
those chunks to Ollama's local API. The answer is instructed to use only the
retrieved evidence and cite it as `[S1]`, `[S2]`, and so on. If there are no
retrieved chunks, generation is skipped. No hosted model API is used, so there
is no per-request inference charge; generation runs on the computer where
Ollama is installed.

The default model and API address are `llama3.2:3b` and
`http://localhost:11434`. They can be changed with `--model` and
`--ollama-url`, or through the `OLLAMA_MODEL` and `OLLAMA_BASE_URL` environment
variables. This is the first generation baseline; adversarial critique,
verification, and bandit action selection will be added as separate steps.

### Evaluate the HotpotQA baseline

With Ollama running and the HotpotQA index built, run the first 100 validation
questions using dense retrieval.

```bash
python -m rag_baseline.evaluate --limit 100 --output output/evaluation/baseline_100.jsonl
```

Each JSONL row includes the answer, retrieved passages, normalized answer
Exact Match and token F1, supporting-fact recall, retrieval and generation wall
times in seconds, and Ollama-reported prompt and completion tokens. The
adjacent `.summary.json` contains the means and run settings. Missing token
counts are recorded as null. Supporting facts with invalid annotations are
excluded from recall and counted separately. Recall matches document and
sentence IDs in retrieved chunks, so a sentence split across a window can
count as retrieved even when only part of it is present.

The default sample is the first 100 records in file order. Use `--offset` to
start later, `--mode hybrid` to compare retrieval methods, and a new
`--output` path for each run. Hybrid search scans the collection per question
and can take substantially longer. Results are flushed after each question.
The runner stops on generation errors unless `--continue-on-error` is set.
Answer scores use a short-answer prompt without citations. Generation uses
the local client's temperature of 0.2, so repeated answers can vary.

To combine baseline shards after a run or retry, use
`python -m rag_baseline.merge_evaluations --input <shard1> <shard2> --output <new-file>`.
The merger keeps successful rows in validation order and checks coverage.
Use `--allow-partial` to write an explicitly incomplete snapshot.

### Evaluate the same answers with RAGAS

The second evaluation reads saved baseline JSONL results. It scores
faithfulness, answer relevancy, context precision with reference, and context
recall. Context precision and recall use the gold answer as the reference.
Answer relevancy uses Chroma's local MiniLM embeddings. The judge runs through
Ollama and uses JSON schemas for structured metric outputs.

Install the optional dependencies in a separate environment:

```bash
python -m venv .venv-ragas
.venv-ragas/bin/python -m pip install -r requirements-ragas.txt
.venv-ragas/bin/python -m rag_baseline.evaluate_ragas \
  --input output/evaluation/baseline_100.jsonl \
  --output output/evaluation/ragas_100.jsonl --limit 100
```

On Windows, use `.venv-ragas\\Scripts\\python.exe`. Set `--model` to choose
another installed Ollama judge. The default judge is `llama3.2:3b` at
`http://localhost:11434`. Use `--limit 0` to score all input rows, and
`--offset` to start later. Multiple input files can be supplied in order.
Use only completed baseline rows when assembling a full evaluation.

The RAGAS JSONL records individual scores and errors. Its adjacent summary
reports each metric's mean and the number of scored and unscored rows.
Non-finite scores, timeouts and parsing errors remain unscored. Each metric
has a configurable timeout via `--metric-timeout`. RAGAS may make several
model calls per question and can take considerably longer than the baseline.

The local 3B judge can produce unreliable judgments, especially for short
yes/no answers. Using the same model for generation and judging can introduce
bias. Review unscored counts and manually inspect a sample before interpreting
the scores. Record the judge model and settings for comparisons. See the
[RAGAS metric documentation](https://docs.ragas.io/en/v0.3.9/concepts/metrics/available_metrics/faithfulness/).

## What we have learned so far

- **Loading** extracts text and keeps source/page metadata for citations.
- **Normalization** cleans inconsistent whitespace without merging paragraphs.
- **Chunking** creates bounded passages and overlap preserves context across
  chunk boundaries.
- **Embedding and search** are handled by Chroma's collection embedding
  function and vector index.
- **Hybrid search** combines dense semantic ranking with BM25 lexical ranking
  using RRF.
- **Persistence** makes ingestion reusable without reprocessing the files on
  every question.
- **Grounded generation** sends retrieved chunks to a local chat model and asks
  it to cite those chunks in its answer.

The chunk size, overlap, embedding model, and document collection are initial
baseline settings. We will record and evaluate changes to them rather than
treating them as final dissertation decisions.

## Bandit ablation study

The three variants use the same 500 HotpotQA training questions and
200 development questions from the official distractor training split.
The first 500 of the shuffled 1,000-question training pool are used.
The other 500 remain unused for training. The 7,405 validation questions are reserved for the later golden evaluation.
The split generator excludes duplicate IDs and normalized questions across
all three sets. The validation set has already been used for earlier pilots,
so it is not a completely untouched test set.

Prepare the samples and a separate shared experiment index. This index combines
the existing validation corpus with the sampled training-split paragraphs.
It exposes document text from the golden corpus to retrieval, but never uses
golden answers or supporting-fact labels for policy training or tuning.
The original index is preserved.

```bash
python -m rag_bandit.prepare_splits
python -m rag_baseline.ingest --source-dir data/benchmarks/hotpotqa/policy_splits/documents --persist-dir data/chroma_policy_train_staging
python -m rag_bandit.merge_index
python -m rag_bandit.run_study
```

The collector records candidate outcomes for each action using shared initial
answers and shared adversarial/verifier outputs. The three policies use only
the features enabled for their variant. Training replays the action selected
by each Thompson policy and updates it on that action's recorded reward.
Development scores use frozen policies. A fixed objective selects one common
reward-weight setting across the three variants. Alpha is fixed to 1 to
identify the reward scale. The objective combines answer F1 gain, evidence
recall gain, action cost units and harm. Cost units are a proxy for actual
runtime. The tuner records all candidate scores and saves three policies and
matching configurations in `output/policy_study/tuned/`.

Collection resumes from completed rows if interrupted. The collector is
expensive because it generates counterfactual actions and runs both agents.
The study command does not run the golden evaluation. Evaluate the frozen
policies later using the matching configurations and the same experiment index.
Report per-system latency and token usage separately from collection costs.

If a review agent returns an invalid structured judgment, the pipeline retries
that agent once. Persistent invalid verifier judgments become `uncertain` with
unresolved findings. Invalid reviewer output becomes an empty finding list.
The review trace records these errors for failure analysis. Service outages
stop collection so it can be resumed.

The main study saves all three bandit policies, using the same selected
reward weights for the comparison. Every candidate weight setting also saves
a policy and configuration for each variant under `tuned/candidates/`.
The tuning report identifies the best development candidate for each variant
as well as the shared selection. Naive RAG and CRAG have no learned bandit
policies. The final comparison includes five systems in total.

The tuning output also writes `comparison_plan.json` and matching Naive RAG
and CRAG configurations. The plan lists five systems for later evaluation on
the same golden questions and shared index. The two bandit ablations are
`bandit_only` and `bandit_adversarial`. The full method is `bandit_full`.
All six weight candidates are retained for each bandit variant. The primary
comparison uses the common selected weights, and the report lists each
variant's individual development winner for optional secondary analysis.
