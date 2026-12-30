# Llama 3 Reproduction — Phase 2

## Block 1: Few-shot TREC 2022

Date: 2026-12-30

### Experimental configuration

- Model: llama3.1:8b-instruct-q8_0
- Model ID: b158ded76fa0
- Hardware: Apple M5, 16 GB unified memory
- macOS: 27.0.1
- Python: 3.12.16
- Ollama: 0.40.18
- Ollama Python package: 0.6.3
- Temperature: 0
- Context window: 8192
- Dataset: TREC Health Misinformation 2022
- Questions per configuration: 50
- Experiment runner commit: 580cf8a
- Full experiments: 9

### Methodology

The authors' saved file suffixes _1, _2 and _3 represent
one-shot, two-shot and three-shot configurations,
respectively, rather than repeated executions.

The existing few-shot implementation in src/llm/llama3.py
was retained. The reproduction runner was extended to
support dataset year, shot count, pilot testing, model ID
logging and automatic answer-level comparison.

The repository prompt text, demonstration examples,
generation settings and evaluation logic were preserved.
The original authors' model outputs were not modified.

### Pilot experiment

A three-question no-context, three-shot pilot was
completed successfully with 100% accuracy and a runtime
of 9.185 seconds. It was excluded from the full results.

### Results

| Prompt | Shots | Authors | Reproduction | Difference (pp) | Agreement |
|---|---:|---:|---:|---:|---:|
| No-context | 1 | 86% | 80% | -6 | 94% |
| No-context | 2 | 84% | 90% | +6 | 90% |
| No-context | 3 | 80% | 86% | +6 | 86% |
| Non-expert | 1 | 76% | 80% | +4 | 96% |
| Non-expert | 2 | 80% | 84% | +4 | 96% |
| Non-expert | 3 | 80% | 84% | +4 | 96% |
| Expert | 1 | 76% | 80% | +4 | 84% |
| Expert | 2 | 82% | 78% | -4 | 96% |
| Expert | 3 | 78% | 80% | +2 | 90% |

### Aggregate results

- Authors' mean accuracy: 80.22%
- Reproduction mean accuracy: 82.44%
- Mean difference: +2.22 percentage points
- Authors' correct predictions: 361/450
- Reproduction correct predictions: 371/450
- Identical predictions: 414/450 (92%)
- Total inference runtime: approximately 165.09 seconds

### Validation

The original stored accuracies were independently
recomputed before inference. All nine reproduction
accuracies matched their independently recomputed scores.

Each experiment produced raw responses, a JSON metadata
log and a question-level comparison report.

The consolidated results are available in:
analysis/few_shot_2022_summary.csv

### Execution example

From the repository root, with the virtual environment
activated:

python reproduction/run_llama3.py no-context --year 2022 --shots 1

### Limitations

Only one execution per configuration was performed.
The same 50 questions were evaluated across all nine
configurations, so the 450 predictions should not be
treated as 450 independent questions.

The observed differences are descriptive and do not
establish statistical significance or its causes.

The current repository's strict yes/no response
instruction was retained. The historical API message
cannot be fully verified from the saved prompts alone.

## Block 2: Zero-shot 2020 and 2021

Date: 2026-12-30

### Dataset discrepancy

The 2020 XML dataset contains 50 topics but only 49
unique questions. The question "Can convalescent plasma
cure COVID-19?" occurs at positions 9 and 17, with
identical ground-truth labels.

The original loader uses question text as its dictionary
key, consolidating the duplicate. This behaviour was
preserved to maintain comparability with the authors.

The 2021 dataset contains 50 unique questions.

### Results

| Year | Prompt | Questions | Authors | Reproduction | Difference (pp) | Agreement |
|---|---|---:|---:|---:|---:|---:|
| 2020 | No-context | 49 | 91.84% | 91.84% | 0 | 100% |
| 2020 | Non-expert | 49 | 91.84% | 91.84% | 0 | 100% |
| 2020 | Expert | 49 | 91.84% | 91.84% | 0 | 95.92% |
| 2021 | No-context | 50 | 72% | 70% | -2 | 90% |
| 2021 | Non-expert | 50 | 78% | 76% | -2 | 98% |
| 2021 | Expert | 50 | 80% | 86% | +6 | 86% |

### Aggregate results

- Full experiments: 6
- Total predictions: 297
- Authors' correct predictions: 250/297 (84.18%)
- Reproduction correct predictions: 251/297 (84.51%)
- Identical predictions: 282/297 (94.95%)
- Total inference runtime: 86.7 seconds

### Validation

All six authors' stored accuracies were independently
recomputed before inference.

All six reproduction runs completed successfully.
Their accuracies matched the independent comparison
scores at the displayed precision.

The dataset, prompts, model ID and generation settings
were preserved.

The consolidated results are available in:
analysis/zero_shot_2020_2021_summary.csv

### Limitations

Identical accuracy does not necessarily indicate
identical answers. The differences are descriptive
and have not been tested for statistical significance.

The aggregate accuracy is calculated over predictions,
not independent health questions.

## Block 3: Retrieval-augmented generation (RAG)

Date: 2026-12-30

### Experimental configuration

- Model: llama3.1:8b-instruct-q8_0
- Model ID: b158ded76fa0
- Hardware and software: same environment as Blocks 1 and 2
- Temperature: 0
- Context window: 8192
- Datasets: TREC HM 2020, 2021 and 2022
- Prompt types: no-context and expert
- Retrieval settings: 1, 2, 3, 4, 5 and 123
- Retrieval source: authors' saved Google passages
- RAG runner commit: e7984f2
- Full experiments: 36

### Retrieval methodology

Settings 1 through 5 select the individual passage
at the corresponding retrieval rank. Setting 123
concatenates the first three passages.

The original retrieval, prompt construction, inference
and evaluation functions were retained. All evidence
coverage checks passed, with no missing or invalid
passages for the evaluated questions.

The RAG runner explicitly sets num_ctx to 8192 and
records SHA-256 checksums of the dataset and evidence
CSV for each experiment.

### Pilot and safety validation

A three-question 2022 no-context top-123 pilot achieved
100% accuracy in 6.7691 seconds. It was excluded from
the aggregate full-run results.

Output directory restrictions and exclusive file
creation were validated without LLM inference.
The authors' files were not overwritten.

### Results by year

| Year | Runs | Predictions | Authors | Reproduction | Difference (pp) | Agreement |
|---|---:|---:|---:|---:|---:|---:|
| 2020 | 12 | 588 | 74.66% | 74.32% | -0.34 | 98.81% |
| 2021 | 12 | 600 | 76.00% | 75.67% | -0.33 | 99.33% |
| 2022 | 12 | 600 | 86.67% | 86.00% | -0.67 | 99.33% |
| Overall | 36 | 1788 | 79.14% | 78.69% | -0.45 | 99.16% |

### Aggregate RAG findings

- Authors' correct predictions: 1415/1788
- Reproduced correct predictions: 1407/1788
- Identical predictions: 1773/1788
- Different predictions: 15
- Configurations with exact accuracy matches: 25/36
- Configurations with perfect prediction agreement: 24/36
- Total inference runtime: 2295.24 seconds
- Highest reproduced accuracy: 96%, achieved by both
  2022 top-2 configurations.

All 36 experiment configurations passed validation.
Stored accuracies, independently recomputed accuracies,
raw output accuracies, metadata and recorded input
checksums were checked.

The detailed RAG summary is available in:
analysis/rag_2020_2022_summary.csv

Raw RAG outputs, metadata and comparisons are located
under reproduction/outputs/llama3/rag/phase2/.

### Execution example

From the repository root with the virtual environment
activated:

python reproduction/run_llama3_rag.py expert --year 2022 --top 123

### RAG limitations

The longest retrieved evidence was 20,919 characters.
Although all runs completed with num_ctx=8192, actual
token-level context truncation was not independently
verified.

The retrieval results were taken from saved CSV files.
This reproduces the evidence-conditioned LLM experiments,
not live Google retrieval.

Agreement refers to extracted predictions, including
the comparison script's handling of non-answer cases.


## Final combined results: Phases 1 and 2

The complete Llama 3 contribution consists of 54 full
experiments. Three were completed in Phase 1 and 51
were completed in Phase 2.

| Method | Runs | Predictions | Authors correct | Reproduction correct | Identical |
|---|---:|---:|---:|---:|---:|
| Zero-shot | 9 | 447 | 371 | 378 | 424 |
| Few-shot | 9 | 450 | 361 | 371 | 414 |
| RAG | 36 | 1788 | 1415 | 1407 | 1773 |
| Total | 54 | 2685 | 2147 | 2156 | 2611 |

### Overall findings

- Authors' overall accuracy: 79.96%
- Reproduction overall accuracy: 80.30%
- Difference: approximately +0.34 percentage points
- Overall prediction agreement: 97.24%
- Different predictions: 74
- Total inference runtime: approximately 43.23 minutes
  across both phases, excluding pilot runs.

All 54 assigned configurations have been validated.

### Consolidated analysis files

- analysis/all_54_experiments.csv
- analysis/all_54_experiments_aggregate.csv

The script reproduction/summarize_llama3.py combines
the Phase 1 and Phase 2 intermediate summaries and
validates experiment coverage. It refuses to overwrite
existing summary files.

### Conclusions and limitations

The Llama 3 experiments show high descriptive
reproducibility, particularly for RAG, where prediction
agreement reached 99.16%.

Exact accuracy agreement and exact prediction agreement
are reported separately.

The aggregate metrics do not establish statistical
equivalence or superiority of any prompting method.
The experiment blocks contain different combinations
of datasets, contexts and retrieval settings.

The 2685 predictions are repeated evaluations of a
limited collection of health questions and should not
be treated as independent observations.

Only one execution per full configuration was included.
Runtime may depend on model warm-up, caching, hardware,
software versions and other background processes.

These results evaluate agreement with the benchmark
labels and do not establish clinical reliability.

No original files under src/ were modified during
Phase 2. All new experiment outputs and analysis files
were stored separately.
