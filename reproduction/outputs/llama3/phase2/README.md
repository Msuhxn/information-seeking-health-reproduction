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

Pending.

## Block 3: Retrieval-augmented generation (RAG)

Pending.
