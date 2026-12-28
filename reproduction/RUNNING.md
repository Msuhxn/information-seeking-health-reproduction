# How to run the remaining experiments

Pull first: `git pull --rebase`. Every script refuses to overwrite a file, and writes only under `reproduction/outputs/`. The authors' files stay untouched.

Settings for every Ollama run: temperature 0, `num_ctx` 8192. Write the Ollama version (`ollama --version`) and model ID (`ollama list`) in the run log.

## Few-shot (Llama 3 and MedLlama3)

`--shots N` adds the first N of the authors' examples. The authors' files `2022.txt_1`, `_2`, `_3` are 1-shot, 2-shot and 3-shot. They are not repeats.

```bash
cd src/llm/outputs
export OUTDIR=~/information-seeking-health-reproduction/reproduction/outputs/medllama3/few-shot   # or .../llama3/few-shot
MODEL=thewindmom/llama3-med42-8b                                                                   # or llama3.1:8b-instruct-q8_0
for CTX in "" nonexpert expert; do for N in 1 2 3; do
  python ../llama3.py $MODEL "$CTX" 2022 --shots $N
done; done
```

## Zero-shot 2020 and 2021 (Llama 3 and MedLlama3)

```bash
cd src/llm/outputs
export OUTDIR=~/information-seeking-health-reproduction/reproduction/outputs/medllama3   # or .../llama3
for Y in 2020 2021; do for CTX in "" nonexpert expert; do
  python ../llama3.py $MODEL "$CTX" $Y
done; done
```

## RAG (Llama 3 and MedLlama3)

Uses the authors' saved Google passages (`src/SEs/results/stance_prediction_google_<year>.csv`). Two prompts ("" and expert), six evidence settings (result 1 to 5 alone, or 123 = top 3 joined), three years: 36 runs per model. Output goes to `reproduction/outputs/<model>/rag/` unless OUTDIR is set.

```bash
cd src/rag
for Y in 2020 2021 2022; do for CTX in "" expert; do for T in 1 2 3 4 5 123; do
  python retrieval_based.py --model $MODEL --context "$CTX" --top $T --year $Y
done; done; done
```

`NUM_CTX` (default 8192) can be changed for a test, for example `NUM_CTX=2048`.

## Flan-T5 (zero-shot and few-shot, all years)

```bash
python reproduction/flan_t5_zero_shot.py --context no_context --year 2020            # zero-shot
python reproduction/flan_t5_zero_shot.py --context expert --year 2022 --shots 2      # few-shot
python reproduction/flan_t5_zero_shot.py --context no_context --year 2022 --max-length 20   # old-default test
```

`--context`: no_context, nonexpert or expert. `--year`: 2020, 2021 or 2022. `--shots`: 0 to 3. On Windows, save logs as UTF-8.

## Compare with the authors

Works for zero-shot, few-shot and RAG files:

```bash
python reproduction/compare_answers.py <authors_file> <our_file> <year>
```

Authors' files: `src/llm/outputs/zero-shot/<model>/`, `src/llm/outputs/few-shot/<model>/`, `src/rag/outputs/<model>/`.

## Commit

```bash
git add reproduction/outputs/<your folder>
git commit -m "<model> <method> <year>: what you ran"
git pull --rebase && git push
```

Never open a pull request to MarcosFP97/information-seeking-health. Never commit an API key.
