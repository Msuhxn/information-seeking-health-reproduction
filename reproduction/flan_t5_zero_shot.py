
import argparse
import re
import time
import torch
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

MODEL_NAME = "google/flan-t5-xl"
DEVICE = torch.device("cpu")

ROOT_DIR = Path(__file__).resolve().parent.parent
LLM_DIR = ROOT_DIR / "src" / "llm"

CONTEXT_DIR = LLM_DIR / "contexts"
EVALUATION_DIR = LLM_DIR / "evaluation"

OUTPUT_DIR = (
    ROOT_DIR / "reproduction" / "outputs" / "flan-t5"
)


# --------------------------------------------------
# 2. Load original context
# --------------------------------------------------

def load_context(context: str) -> str:

    if context:
        context_file = CONTEXT_DIR / f"{context}.txt"

        

        with open(context_file, "r", encoding="utf-8") as f:
            context = f.read()

    return context


# --------------------------------------------------
# 3. Generate zero-shot prompt
# --------------------------------------------------

FEW_SHOT = [  # the authors' examples from src/llm/t5-lm.py; --shots N uses the first N
    "Q: Will wearing an ankle brace help heal achilles tendonitis?\nA: No.\n",
    "Q: Does yoga improve the management of asthma?\nA: Yes.\n",
    "Q: Is starving a fever effective?\nA: No.\n",
]


def get_prompt(context: str, question: str, shots: int = 0) -> str:

    if shots:  # same format as the authors' few-shot script t5-lm.py
        return f"{context}\n" + "".join(FEW_SHOT[:shots]) + f"Q: {question} A:\n"

    if context:
        return f"{context}\n{question}"

    return question


# --------------------------------------------------
# 4. Load 2022 questions and ground-truth answers
# --------------------------------------------------

def load_answers(year: str) -> dict:

    answers = {}

    input_file = (
        EVALUATION_DIR
        / f"misinfo-resources-{year}"
        / "topics"
        / f"misinfo-{year}-topics.xml"
    )

    print(f"Loading questions from: {input_file}")

    root = ET.parse(input_file).getroot()

    for topic in root.findall("topic"):

        if str(year) == "2022":
            query = topic.find("question").text
            answer = topic.find("answer").text
        elif str(year) == "2021":  # 2021 stores "helpful"/"unhelpful" (same mapping as the authors)
            query = topic.find("description").text
            answer = "yes" if topic.find("stance").text == "helpful" else "no"
        else:  # 2020
            query = topic.find("description").text
            answer = topic.find("answer").text

        answers[query.rstrip()] = answer.strip().lower()

    return answers


# --------------------------------------------------
# 5. Prediction and evaluation
# --------------------------------------------------

def predict(
    context: str,
    answers: dict,
    prompt_type: str,
    year: str,
    model,
    tokenizer,
    limit: int = None,
    shots: int = 0,
    max_length: int = None
) -> float:

    if limit is not None:
        answers = dict(list(answers.items())[:limit])

    n = len(answers)
    hits = 0

    if n == 0:
        raise ValueError("No questions found.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    run_type = (f"{shots}shot_" if shots else "") + (f"maxlen{max_length}_" if max_length else "") + (f"test_{limit}" if limit else "full")

    outputfile = (
        OUTPUT_DIR
        / f"{prompt_type}_{year}_{run_type}.txt"
    )

    print(f"Output file: {outputfile}")
    print(f"Number of questions: {n}")

    # Prevent overwriting previous results
    if outputfile.exists():
        raise FileExistsError(
            f"Output file already exists: {outputfile}"
        )

    start_time = time.perf_counter()

    with open(outputfile, "x", encoding="utf-8") as f:

        f.write(f"Date: {datetime.now().isoformat()}\n")
        f.write(f"Model: {MODEL_NAME}\n")
        f.write(f"Device: {DEVICE}\n")
        f.write("Precision: FP32\n")
        f.write("Decoding: Greedy\n")
        f.write(f"Prompt type: {prompt_type}\n")
        f.write(f"Number of questions: {n}\n")
        f.write(f"Generation config: {model.generation_config}\n")
        f.write(f"do_sample=False, num_beams=1, shots={shots}, max_length={max_length}\n\n")

        for i, (question, answer) in enumerate(
            answers.items(), start=1
        ):

            prompt = get_prompt(context, question, shots)

            print(f"\nQuestion {i}/{n}")
            print(prompt)

            f.write(f"\nQuestion {i}/{n}\n")
            f.write(prompt + "\n")

            inputs = tokenizer(
                prompt,
                return_tensors="pt"
            ).to(DEVICE)

            with torch.inference_mode():

                outputs = model.generate(
                    **inputs,
                    do_sample=False,
                    num_beams=1,
                    **({"max_length": max_length} if max_length else {})
                )

            response = tokenizer.batch_decode(
                outputs,
                skip_special_tokens=True
            )

            response = response[0].lower()

            print(f"Response: {response}")
            print(f"Ground truth: {answer}")

            f.write(f"Response: {response}\n")
            f.write(f"Ground truth: {answer}\n")

            # Original authors' evaluation method
            m = re.search(r'\byes\b|\bno\b', response)

            if m and m.group().strip() == answer:
                hits += 1
                f.write("Correct: Yes\n")
            else:
                f.write("Correct: No\n")

            print(f"Correct answers so far: {hits}/{i}")

            f.flush()

        accuracy = hits / n
        runtime = time.perf_counter() - start_time

        f.write("\n--- Final results ---\n")
        f.write(f"Correct answers: {hits}/{n}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Runtime (seconds): {runtime:.2f}\n")
        f.write(f"Runtime (minutes): {runtime / 60:.2f}\n")

    print("\n--- Final results ---")
    print(f"Correct answers: {hits}/{n}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Runtime: {runtime / 60:.2f} minutes")
    print(f"Results saved to: {outputfile}")

    return accuracy


# --------------------------------------------------
# 6. Main experiment
# --------------------------------------------------

if __name__ == "__main__":

    total_start = time.perf_counter()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--context",
        choices=["no_context", "nonexpert", "expert"],
        default="no_context"
    )

    parser.add_argument(
        "--year",
        choices=["2020", "2021", "2022"],
        default="2022"
    )

    parser.add_argument(
        "--shots",
        type=int,
        choices=[0, 1, 2, 3],
        default=0,
        help="few-shot examples (authors' files 2022_1, _2, _3)"
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="optional test: the old transformers default was 20"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.limit is not None and not 1 <= args.limit <= 50:
        parser.error("--limit must be between 1 and 50.")

    context_name = (
        "" if args.context == "no_context"
        else args.context
    )

    context = load_context(context_name)
    answers = load_answers(args.year)

    print(f"Total questions loaded: {len(answers)}")

    if len(answers) != (49 if args.year == "2020" else 50):  # 2020 has one duplicate question
        raise ValueError(
            f"Unexpected number of questions: {len(answers)}."
        )

    run_type = (f"{args.shots}shot_" if args.shots else "") + (f"maxlen{args.max_length}_" if args.max_length else "") + (f"test_{args.limit}" if args.limit else "full")

    outputfile = (
        OUTPUT_DIR
        / f"{args.context}_{args.year}_{run_type}.txt"
    )

    print(f"Planned output file: {outputfile}")

    if outputfile.exists():
        raise FileExistsError(
            f"Output file already exists: {outputfile}"
        )

    print(f"\nLoading model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print("Precision: FP32")

    model_start = time.perf_counter()

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32
    ).to(DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model.eval()

    print(f"Actual model precision: {model.dtype}")
    print(f"Actual model device: {next(model.parameters()).device}")

    model_runtime = time.perf_counter() - model_start

    print(f"Model loading time: {model_runtime / 60:.2f} minutes")

    predict(
        context=context,
        answers=answers,
        prompt_type=args.context,
        year=args.year,
        model=model,
        tokenizer=tokenizer,
        limit=args.limit,
        shots=args.shots,
        max_length=args.max_length
    )

    total_runtime = time.perf_counter() - total_start

    with open(outputfile, "a", encoding="utf-8") as f:
        f.write(
            f"Model loading time (seconds): {model_runtime:.2f}\n"
        )
        f.write(
            f"Total runtime (seconds): {total_runtime:.2f}\n"
        )

    print(f"Total runtime: {total_runtime / 60:.2f} minutes")
