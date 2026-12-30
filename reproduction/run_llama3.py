import os
import sys
import re
import time
import json
import argparse
import platform
import subprocess
from pathlib import Path
from datetime import datetime
from importlib.metadata import version

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from src.llm.llama3 import load_answers, load_context, ask

MODEL = "llama3.1:8b-instruct-q8_0"
TEMPERATURE = 0
NUM_CTX = 8192

PROMPTS = {
    "no-context": "",
    "non-expert": "nonexpert",
    "expert": "expert",
}


def run_command(command):
    return subprocess.check_output(
        command, text=True, cwd=REPO_DIR
    ).strip()


def get_model_id():
    for line in run_command(["ollama", "list"]).splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] == MODEL:
            return fields[1]

    raise RuntimeError(f"Model not found: {MODEL}")


def run_experiment(prompt_type, year, shots, limit=None):
    context_name = PROMPTS[prompt_type]
    mode = "few-shot" if shots else "zero-shot"

    filename = f"{context_name}{year}.txt"
    if shots:
        filename += f"_{shots}"

    authors_file = (
        REPO_DIR / "src" / "llm" / "outputs"
        / mode / "llama3" / filename
    )

    authors_text = authors_file.read_text(encoding="utf-8")
    stored_scores = re.findall(
        r"Accuracy:\s*([0-9.]+)", authors_text
    )

    if not stored_scores:
        raise ValueError(f"No stored accuracy: {authors_file}")

    authors_accuracy = float(stored_scores[-1])

    answers = load_answers(year)
    context = load_context(context_name)
    dataset_size = len(answers)

    expected_size = 49 if year == 2020 else 50

    if dataset_size != expected_size:
        raise ValueError(
            f"Expected {expected_size} questions, "
            f"found {dataset_size}"
        )

    if limit is not None:
        if not 1 <= limit <= dataset_size:
            raise ValueError("Invalid question limit")

        answers = dict(list(answers.items())[:limit])

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    output_dir = (
        REPO_DIR / "reproduction" / "outputs" / "llama3"
        / "phase2" / ("pilot" if limit is not None else "full")
        / mode / str(year) / f"{shots}-shot"
        / prompt_type / run_id
    )

    log = {
        "date": datetime.now().astimezone().isoformat(),
        "mac_model": run_command(["sysctl", "-n", "hw.model"]),
        "chip": run_command(
            ["sysctl", "-n", "machdep.cpu.brand_string"]
        ),
        "ram_gib": int(
            run_command(["sysctl", "-n", "hw.memsize"])
        ) / (1024 ** 3),
        "macos_version": platform.mac_ver()[0],
        "python_version": platform.python_version(),
        "ollama_version": run_command(["ollama", "--version"]),
        "ollama_python_package": version("ollama"),
        "git_commit": run_command(["git", "rev-parse", "HEAD"]),
        "git_status": run_command(["git", "status", "--short"]),
        "model": MODEL,
        "model_id": get_model_id(),
        "temperature": TEMPERATURE,
        "num_ctx": NUM_CTX,
        "prompt_type": prompt_type,
        "context_text": context,
        "few_shot_examples": shots,
        "dataset": f"TREC HM {year}",
        "dataset_size": dataset_size,
        "number_questions": len(answers),
        "pilot": limit is not None,
        "authors_file": str(authors_file.relative_to(REPO_DIR)),
        "authors_full_accuracy": authors_accuracy,
        "accuracy": None,
        "comparison_completed": False,
        "errors": None,
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    os.environ["OUTDIR"] = str(output_dir)

    print("Model:", MODEL)
    print("Year:", year)
    print("Prompt:", prompt_type)
    print("Shots:", shots)
    print("Questions:", len(answers))
    print("Output:", output_dir)

    start = time.perf_counter()

    try:
        try:
            accuracy = ask(
                MODEL,
                answers,
                context,
                context_name,
                year,
                shots=shots,
            )

            log["accuracy"] = accuracy
            log["correct_answers"] = round(
                accuracy * len(answers)
            )
            log["incorrect_answers"] = (
                len(answers) - log["correct_answers"]
            )

        finally:
            elapsed = time.perf_counter() - start
            log["total_runtime_seconds"] = round(elapsed, 4)

        log["time_per_question_seconds"] = round(
            elapsed / len(answers), 4
        )

        if limit is None:
            log["difference_percentage_points"] = round(
                (accuracy - authors_accuracy) * 100, 2
            )

            comparison = run_command([
                sys.executable,
                str(REPO_DIR / "reproduction" / "compare_answers.py"),
                str(authors_file),
                str(output_dir / filename),
                str(year),
            ])

            with open(output_dir / "comparison.txt", "x") as f:
                f.write(comparison + "\n")

            log["comparison_completed"] = True
            print("\n" + comparison)

    except BaseException as error:
        log["errors"] = repr(error)
        raise

    finally:
        with open(output_dir / "run_log.json", "x") as f:
            json.dump(log, f, indent=4)

    print("\n--- Experiment Results ---")
    print(f"Accuracy: {accuracy:.2%}")

    if limit is None:
        print(f"Authors' accuracy: {authors_accuracy:.2%}")
        print(
            f"Difference: "
            f"{log['difference_percentage_points']} pp"
        )
    else:
        print("Pilot run: full-dataset comparison skipped.")

    print(f"Total runtime: {elapsed:.2f} seconds")
    print(f"Time per question: {elapsed / len(answers):.2f}s")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("prompt", choices=list(PROMPTS))
    parser.add_argument(
        "--year", type=int,
        choices=[2020, 2021, 2022], default=2022
    )
    parser.add_argument(
        "--shots", type=int,
        choices=[0, 1, 2, 3], default=0
    )
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    run_experiment(
        args.prompt,
        args.year,
        args.shots,
        args.limit,
    )
