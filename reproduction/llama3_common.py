"""Shared utilities for Llama 3 reproduction runners."""

import json
import os
import platform
import re
import subprocess
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from reproduction.compare_answers import compare_answers

REPO_DIR = Path(__file__).resolve().parent.parent

MODEL = "llama3.1:8b-instruct-q8_0"
TEMPERATURE = 0
NUM_CTX = 8192
YEARS = (2020, 2021, 2022)


def get_model_id():
    models = subprocess.check_output(
        ["ollama", "list"],
        text=True,
        cwd=REPO_DIR,
        shell=False,
    )

    for line in models.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] == MODEL:
            return fields[1]

    raise RuntimeError(f"Model not found: {MODEL}")


def collect_metadata():
    return {
        "date": datetime.now().astimezone().isoformat(),
        "mac_model": subprocess.check_output(
            ["sysctl", "-n", "hw.model"],
            text=True, shell=False
        ).strip(),
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True, shell=False
        ).strip(),
        "ram_gib": int(subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"],
            text=True, shell=False
        )) / (1024 ** 3),
        "macos_version": platform.mac_ver()[0],
        "python_version": platform.python_version(),
        "ollama_version": subprocess.check_output(
            ["ollama", "--version"],
            text=True, shell=False
        ).strip(),
        "ollama_python_package": version("ollama"),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True, cwd=REPO_DIR, shell=False
        ).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--short"],
            text=True, cwd=REPO_DIR, shell=False
        ).strip(),
        "model": MODEL,
        "model_id": get_model_id(),
        "temperature": TEMPERATURE,
        "num_ctx": NUM_CTX,
    }


def read_accuracy(path):
    text = path.read_text(encoding="utf-8")
    scores = re.findall(r"Accuracy:\s*([0-9.]+)", text)

    if not scores:
        raise ValueError(f"No stored accuracy: {path}")

    return float(scores[-1])


def select_answers(answers, year, limit):
    if year not in YEARS:
        raise ValueError("Unsupported dataset year")

    dataset_size = len(answers)
    expected_size = 49 if year == 2020 else 50

    if dataset_size != expected_size:
        raise ValueError(
            f"Expected {expected_size} questions, "
            f"found {dataset_size}"
        )

    if limit is None:
        return answers

    if not 1 <= limit <= dataset_size:
        raise ValueError("Invalid question limit")

    return dict(list(answers.items())[:limit])


def make_output_dir(root, *parts):
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = root.joinpath(*parts, run_id).resolve()

    output_dir.relative_to(root)

    return output_dir


def make_log(prompt_type, context, year, dataset_size,
             question_count, authors_file, pilot):
    return {
        **collect_metadata(),
        "prompt_type": prompt_type,
        "context_text": context,
        "dataset": f"TREC HM {year}",
        "dataset_size": dataset_size,
        "number_questions": question_count,
        "pilot": pilot,
        "authors_file": str(authors_file.relative_to(REPO_DIR)),
        "authors_full_accuracy": read_accuracy(authors_file),
        "accuracy": None,
        "comparison_completed": False,
        "errors": None,
    }


def measure_inference(inference, log):
    start = time.perf_counter()

    try:
        accuracy = inference()
        n = log["number_questions"]

        log["accuracy"] = accuracy
        log["correct_answers"] = round(accuracy * n)
        log["incorrect_answers"] = n - log["correct_answers"]

    finally:
        elapsed = time.perf_counter() - start
        log["total_runtime_seconds"] = round(elapsed, 4)

    log["time_per_question_seconds"] = round(elapsed / n, 4)


def verify_comparison(comparison, log):
    scores = re.search(
        r"accuracy authors: ([0-9.]+) "
        r"\| accuracy ours: ([0-9.]+)",
        comparison
    )

    if (
        not scores
        or scores[1] != f"{log['authors_full_accuracy']:.2f}"
        or scores[2] != f"{log['accuracy']:.2f}"
    ):
        raise ValueError("Independent accuracy check failed")


def record_comparison(log, output_dir, filename, year, verify):
    authors_file = REPO_DIR / log["authors_file"]

    log["difference_percentage_points"] = round(
        (log["accuracy"] - log["authors_full_accuracy"]) * 100,
        2
    )

    comparison = compare_answers(
        authors_file,
        output_dir / filename,
        year
    )

    with (output_dir / "comparison.txt").open("x") as f:
        f.write(comparison + "\n")

    if verify:
        verify_comparison(comparison, log)

    log["comparison_completed"] = True
    print("\n" + comparison)


def print_results(log, output_dir):
    print("\n--- Experiment Results ---")
    print(f"Accuracy: {log['accuracy']:.2%}")

    if log["pilot"]:
        print("Pilot run: full-dataset comparison skipped.")
    else:
        print(
            f"Authors' accuracy: "
            f"{log['authors_full_accuracy']:.2%}"
        )
        print(
            f"Difference: "
            f"{log['difference_percentage_points']} pp"
        )

    print(
        f"Total runtime: "
        f"{log['total_runtime_seconds']:.2f} seconds"
    )
    print(
        f"Time per question: "
        f"{log['time_per_question_seconds']:.2f}s"
    )
    print(f"Results saved to: {output_dir}")


def execute_experiment(inference, log, output_dir,
                       filename, year, verify=False):
    output_dir.mkdir(parents=True, exist_ok=False)
    os.environ["OUTDIR"] = str(output_dir)

    try:
        measure_inference(inference, log)

        if not log["pilot"]:
            record_comparison(
                log, output_dir, filename, year, verify
            )

    except BaseException as error:
        log["errors"] = repr(error)
        raise

    finally:
        with (output_dir / "run_log.json").open("x") as f:
            json.dump(log, f, indent=4)

    print_results(log, output_dir)
