import os
import sys
import re
import time
import json
import hashlib
import argparse
import platform
from pathlib import Path
from datetime import datetime
from importlib.metadata import version

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

# Set context window before importing the RAG module.
os.environ["NUM_CTX"] = "8192"

from src.rag import retrieval_based as rag
from run_llama3 import MODEL, run_command, get_model_id

TEMPERATURE = 0

PROMPTS = {
    "no-context": "",
    "expert": "expert",
}

TOP_SETTINGS = [1, 2, 3, 4, 5, 123]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_experiment(prompt_type, year, top, limit=None):
    if rag.NUM_CTX != 8192:
        raise RuntimeError("Unexpected context window")

    context_name = PROMPTS[prompt_type]
    filename = f"{context_name}{year}_{top}.txt"

    authors_file = (
        REPO_DIR / "src/rag/outputs/llama3" / filename
    )

    authors_text = authors_file.read_text(encoding="utf-8")
    stored_scores = re.findall(
        r"Accuracy:\s*([0-9.]+)", authors_text
    )

    if not stored_scores:
        raise ValueError(f"No stored accuracy: {authors_file}")

    authors_accuracy = float(stored_scores[-1])

    evidence_file = (
        REPO_DIR / "src/SEs/results"
        / f"stance_prediction_google_{year}.csv"
    )

    dataset_file = (
        REPO_DIR / "src/rag/evaluation"
        / f"misinfo-resources-{year}"
        / "topics"
        / f"misinfo-{year}-topics.xml"
    )

    # The original RAG functions use relative paths.
    os.chdir(REPO_DIR / "src/rag")

    context = rag.load_context(context_name)
    answers = rag.load_answers(year)
    evidence = rag.load_evidence(top, year)

    dataset_size = len(answers)
    expected_size = 49 if year == 2020 else 50

    if dataset_size != expected_size:
        raise ValueError(
            f"Expected {expected_size} questions, "
            f"found {dataset_size}"
        )

    for question in answers:
        if question not in evidence:
            raise ValueError(f"Missing evidence: {question}")

        if (
            not isinstance(evidence[question], str)
            or not evidence[question].strip()
        ):
            raise ValueError(f"Invalid evidence: {question}")

    if limit is not None:
        if not 1 <= limit <= dataset_size:
            raise ValueError("Invalid question limit")

        answers = dict(list(answers.items())[:limit])

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    output_root = (
        REPO_DIR / "reproduction/outputs/llama3/rag/phase2"
    )

    output_dir = (
        output_root
        / ("pilot" if limit is not None else "full")
        / str(year) / f"top-{top}" / prompt_type / run_id
    ).resolve()

    output_dir.relative_to(output_root)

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
        "num_ctx": rag.NUM_CTX,
        "mode": "rag",
        "prompt_type": prompt_type,
        "context_text": context,
        "top": top,
        "retrieval_source": "saved Google passages",
        "evidence_file": str(evidence_file.relative_to(REPO_DIR)),
        "evidence_sha256": sha256(evidence_file),
        "dataset_file": str(dataset_file.relative_to(REPO_DIR)),
        "dataset_sha256": sha256(dataset_file),
        "dataset": f"TREC HM {year}",
        "dataset_size": dataset_size,
        "number_questions": len(answers),
        "max_evidence_characters": max(
            len(evidence[q]) for q in answers
        ),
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
    print("Retrieval setting:", top)
    print("Questions:", len(answers))
    print("Context window:", rag.NUM_CTX)
    print("Output:", output_dir)

    start = time.perf_counter()

    try:
        try:
            accuracy = rag.ask(
                MODEL,
                context,
                evidence,
                answers,
                context_name,
                year,
                top,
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
                str(REPO_DIR / "reproduction/compare_answers.py"),
                str(authors_file),
                str(output_dir / filename),
                str(year),
            ])

            with open(output_dir / "comparison.txt", "x") as f:
                f.write(comparison + "\n")

            scores = re.search(
                r"accuracy authors: ([0-9.]+) "
                r"\| accuracy ours: ([0-9.]+)",
                comparison
            )

            if (
                not scores
                or scores[1] != f"{authors_accuracy:.2f}"
                or scores[2] != f"{accuracy:.2f}"
            ):
                raise ValueError("Independent accuracy check failed")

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
        "--year",
        type=int,
        required=True,
        choices=[2020, 2021, 2022],
    )

    parser.add_argument(
        "--top",
        type=int,
        required=True,
        choices=TOP_SETTINGS,
    )

    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    run_experiment(
        args.prompt,
        args.year,
        args.top,
        args.limit,
    )
