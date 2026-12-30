import argparse
import hashlib
import os
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from reproduction.llama3_common import (
    MODEL,
    NUM_CTX,
    YEARS,
    select_answers,
    make_output_dir,
    make_log,
    execute_experiment,
)

# Configure context size before importing the RAG module.
os.environ["NUM_CTX"] = str(NUM_CTX)

from src.rag import retrieval_based as rag

PROMPTS = {
    "no-context": "",
    "expert": "expert",
}

TOP_SETTINGS = (1, 2, 3, 4, 5, 123)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_evidence(answers, evidence):
    for question in answers:
        if question not in evidence:
            raise ValueError(f"Missing evidence: {question}")

        if (
            not isinstance(evidence[question], str)
            or not evidence[question].strip()
        ):
            raise ValueError(f"Invalid evidence: {question}")


def evidence_metadata(year, answers, evidence):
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

    return {
        "mode": "rag",
        "retrieval_source": "saved Google passages",
        "evidence_file": str(
            evidence_file.relative_to(REPO_DIR)
        ),
        "evidence_sha256": sha256(evidence_file),
        "dataset_file": str(
            dataset_file.relative_to(REPO_DIR)
        ),
        "dataset_sha256": sha256(dataset_file),
        "max_evidence_characters": max(
            len(evidence[q]) for q in answers
        ),
    }


def run_experiment(prompt_type, year, top, limit=None):
    if year not in YEARS or top not in TOP_SETTINGS:
        raise ValueError("Unsupported dataset year or retrieval setting")

    if rag.NUM_CTX != NUM_CTX:
        raise RuntimeError("Unexpected context window")

    context_name = PROMPTS[prompt_type]
    filename = f"{context_name}{year}_{top}.txt"

    authors_file = (
        REPO_DIR / "src/rag/outputs/llama3" / filename
    )

    os.chdir(REPO_DIR / "src/rag")

    context = rag.load_context(context_name)
    full_answers = rag.load_answers(year)
    evidence = rag.load_evidence(top, year)

    answers = select_answers(full_answers, year, limit)
    validate_evidence(full_answers, evidence)

    output_root = (
        REPO_DIR / "reproduction/outputs/llama3/rag/phase2"
    )

    output_dir = make_output_dir(
        output_root,
        "pilot" if limit is not None else "full",
        str(year),
        f"top-{top}",
        prompt_type,
    )

    log = make_log(
        prompt_type,
        context,
        year,
        len(full_answers),
        len(answers),
        authors_file,
        limit is not None,
    )

    log.update(evidence_metadata(year, answers, evidence))
    log["top"] = top

    print("Model:", MODEL)
    print("Year:", year)
    print("Prompt:", prompt_type)
    print("Retrieval setting:", top)
    print("Questions:", len(answers))
    print("Context window:", rag.NUM_CTX)
    print("Output:", output_dir)

    execute_experiment(
        lambda: rag.ask(
            MODEL,
            context,
            evidence,
            answers,
            context_name,
            year,
            top,
        ),
        log,
        output_dir,
        filename,
        year,
        verify=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("prompt", choices=list(PROMPTS))

    parser.add_argument(
        "--year",
        type=int,
        required=True,
        choices=YEARS,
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
