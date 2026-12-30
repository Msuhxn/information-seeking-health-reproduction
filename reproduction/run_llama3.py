import argparse
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from src.llm.llama3 import load_answers, load_context, ask

from reproduction.llama3_common import (
    MODEL,
    YEARS,
    select_answers,
    make_output_dir,
    make_log,
    execute_experiment,
)

PROMPTS = {
    "no-context": "",
    "non-expert": "nonexpert",
    "expert": "expert",
}

SHOT_SETTINGS = (0, 1, 2, 3)


def run_experiment(prompt_type, year, shots, limit=None):
    if year not in YEARS or shots not in SHOT_SETTINGS:
        raise ValueError("Unsupported dataset year or shot count")

    context_name = PROMPTS[prompt_type]
    mode = "few-shot" if shots else "zero-shot"

    filename = f"{context_name}{year}.txt"
    if shots:
        filename += f"_{shots}"

    authors_file = (
        REPO_DIR / "src/llm/outputs"
        / mode / "llama3" / filename
    )

    full_answers = load_answers(year)
    context = load_context(context_name)

    answers = select_answers(full_answers, year, limit)

    output_root = (
        REPO_DIR / "reproduction/outputs/llama3/phase2"
    )

    output_dir = make_output_dir(
        output_root,
        "pilot" if limit is not None else "full",
        mode,
        str(year),
        f"{shots}-shot",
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

    log["few_shot_examples"] = shots

    print("Model:", MODEL)
    print("Year:", year)
    print("Prompt:", prompt_type)
    print("Shots:", shots)
    print("Questions:", len(answers))
    print("Output:", output_dir)

    execute_experiment(
        lambda: ask(
            MODEL,
            answers,
            context,
            context_name,
            year,
            shots=shots,
        ),
        log,
        output_dir,
        filename,
        year,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("prompt", choices=list(PROMPTS))

    parser.add_argument(
        "--year",
        type=int,
        choices=YEARS,
        default=2022,
    )

    parser.add_argument(
        "--shots",
        type=int,
        choices=SHOT_SETTINGS,
        default=0,
    )

    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    run_experiment(
        args.prompt,
        args.year,
        args.shots,
        args.limit,
    )
