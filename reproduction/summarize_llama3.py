import csv
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "reproduction/outputs/llama3"
ANALYSIS = ROOT / "phase2/analysis"

sources = [
    (
        1, "zero-shot", 2022,
        ROOT / "analysis/summary.csv"
    ),
    (
        2, "few-shot", 2022,
        ANALYSIS / "few_shot_2022_summary.csv"
    ),
    (
        2, "zero-shot", None,
        ANALYSIS / "zero_shot_2020_2021_summary.csv"
    ),
    (
        2, "rag", None,
        ANALYSIS / "rag_2020_2022_summary.csv"
    ),
]

rows = []
seen = set()

for phase, mode, default_year, source in sources:
    with source.open(newline="") as f:
        for r in csv.DictReader(f):
            year = int(r.get("year", default_year))
            n = int(r["questions"])

            authors = float(
                r.get("authors_accuracy", r.get("paper_accuracy"))
            )

            ours = float(r["reproduced_accuracy"])

            if mode == "few-shot":
                shots = int(r["shots"])
            elif mode == "zero-shot":
                shots = 0
            else:
                shots = ""

            top = int(r["top"]) if mode == "rag" else ""

            key = (mode, year, r["prompt"], shots, top)

            assert key not in seen, f"Duplicate: {key}"
            seen.add(key)

            identical = int(r["identical_predictions"])
            different = int(r["different_predictions"])

            assert identical + different == n

            rows.append({
                "phase": phase,
                "mode": mode,
                "year": year,
                "prompt": r["prompt"],
                "shots": shots,
                "top": top,
                "questions": n,
                "authors_accuracy": authors,
                "reproduced_accuracy": ours,
                "difference_pp": round((ours-authors)*100, 4),
                "authors_correct": round(authors*n),
                "reproduced_correct": round(ours*n),
                "identical_predictions": identical,
                "different_predictions": different,
                "agreement": identical/n,
                "runtime_seconds": float(r["runtime_seconds"]),
                "seconds_per_question": float(
                    r["seconds_per_question"]
                ),
                "summary_source": str(source.relative_to(REPO)),
                "run_directory": r.get("run_directory", "")
            })

expected = (
    {
        ("zero-shot", year, prompt, 0, "")
        for year in [2020, 2021, 2022]
        for prompt in ["no-context", "non-expert", "expert"]
    }
    |
    {
        ("few-shot", 2022, prompt, shots, "")
        for prompt in ["no-context", "non-expert", "expert"]
        for shots in [1, 2, 3]
    }
    |
    {
        ("rag", year, prompt, "", top)
        for year in [2020, 2021, 2022]
        for prompt in ["no-context", "expert"]
        for top in [1, 2, 3, 4, 5, 123]
    }
)

assert seen == expected
assert len(rows) == 54

output = ANALYSIS / "all_54_experiments.csv"

with output.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

aggregates = []

for mode in ["zero-shot", "few-shot", "rag", "all"]:
    group = [
        r for r in rows
        if mode == "all" or r["mode"] == mode
    ]

    n = sum(r["questions"] for r in group)
    a = sum(r["authors_correct"] for r in group)
    o = sum(r["reproduced_correct"] for r in group)
    same = sum(r["identical_predictions"] for r in group)
    runtime = sum(r["runtime_seconds"] for r in group)

    aggregates.append({
        "mode": mode,
        "experiments": len(group),
        "predictions": n,
        "authors_correct": a,
        "reproduced_correct": o,
        "authors_accuracy": a/n,
        "reproduced_accuracy": o/n,
        "difference_pp": (o-a)/n*100,
        "identical_predictions": same,
        "agreement": same/n,
        "runtime_seconds": runtime
    })

    print(f"\n===== {mode.upper()} =====")
    print("Experiments:", len(group))
    print("Predictions:", n)
    print(f"Authors accuracy: {a/n:.2%}")
    print(f"Reproduced accuracy: {o/n:.2%}")
    print(f"Difference: {(o-a)/n*100:+.2f} pp")
    print(f"Agreement: {same/n:.2%}")
    print(f"Runtime: {runtime:.2f} seconds")

aggregate_file = ANALYSIS / "all_54_experiments_aggregate.csv"

with aggregate_file.open("x", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=aggregates[0].keys()
    )
    writer.writeheader()
    writer.writerows(aggregates)

print("\nDetailed summary:", output)
print("Aggregate summary:", aggregate_file)
print("All 54 experiment configurations validated.")
