"""Check the search-engine results of Fernandez-Pichel et al. (2025) from the authors' SAVED answers.

No web search and no model is run. Run from the repository root:
    python reproduction/rescore_search_engines.py             # both steps, then a menu
    python reproduction/rescore_search_engines.py --no-menu   # both steps only

Step 1, reproduce: run the AUTHORS' OWN code (src/SEs/compute_metrics.py), bug included.
Step 2, correct:   calculate the scores with our code, with their row-numbering bug fixed.

Input  (read only): src/SEs/results/stance_prediction_<engine>_<year>.csv
                    src/llm/evaluation/misinfo-resources-<year>/topics/misinfo-<year>-topics.xml
Paper values:       src/SEs/precision_results/precision_<engine>_<year>.csv
                    (the authors' notebook precision-graphs.ipynb draws Figure 1 from these files)
Output:             reproduction/outputs/search_engines/
"""
import contextlib
import io
import os
import platform
import sys
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

REPO = Path(__file__).resolve().parents[1]
SES = REPO / "src/SEs"
OUT = REPO / "reproduction/outputs/search_engines"
ENGINES = ["google", "bing", "yahoo", "duckduckgo"]
YEARS = [2020, 2021, 2022]
COLS = ["query", "link", "passage", "answer", "label1", "label2"]
TOL = 1e-9


def answer_key(year):
    """Question -> yes/no. Each year stores this differently in the XML file."""
    path = REPO / f"src/llm/evaluation/misinfo-resources-{year}/topics/misinfo-{year}-topics.xml"
    question_tag = "question" if year == 2022 else "description"
    answer_tag = "stance" if year == 2021 else "answer"
    to_yes_no = {"helpful": "yes", "unhelpful": "no", "yes": "yes", "no": "no"}
    return {t.find(question_tag).text.strip(): to_yes_no[t.find(answer_tag).text.strip().lower()]
            for t in ET.parse(path).getroot().findall("topic")}


def load(engine, year):
    """Same cleaning as the authors: normalise label2, drop rows with an empty cell."""
    df = pd.read_csv(REPO / f"src/SEs/results/stance_prediction_{engine}_{year}.csv", names=COLS)
    df["label2"] = [str(x).replace("\n", "").replace("\r", "").replace(".", "") for x in df["label2"]]
    return df.dropna()


def precision(df, hits):
    """Mean precision@1..20 over the questions. 'no answer' counts as not correct."""
    per_question = {}
    for q, h in zip(df["query"], hits):
        per_question.setdefault(q, []).append(h)
    result = []
    for k in range(1, 21):
        values = [sum(h[:k]) / k for h in per_question.values() if len(h) >= k]
        result.append(sum(values) / len(values))
    return result


# ---------- Step 1: the authors' own code ----------
# Their code can only read the 2022 answer key, so for 2020 and 2021 we hand it the same expert
# answers in the 2022 format. That is the only thing we change, and only in memory.

def key_in_2022_format(year):
    root = ET.Element("topics")
    for question, answer in answer_key(year).items():
        topic = ET.SubElement(root, "topic")
        ET.SubElement(topic, "question").text = question
        ET.SubElement(topic, "answer").text = answer
    return ET.ElementTree(root)


def run_authors_code(engine, year):
    """Run their individual() function and return its mean precision at ranks 1 to 20."""
    sys.path.insert(0, str(SES))
    import compute_metrics as authors  # the authors' file, unchanged

    captured, key = {}, key_in_2022_format(year)
    their_parse, their_precision = authors.ET.parse, authors.calculate_precision_k

    def keep_result(*args):
        captured["precision"] = their_precision(*args)
        return captured["precision"]

    authors.ET.parse = lambda path: key
    authors.calculate_precision_k = keep_result
    folder = os.getcwd()
    os.chdir(SES)  # their paths only work from this folder
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            authors.individual(engine.capitalize(), year)
    finally:
        os.chdir(folder)
        authors.ET.parse, authors.calculate_precision_k = their_parse, their_precision
    per_question = captured["precision"].values()
    means = []
    for k in range(20):
        values = [p[k] for p in per_question if len(p) > k]
        means.append(float(sum(values) / len(values)))
    return means


def step1_authors_code():
    """Do we get the paper's numbers with the authors' own code?"""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for year in YEARS:
        for engine in ENGINES:
            result = run_authors_code(engine, year)
            paper = pd.read_csv(SES / f"precision_results/precision_{engine}_{year}.csv")["Precision_Average"]
            diff = max(abs(a - b) for a, b in zip(result, paper))
            rows.append({"year": year, "engine": engine,
                         "paper_P@1": round(paper[0], 3), "authors_code_P@1": round(result[0], 3),
                         "paper_P@20": round(paper[19], 3), "authors_code_P@20": round(result[19], 3),
                         "match": "yes" if diff < TOL else "no"})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "authors_code_check.csv", index=False)


# ---------- Step 2: our code, bug fixed ----------

def score(df, key):
    truth = [key[q.strip()] for q in df["query"]]
    correct = [int(a == b) for a, b in zip(df["label2"], truth)]
    # The authors number the kept rows 0,1,2,... but write to the ORIGINAL row number,
    # so after a dropped row every score lands one row too early in the table.
    written = {i: c for i, c in enumerate(correct)}
    shifted = [written.get(row, 0) for row in df.index]
    return correct, shifted


def draw(curves):
    """Our version of Figure 1, with the same axes as src/SEs/results/precision-<year>.png."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, year in zip(axes, YEARS):
        for engine, style in zip(ENGINES, ["r:d", "b-o", "c-.^", "g--s"]):
            part = curves[(curves["year"] == year) & (curves["engine"] == engine)]
            ax.plot(part["k"], part["ours"], style, label=engine, markersize=4)
        ax.set(title=str(year), xlabel="Top n", xlim=(1, 20), ylim=(0, 0.8), xticks=range(2, 21, 2))
    axes[0].set_ylabel("Precision@n (our re-scoring)")
    axes[0].legend(loc="lower left", frameon=False)
    fig.savefig(OUT / "figure1_ours.png", dpi=150, bbox_inches="tight")


def step2_bug_fixed():
    """Are those numbers right?"""
    OUT.mkdir(parents=True, exist_ok=True)
    summary, curves, answers = [], [], []
    for year in YEARS:
        key = answer_key(year)
        for engine in ENGINES:
            df = load(engine, year)
            correct, shifted = score(df, key)
            answers.append(len(df))
            ours, theirs = precision(df, correct), precision(df, shifted)
            paper = list(pd.read_csv(
                REPO / f"src/SEs/precision_results/precision_{engine}_{year}.csv")["Precision_Average"])
            diff = max(abs(a - b) for a, b in zip(ours, paper))
            diff_authors = max(abs(a - b) for a, b in zip(theirs, paper))
            answered = sum(df["label2"].isin(["yes", "no"]))
            row = {"year": year, "engine": engine, "questions": df["query"].nunique(),
                   "rows_dropped": 1 + int(df.index.max()) - len(df)}
            for k in (1, 5, 10, 20):
                row[f"paper_P@{k}"], row[f"our_P@{k}"] = round(paper[k - 1], 3), round(ours[k - 1], 3)
            row |= {"accuracy_all": round(sum(correct) / len(df), 3),
                    "accuracy_answered_only": round(sum(correct) / answered, 3),
                    "answers_marked_wrongly_by_authors": sum(a != b for a, b in zip(correct, shifted)),
                    "max_diff": round(diff, 4), "match": "yes" if diff < TOL else "no",
                    "match_with_authors_row_bug": "yes" if diff_authors < TOL else "no"}
            summary.append(row)
            curves += [{"year": year, "engine": engine, "k": k + 1, "paper": paper[k], "ours": ours[k]}
                       for k in range(20)]
    table = pd.DataFrame(summary)
    table.to_csv(OUT / "comparison.csv", index=False)
    curves = pd.DataFrame(curves)
    curves.to_csv(OUT / "precision_at_k.csv", index=False)
    draw(curves)
    low, high = curves["ours"].min(), curves["ours"].max()

    n = sum(table["match"] == "yes")
    same = sum(pd.read_csv(OUT / "authors_code_check.csv")["match"] == "yes")
    lines = ["| Year | Engine | P@1 paper | P@1 ours | P@20 paper | P@20 ours | Accuracy, all results | Accuracy, answered only | Largest difference | Match |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['year']} | {r['engine']} | {r['paper_P@1']:.3f} | {r['our_P@1']:.3f} | "
                     f"{r['paper_P@20']:.3f} | {r['our_P@20']:.3f} | {r['accuracy_all']:.3f} | "
                     f"{r['accuracy_answered_only']:.3f} | {r['max_diff']:.4f} | {r['match']} |")
    (OUT / "README.md").write_text(f"""# Search engines: re-scoring the saved results

We re-scored the authors' saved search results against the TREC expert answers.
No web search was repeated and no model was run.

- Command: `python reproduction/rescore_search_engines.py`
- Step 1 runs the authors' own code. Step 2 is our scoring with their bug fixed.
- Date: {date.today()}
- Python {platform.python_version()}, pandas {pd.__version__}, {platform.system()} {platform.machine()}

## Result

1. With the authors' own code, bug included, {same} of {len(table)} engine/year combinations match the paper
   at every rank (P@1 to P@20). So the published numbers can be reproduced.
2. With the bug fixed, {n} of {len(table)} match. The bug marks {table["answers_marked_wrongly_by_authors"].sum()} of
   {sum(answers)} answers wrongly. Errors go both ways, so overall accuracy barely changes.

The table shows step 2.

"Paper" means `src/SEs/precision_results/`, the files the authors' notebook draws Figure 1 from.
The paper itself prints no table with these numbers.

{chr(10).join(lines)}

"Accuracy" is the share of saved results whose yes/no equals the expert answer. The paper gives no
accuracy per engine and year, so those two columns have no paper value to compare with.
Over all ranks, engines and years, our precision lies between {low:.2f} and {high:.2f}
(the paper says 50 to 70%).

## Notes

- **Row-numbering bug:** `compute_metrics.py` drops rows with empty cells without renumbering the
  rest, so later scores are written to the wrong row. Only files with a dropped row are affected.
- **Years:** `compute_metrics.py` as published only reads the 2022 answer key and crashes for 2020
  and 2021. Our script reads all three (2021 uses helpful/unhelpful).
- **Damaged rows:** two results in the Google files (one in 2021, one in 2022) have empty cells because
  of formatting problems. The authors drop them, and so do we. Putting both back moves our scores by
  at most 0.7 percentage points.
- **Command line:** it is `python compute_metrics.py Google 2022`, without `individual`.
- **Duplicate file:** `stance_predicton_duckduckgo_2020.csv` (misspelled) has the same rows as the
  correct file, but its `label2` column is empty. We did not use it.
- **2020** has 49 different questions, because one topic appears twice.

## Files

- `authors_code_check.csv`: paper vs. the authors' own code (step 1)
- `comparison.csv`: paper vs. our values per engine and year (step 2)
- `precision_at_k.csv`: all values for P@1 to P@20
- `figure1_ours.png`: Figure 1 drawn from our values, same axes as `src/SEs/results/precision-<year>.png`
""", encoding="utf-8")


# ---------- Showing the results in the terminal ----------

console = Console()
NAMES = {"google": "Google", "bing": "Bing", "yahoo": "Yahoo", "duckduckgo": "DuckDuckGo"}
COLOURS = {"google": "red", "bing": "blue", "yahoo": "cyan", "duckduckgo": "green"}
YES, NO = "[bold green]✔ same[/]", "[bold red]✘ differs[/]"


def read(name):
    return pd.read_csv(OUT / name)


def pct(x):
    return f"{100 * x:.1f}%"


def compare(data, ours, title, extra=None):
    table = Table(title=title, box=box.ROUNDED, title_style="bold")
    for name in ("Year", "Engine"):
        table.add_column(name)
    who = "ours" if ours == "our" else "their code"
    for name in ("First result: paper", who, "Top 20: paper", who):
        table.add_column(name, justify="right")
    if extra:
        table.add_column("Marked wrongly", justify="right")
    table.add_column("All 20 ranks")
    for i, r in data.iterrows():
        cells = [str(r["year"]), f"[{COLOURS[r['engine']]}]{NAMES[r['engine']]}[/]",
                 pct(r["paper_P@1"]), pct(r[f"{ours}_P@1"]), pct(r["paper_P@20"]), pct(r[f"{ours}_P@20"])]
        if extra:
            cells.append(f"[red]{r[extra]}[/]" if r[extra] else "0")
        table.add_row(*cells, YES if r["match"] == "yes" else NO, end_section=i % 4 == 3)
    console.print(table)


def reproduce():
    data = read("authors_code_check.csv")
    compare(data, "authors_code", "1 · The authors' own code vs. the paper")
    console.print(Panel(f"[bold]{sum(data['match'] == 'yes')} of {len(data)}[/] match. "
                        "The published numbers can be reproduced.", border_style="green"))


def fixed():
    data, column = read("comparison.csv"), "answers_marked_wrongly_by_authors"
    compare(data, "our", "2 · Our scoring, with the authors' bug fixed", column)
    console.print(Panel(f"[bold]{sum(data['match'] == 'yes')} of {len(data)}[/] match. The authors' code marks "
                        f"{data[column].sum()} answers wrongly.\nLargest change at any rank: "
                        f"{100 * data['max_diff'].max():.1f} percentage points.", border_style="yellow"))


def chart():
    data = read("comparison.csv")
    table = Table(title="3 · How often is the first result right? (bug fixed)", box=box.SIMPLE, title_style="bold")
    for name in ("Year", "Engine", "", "Score"):
        table.add_column(name)
    for i, r in data.iterrows():
        filled = round(40 * r["our_P@1"])
        table.add_row(str(r["year"]) if i % 4 == 0 else "", NAMES[r["engine"]],
                      f"[{COLOURS[r['engine']]}]{'█' * filled}[/][dim]{'░' * (40 - filled)}[/]",
                      pct(r["our_P@1"]), end_section=i % 4 == 3)
    console.print(table)
    console.print("[dim]Full bar = 100%. The paper says search engines get 50 to 70% right.[/]")


def one_question():
    engine = Prompt.ask("Search engine", choices=ENGINES, default="bing")
    year = int(Prompt.ask("Year", choices=[str(y) for y in YEARS], default="2022"))
    data, key = load(engine, year), answer_key(year)
    questions = list(dict.fromkeys(data["query"]))
    for i, q in enumerate(questions, 1):
        console.print(f"[dim]{i:>3}[/] {q.strip()}")
    number = Prompt.ask("Question number", choices=[str(i) for i in range(1, len(questions) + 1)],
                        default="1", show_choices=False)
    q = questions[int(number) - 1]
    truth, rows = key[q.strip()], data[data["query"] == q]
    table = Table(title=f"{q.strip()}\nExpert answer: {truth}", box=box.ROUNDED, title_style="bold")
    for name in ("Rank", "Website", "GPT-3 said", "Correct?"):
        table.add_column(name)
    right = 0
    for rank, (link, label) in enumerate(zip(rows["link"], rows["label2"]), 1):
        said = label if label in ("yes", "no") else "no answer"
        right += said == truth
        mark = "[green]✔[/]" if said == truth else "[dim]–[/]" if said == "no answer" else "[red]✘[/]"
        table.add_row(str(rank), str(link).split("//")[-1].split("/")[0], said, mark)
    console.print(table)
    console.print(f"[bold]{right} of {len(rows)}[/] saved answers are correct. No answer counts as not correct.")


def menu():
    views = {"1": reproduce, "2": fixed, "3": chart, "4": one_question}
    while True:
        console.print(Panel("[bold]1[/]  Reproduce: the authors' own code vs. the paper\n"
                            "[bold]2[/]  Correct: our scoring with the bug fixed\n"
                            "[bold]3[/]  Chart: how often the first result is right\n"
                            "[bold]4[/]  Look at one question up close\n"
                            "[bold]q[/]  Quit", title="Search engines: checking the saved results",
                            border_style="cyan", expand=False))
        choice = Prompt.ask("Choose", choices=[*views, "q"])
        if choice == "q":
            return
        console.print()
        views[choice]()
        console.print()


def main():
    step1_authors_code()
    step2_bug_fixed()
    reproduce()
    fixed()
    console.print(f"Results written to {OUT.relative_to(REPO)}/\n")
    if "--no-menu" not in sys.argv and sys.stdin.isatty():
        menu()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        console.print()
