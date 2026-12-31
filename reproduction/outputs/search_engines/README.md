# Search engines: re-scoring the saved results

We re-scored the authors' saved search results against the TREC expert answers.
No web search was repeated and no model was run.

- Command: `python reproduction/rescore_search_engines.py`
- Step 1 runs the authors' own code. Step 2 is our scoring with their bug fixed.
- Date: 2026-12-30
- Python 3.12.10, pandas 3.1.2, Darwin arm64

## Result

1. With the authors' own code, bug included, 12 of 12 engine/year combinations match the paper
   at every rank (P@1 to P@20). So the published numbers can be reproduced.
2. With the bug fixed, 10 of 12 match. The bug marks 252 of
   11851 answers wrongly. Errors go both ways, so overall accuracy barely changes.

The table shows step 2.

"Paper" means `src/SEs/precision_results/`, the files the authors' notebook draws Figure 1 from.
The paper itself prints no table with these numbers.

| Year | Engine | P@1 paper | P@1 ours | P@20 paper | P@20 ours | Accuracy, all results | Accuracy, answered only | Largest difference | Match |
|---|---|---|---|---|---|---|---|---|---|
| 2020 | google | 0.531 | 0.531 | 0.516 | 0.516 | 0.514 | 0.800 | 0.0000 | yes |
| 2020 | bing | 0.612 | 0.612 | 0.547 | 0.547 | 0.540 | 0.848 | 0.0000 | yes |
| 2020 | yahoo | 0.490 | 0.490 | 0.496 | 0.496 | 0.492 | 0.828 | 0.0000 | yes |
| 2020 | duckduckgo | 0.592 | 0.592 | 0.516 | 0.516 | 0.515 | 0.846 | 0.0000 | yes |
| 2021 | google | 0.580 | 0.580 | 0.455 | 0.455 | 0.461 | 0.759 | 0.0360 | no |
| 2021 | bing | 0.580 | 0.580 | 0.499 | 0.499 | 0.499 | 0.734 | 0.0000 | yes |
| 2021 | yahoo | 0.480 | 0.480 | 0.474 | 0.474 | 0.470 | 0.725 | 0.0000 | yes |
| 2021 | duckduckgo | 0.542 | 0.542 | 0.505 | 0.505 | 0.505 | 0.742 | 0.0000 | yes |
| 2022 | google | 0.660 | 0.640 | 0.613 | 0.613 | 0.618 | 0.813 | 0.0200 | no |
| 2022 | bing | 0.700 | 0.700 | 0.571 | 0.571 | 0.576 | 0.777 | 0.0000 | yes |
| 2022 | yahoo | 0.700 | 0.700 | 0.581 | 0.581 | 0.569 | 0.809 | 0.0000 | yes |
| 2022 | duckduckgo | 0.640 | 0.640 | 0.564 | 0.564 | 0.564 | 0.776 | 0.0000 | yes |

"Accuracy" is the share of saved results whose yes/no equals the expert answer. The paper gives no
accuracy per engine and year, so those two columns have no paper value to compare with.
Over all ranks, engines and years, our precision lies between 0.46 and 0.70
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
