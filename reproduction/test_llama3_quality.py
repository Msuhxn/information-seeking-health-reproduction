"""Regression tests for post-experiment Llama 3 refactoring."""

import json
import os
import runpy
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from reproduction import llama3_common as common
from reproduction import run_llama3
from reproduction import run_llama3_rag
from reproduction.compare_answers import compare_answers

ROOT = REPO / "reproduction/outputs/llama3"


class TestLlama3Quality(unittest.TestCase):

    def test_existing_phase2_comparisons(self):
        logs = list((ROOT / "phase2/full").rglob("run_log.json"))
        logs += list((ROOT / "rag/phase2/full").rglob("run_log.json"))

        self.assertEqual(len(logs), 51)

        for path in logs:
            log = json.loads(path.read_text())
            authors = REPO / log["authors_file"]
            ours = path.parent / authors.name
            year = int(log["dataset"].split()[-1])

            with self.subTest(run=str(path.parent)):
                expected = (
                    path.parent / "comparison.txt"
                ).read_text()

                actual = compare_answers(authors, ours, year)

                self.assertEqual(actual + "\n", expected)

    def test_dataset_limit(self):
        questions = {f"Q{i}": "yes" for i in range(50)}

        self.assertEqual(
            len(common.select_answers(questions, 2022, 3)),
            3
        )

        with self.assertRaises(ValueError):
            common.select_answers(questions, 2022, 0)

        with self.assertRaises(ValueError):
            common.select_answers(questions, 2020, None)

    def test_output_path_protection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()

            with self.assertRaises(ValueError):
                common.make_output_dir(root, "..")

    def test_existing_directory_protection(self):
        with TemporaryDirectory() as tmp:
            inference = Mock()

            with self.assertRaises(FileExistsError):
                common.execute_experiment(
                    inference, {}, Path(tmp), "test.txt", 2022
                )

            inference.assert_not_called()

    def test_summary_regression(self):
        relative_files = [
            "analysis/summary.csv",
            "phase2/analysis/few_shot_2022_summary.csv",
            "phase2/analysis/zero_shot_2020_2021_summary.csv",
            "phase2/analysis/rag_2020_2022_summary.csv",
        ]

        with TemporaryDirectory() as tmp:
            temp_repo = Path(tmp)
            temp_root = temp_repo / "reproduction/outputs/llama3"

            for name in relative_files:
                destination = temp_root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, destination)

            script = temp_repo / "reproduction/summarize_llama3.py"
            shutil.copyfile(
                REPO / "reproduction/summarize_llama3.py",
                script
            )

            runpy.run_path(str(script), run_name="__main__")

            for name in [
                "all_54_experiments.csv",
                "all_54_experiments_aggregate.csv",
            ]:
                relative = Path("phase2/analysis") / name

                self.assertEqual(
                    (ROOT / relative).read_bytes(),
                    (temp_root / relative).read_bytes()
                )

    def replay_saved_run(self, module, saved_dir, args, is_rag):
        original_cwd = Path.cwd()

        saved_log = json.loads(
            (saved_dir / "run_log.json").read_text()
        )

        filename = Path(saved_log["authors_file"]).name

        def fake_inference(*args, **kwargs):
            destination = Path(os.environ["OUTDIR"]) / filename

            with destination.open("xb") as f:
                f.write((saved_dir / filename).read_bytes())

            return saved_log["accuracy"]

        try:
            with TemporaryDirectory() as tmp:
                output = Path(tmp) / "mock-run"

                with (
                    patch.object(
                        common,
                        "collect_metadata",
                        return_value={"model": common.MODEL}
                    ),
                    patch.object(
                        module,
                        "make_output_dir",
                        return_value=output
                    ),
                    patch.dict(os.environ),
                ):
                    target = module.rag if is_rag else module

                    with patch.object(
                        target,
                        "ask",
                        side_effect=fake_inference
                    ) as mock_ask:
                        module.run_experiment(*args)
                        mock_ask.assert_called_once()

                actual = json.loads(
                    (output / "run_log.json").read_text()
                )

                self.assertEqual(
                    actual["accuracy"],
                    saved_log["accuracy"]
                )

                self.assertTrue(actual["comparison_completed"])
                self.assertIsNone(actual["errors"])

                self.assertEqual(
                    (output / "comparison.txt").read_bytes(),
                    (saved_dir / "comparison.txt").read_bytes()
                )

        finally:
            os.chdir(original_cwd)

    def test_few_shot_runner_without_inference(self):
        self.replay_saved_run(
            run_llama3,
            ROOT / (
                "phase2/full/few-shot/2022/1-shot/"
                "no-context/20261230_145800_249152"
            ),
            ("no-context", 2022, 1),
            False,
        )

    def test_rag_runner_without_inference(self):
        self.replay_saved_run(
            run_llama3_rag,
            ROOT / (
                "rag/phase2/full/2020/top-4/"
                "expert/20261230_160449_716148"
            ),
            ("expert", 2020, 4),
            True,
        )


if __name__ == "__main__":
    unittest.main()
