import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReleaseDataTests(unittest.TestCase):
    def test_manifest_cohorts_and_content_annotations(self):
        def rows(name):
            with (ROOT / "configs" / name).open() as stream:
                return [json.loads(line) for line in stream]

        core, train = rows("core400.jsonl"), rows("spot-train.jsonl")
        self.assertEqual((len(core), len(train)), (400, 2276))
        ids = {row["source_video_id"] for row in core}
        train_ids = {row["source_video_id"] for row in train}
        self.assertEqual((len(ids), len(train_ids)), (400, 1100))
        self.assertFalse(ids & train_ids)
        for row in core + train:
            for field in ("video_path", "audio_path"):
                if row.get(field):
                    path = Path(row[field])
                    self.assertFalse(path.is_absolute() or ".." in path.parts)
        by_id = {row["trajectory_id"]: row for row in core}
        with (ROOT / "examples/spot-four.jsonl").open() as stream:
            examples = [json.loads(line) for line in stream]
        self.assertCountEqual([r["transition_type"] for r in examples], ["stable", "a_to_b", "a_to_none", "none_to_a"])
        for row in examples:
            self.assertEqual(row, by_id[row["trajectory_id"]])
        with (ROOT / "results/composition/core400_figure_records.csv").open() as stream:
            figure = list(csv.DictReader(stream))
        self.assertCountEqual((row["trajectory_id"] for row in figure), by_id.keys())
        for row in figure:
            self.assertEqual(row["content_label"], by_id[row["trajectory_id"]][row["anchor_field"]])

    def test_public_scores_against_paper_table(self):
        with (ROOT / "results/core400.csv").open() as stream:
            table = {row["system"]: row for row in csv.DictReader(stream)}
        self.assertEqual(len(table), 31)
        spot = table["MMDuet2 + SPOT"]
        result = ROOT / "results/spot-core400"
        command = [sys.executable, "-m", "videolive", "score", "--core400", "--manifest", "configs/core400.jsonl"]
        for arg in ("traces", "judgments", "probes"):
            command.extend(["--" + arg, str(result / (arg + ".jsonl"))])
        summary = json.loads(subprocess.check_output(command, cwd=ROOT))
        expected = json.loads((result / "expected.json").read_text())
        for key, value in summary["metrics"].items():
            self.assertAlmostEqual(value, expected["metrics"][key])
            self.assertEqual(f"{value:.2f}", spot[key])
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        displayed = [
            [cell.strip() for cell in line.strip("|").split("|")]
            for line in readme.splitlines() if line.startswith("|")
        ]
        for system in ("MMDuet2", "MMDuet2 + SPOT"):
            row = table[system]
            self.assertIn([system, row["lcs"], row["vat"], row["understanding"], row["decision"], row["overall"]], displayed)
