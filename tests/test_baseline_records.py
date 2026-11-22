import csv
import gzip
import json
import statistics
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class BaselineTests(unittest.TestCase):
    def test_aggregate_baselines(self):
        directory = ROOT / "results/baselines"
        metrics = defaultdict(lambda: defaultdict(list))
        seen = defaultdict(set)
        with gzip.open(directory / "trajectory-scores.jsonl.gz", "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                system, tid = row.pop("system"), row.pop("trajectory_id")
                self.assertNotIn(tid, seen[system])
                seen[system].add(tid)
                for metric, value in row.items():
                    if value is not None:
                        metrics[system][metric].append(value)
        with (ROOT / "results/core400.csv").open() as stream:
            table = {row["system"]: row for row in csv.DictReader(stream)}
        with (directory / "coverage.csv").open() as stream:
            coverage = {r["system"]: r for r in csv.DictReader(stream)}
        self.assertEqual(set(metrics), set(table) - {"Human", "MMDuet2 + SPOT"})
        with (ROOT / "configs/core400.jsonl").open() as stream:
            cohort = {json.loads(line)["trajectory_id"] for line in stream}
        partial_systems = {"Qwen3.5-Omni-Flash-Realtime", "Qwen3.8-Omni-Flash-Realtime"}
        missing = {"captaincook4d:16_20:natural_eval_v2:a_to_none:gap_21_22:complete_v3"}
        for system, values in metrics.items():
            expected_ids = cohort - missing if system in partial_systems else cohort
            self.assertSetEqual(seen[system], expected_ids, system)
            self.assertEqual(len(seen[system]), int(coverage[system]["scored_trajectories"]))
            self.assertEqual(len(values), 8)
            for metric, column in values.items():
                self.assertAlmostEqual(statistics.mean(column), float(table[system][metric]), delta=0.005001)
        for filename, field in [("publications", "event_reference_judgments"), ("phase-probes", "phase_records")]:
            counts = Counter()
            with gzip.open(directory / (filename + ".jsonl.gz"), "rt", encoding="utf-8") as stream:
                for line in stream:
                    r = json.loads(line)
                    self.assertIn(r["trajectory_id"], seen[r["system"]])
                    counts[r["system"]] += 1
            for system, row in coverage.items():
                self.assertEqual(counts[system], int(row[field]))
