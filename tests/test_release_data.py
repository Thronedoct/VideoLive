import csv
import json
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

from scripts.prepare_data import check_media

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
        self.assertEqual(Counter(r["dataset"] for r in core), {"perception_test": 360, "captaincook4d": 40})
        self.assertEqual(Counter(r["dataset"] for r in train), {"perception_test": 1913, "captaincook4d": 363})
        sources = {}
        for row in core + train:
            check_media(row, sources)
            if row["dataset"] == "perception_test":
                self.assertEqual(row["video_path"], f'PerceptionTest/raw/valid/videos/{row["source_video_id"]}.mp4')
            for kind in ("video", "audio"):
                field = kind + "_path"
                if row.get(field):
                    path = Path(row[field])
                    self.assertFalse(path.is_absolute() or ".." in path.parts)
                    self.assertRegex(row["media_sha256"][kind], r"^[a-f0-9]{64}$")

        def hashes(cohort, kind):
            return {r["media_sha256"][kind] for r in cohort if r.get(kind + "_path")}

        for kind, counts in (("video", (400, 1100)), ("audio", (360, 1000))):
            test_files, train_files = hashes(core, kind), hashes(train, kind)
            self.assertEqual((len(test_files), len(train_files)), counts)
            self.assertTrue(test_files.isdisjoint(train_files))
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

    def test_separate_audio_and_repeated_sources(self):
        row = dict(trajectory_id="first", dataset="perception_test", source_video_id="video_6781",
                   video_path="valid/videos/video_6781.mp4", audio_path="valid/audios/video_6781.wav",
                   media_sha256={"video": "a" * 64, "audio": "b" * 64})
        sources = {}
        check_media(row, sources)
        check_media(dict(row, trajectory_id="second"), sources)
        video_hash = {"video": "a" * 64, "audio": "a" * 64}
        with self.assertRaisesRegex(ValueError, "expected separate audio"):
            check_media(dict(row, audio_path=row["video_path"], media_sha256=video_hash), {})
        with self.assertRaisesRegex(ValueError, "must differ"):
            check_media(dict(row, media_sha256=video_hash), {})
        with self.assertRaisesRegex(ValueError, "inconsistent media"):
            check_media(dict(row, media_sha256={"video": "a" * 64, "audio": "c" * 64}), sources)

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
            for line in readme.split("## Leaderboard", 1)[1].split("\n## ", 1)[0].splitlines()
            if line.startswith("|")
        ]
        systems = [row[0] for row in displayed[2:]]
        self.assertEqual(len(systems), len(set(systems)))
        self.assertTrue({"Human", "MMDuet2", "MMDuet2 + SPOT"}.issubset(systems))
        for system, *values in displayed[2:]:
            expected = [table[system][key] for key in ("lcs", "vat", "understanding", "decision", "overall")]
            self.assertEqual(values, expected, system)
