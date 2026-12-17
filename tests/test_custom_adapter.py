import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CustomAdapterTest(unittest.TestCase):
    def test_cpu_demo_from_repository_root(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "demo"
            cmd = [sys.executable, "-m", "examples.custom_model.run", "--output", str(output)]
            report = json.loads(subprocess.check_output(cmd, cwd=ROOT))
            self.assertEqual(report["metrics"]["lcs"], 100)
            self.assertEqual(report["metrics"]["vat"], 100)

            def read(name):
                return [json.loads(line) for line in (output / name).read_bytes().splitlines()]

            self.assertEqual(len(read("tasks.jsonl")), 4)
            self.assertEqual([p["model_action"] for p in read("probe.jsonl")],
                             ["WAIT", "ANSWER", "WAIT", "REPAIR"])
            changes = [(e["media_time_ms"], e["payload"]["text"])
                       for e in read("natural.jsonl") if e["event_type"] == "agent_action"]
            self.assertEqual(changes, [(500, "pouring"), (2500, "stirring")])
            self.assertNotEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode, 0)
