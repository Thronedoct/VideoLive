try:
    import fcntl
except ImportError:
    fcntl = None
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from videolive.cli import main
from videolive.semantics import build_judge_task


@unittest.skipIf(fcntl is None, "the GPU judge uses POSIX file locks")
class JudgeResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.model = root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}")
        self.tasks = [build_judge_task(question="What is happening?", reference="pouring", prediction=p)
                      for p in ("pouring", "stirring", "opening a jar")]
        self.source = root / "tasks.jsonl"
        self.write_tasks(self.tasks)
        self.output = root / "verdicts.jsonl"
        self.partial = root / "verdicts.jsonl.partial"
        self.record = root / "verdicts.jsonl.run.json"

    def write_tasks(self, tasks):
        self.source.write_text("".join(json.dumps(t) + "\n" for t in tasks))

    def run_cli(self, *options, output=None):
        main(["judge", "--tasks", str(self.source), "--model", str(self.model),
              "--output", str(output or self.output), *options])

    def verdicts(self, tasks, model):
        for t in tasks:
            yield {"task_id": t["task_id"], "correct": t == self.tasks[0]}

    def interrupt(self):
        def stop(tasks, model):
            yield next(self.verdicts(tasks, model))
            raise KeyboardInterrupt()
        with patch("videolive.local_judge._generate", side_effect=stop), self.assertRaises(KeyboardInterrupt):
            self.run_cli()
        self.assertFalse(self.output.exists())
        self.assertEqual(len(self.partial.read_bytes().splitlines()), 1)

    def test_resume_and_uninterrupted_outputs_match(self):
        self.interrupt()
        with self.partial.open("ab") as f:
            f.write(b'{"task_id":"torn')
        with patch("videolive.local_judge._generate", side_effect=self.verdicts) as generate:
            self.run_cli("--resume")
            generate.assert_called_once_with(self.tasks[1:], self.model)
            self.run_cli("--resume")
            self.assertEqual(generate.call_count, 1)
            reference = self.output.with_name("continuous.jsonl")
            self.run_cli(output=reference)
        self.assertEqual(self.output.read_bytes(), reference.read_bytes())
        self.assertFalse(self.partial.exists())

    def test_refuses_changed_inputs_or_broken_committed_rows(self):
        self.interrupt()
        saved = self.partial.read_bytes()
        self.write_tasks(self.tasks[::-1])
        with self.assertRaises(SystemExit):
            self.run_cli("--resume")
        self.assertEqual(saved, self.partial.read_bytes())
        self.write_tasks(self.tasks)
        self.partial.write_bytes(saved + saved)
        with self.assertRaises(SystemExit):
            self.run_cli("--resume")
        self.partial.write_bytes(saved)
        (self.model / "config.json").write_text('{"changed":true}')
        with self.assertRaises(SystemExit):
            self.run_cli("--resume")
        self.assertEqual(saved, self.partial.read_bytes())

    def test_rejects_unidentified_partial_and_concurrent_writer(self):
        self.partial.write_bytes(b"")
        with self.assertRaises(SystemExit):
            self.run_cli("--resume")
        self.partial.unlink()
        with self.record.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(SystemExit):
                self.run_cli()
        with patch("videolive.local_judge._generate", side_effect=self.verdicts):
            self.run_cli()
        with self.assertRaises(SystemExit):
            self.run_cli()
