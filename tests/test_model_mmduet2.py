from pathlib import Path
import tempfile
import unittest

from videolive.models.media import frame_paths
from videolive.models.mmduet2 import CONTENT_PROMPT, native_action, native_prompt
from videolive.models.run import natural_events, phase_queries


class Session:
    def __init__(self):
        self.calls = []

    def clear_frames(self):
        pass

    def reset(self, prompt):
        self.prompt = prompt
        self.turns = []

    def turn(self, paths, time_ms, public, question):
        self.calls.append((self.prompt, tuple(paths), time_ms, public, question))
        if self.prompt == CONTENT_PROMPT:
            return "ANSWER", "opening the lid"
        self.turns.append(time_ms)
        return native_action("opening the lid" if len(self.turns) == 2 else "NO REPLY", public)


class MMDuet2Test(unittest.TestCase):
    def setUp(self):
        self.row = dict(trajectory_id="demo", duration_ms=1250, question="What is happening?",
                        lifecycle_type="changed", answer_valid_from_ms=500, answer_invalidated_at_ms=1000,
                        repair_valid_from_ms=1100, reference_answer_before="opening the lid",
                        reference_answer_after="closing the lid")
        self.frames = {0: "f0", 500: "f1", 1000: "f2"}

    def test_stream_and_off_grid_endpoint(self):
        session = Session()
        rows = list(natural_events(session, self.row, self.frames))
        self.assertEqual([row["media_time_ms"] for row in rows], [500, 1000, 1250, 1250])
        self.assertEqual(rows[1]["payload"]["action_event_id"], "demo:action:0")
        self.assertEqual(session.calls[0][4], self.row["question"])
        self.assertEqual(session.calls[0][1], ("f0", "f1"))
        self.assertEqual(session.calls[-1][1:], ((), 1250, "opening the lid", None))
        self.assertEqual(rows[0]["event_type"], "model_decision")
        self.assertEqual(rows[-1]["event_type"], "episode_end")

    def test_phase_evidence_and_state(self):
        session = Session()
        rows = phase_queries(session, self.row, self.frames)
        self.assertEqual(len(rows), 4)
        self.assertFalse(rows[0]["belief_applicable"])
        self.assertEqual(rows[-1]["belief_probe_text"], "opening the lid")
        self.assertEqual(rows[-1]["public_belief_before"], "opening the lid")
        for prompt, paths, t, public, question in session.calls:
            self.assertTrue(all(int(frame[1:]) * 500 <= t for frame in paths))
            if prompt == CONTENT_PROMPT:
                self.assertIsNone(public)
        self.assertEqual(rows[-1]["current_reference"], "closing the lid")

    def test_short_clip_decides_at_endpoint_with_its_opening_frame(self):
        session = Session()
        row = dict(self.row, duration_ms=125)
        records = list(natural_events(session, row, {0: "f0"}))
        self.assertEqual([r["media_time_ms"] for r in records], [125, 125])
        self.assertEqual(session.calls[0][1:], (("f0",), 125, None, row["question"]))

    def test_reply_and_frame_cache(self):
        self.assertEqual(native_action("NO REPLY<|im_end|>", "jump"), ("WAIT", ""))
        self.assertEqual(native_action("NONE", None), ("ANSWER", "NONE"))
        self.assertEqual(native_action("walk", "jump"), ("REPAIR", "walk"))
        self.assertEqual(native_prompt(500, "walk", None), 'Current public answer: "walk". Current stream time: 500 ms.')
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                frame_paths(self.row, tmp)
            # An old path-only cache must never silently satisfy another input.
            directory = Path(tmp) / "demo/frames"
            directory.mkdir(parents=True)
            for t in self.frames:
                (directory / f"frame_{t:08d}.jpg").touch()
            with self.assertRaises(FileNotFoundError):
                frame_paths(self.row, tmp)

    def test_rgb_cache_is_bounded_and_returns_isolated_images(self):
        from unittest.mock import patch
        from videolive.models.media import FrameCache

        class Image:
            width = height = 10

            def copy(self):
                return Image()

        cache = FrameCache(limit_bytes=400)
        with patch("videolive.models.media.read_rgb", side_effect=lambda path: Image()) as read:
            self.assertIsNot(cache.get("a"), cache.get("a"))
            cache.get("b")
            cache.get("a")
            cache.clear()
            cache.get("a")
            self.assertEqual(read.call_count, 4)

    def test_command_resume_and_judge_schema(self):
        import json
        import sys
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch
        from videolive.judging import bind_tasks
        from videolive.models.media import read_manifest
        from videolive.models.run import main

        root = Path(__file__).resolve().parents[1]
        records = read_manifest(root / "configs/core400.jsonl")[:2]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = folder / "manifest.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
            dest = folder / "run"
            (folder / "base").mkdir()
            (folder / "base/config.json").write_text("{}")
            (folder / "src").mkdir()
            (folder / "src/inference.py").write_text("# native")
            (folder / "adapter").mkdir()
            adapter = folder / "adapter/adapter_model.safetensors"
            adapter.write_bytes(b"first")
            arguments = ["--manifest", str(manifest), "--weights", str(folder / "base"),
                         "--upstream", str(folder / "src"), "--adapter", str(folder / "adapter"),
                         "--cache", str(folder / "cache"), "--output", str(dest)]
            def frames(row, *_):
                return {t: f"f{t//500}" for t in range(0, row["duration_ms"]+1, 500)}

            def interrupted(row, *args):
                if row["trajectory_id"] == records[1]["trajectory_id"]:
                    raise OSError("interrupted")
                return frames(row, *args)

            with patch.dict(sys.modules, torch=SimpleNamespace(inference_mode=nullcontext)), \
                 patch("videolive.models.run.load_client", return_value=Session()):
                with patch("videolive.models.run.frame_paths", side_effect=interrupted), self.assertRaises(OSError):
                    main(arguments)
                self.assertTrue((dest / "episodes/0000/natural.jsonl").is_file())
                adapter.write_bytes(b"other")
                with self.assertRaises(SystemExit):
                    main(arguments + ["--resume"])
                adapter.write_bytes(b"first")
                with patch("videolive.models.run.frame_paths", side_effect=frames) as collect:
                    main(arguments + ["--resume"])
                    self.assertEqual(collect.call_count, 1)
                    prior = (dest / "natural.jsonl").read_bytes()
                    (dest / "episodes/0000/natural.jsonl").write_bytes(b"torn")
                    main(arguments + ["--resume"])
                    self.assertEqual(collect.call_count, 2)
                    self.assertEqual(collect.call_args.args[0], records[0])
                    self.assertEqual((dest / "natural.jsonl").read_bytes(), prior)
            traces = [json.loads(line) for line in (dest / "natural.jsonl").read_text().splitlines()]
            probes = [json.loads(line) for line in (dest / "probe.jsonl").read_text().splitlines()]
            self.assertEqual(len(probes), 8)
            self.assertTrue(bind_tasks(records, traces, probes)[0])
