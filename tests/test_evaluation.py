import copy
import json
import unittest
from pathlib import Path

from videolive.evaluation import evaluate, read_jsonl, score_one
from videolive.judging import bind_tasks
from videolive.semantics import parse_verdict

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/replay"
SPOT = ROOT / "results/spot-core400"


def load(directory, name):
    return list(read_jsonl(directory / (name + ".jsonl")))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.gold = load(EXAMPLE, "manifest")
        self.events = load(EXAMPLE, "traces")
        self.probes = load(EXAMPLE, "probes")
        self.judgments = load(EXAMPLE, "judgments")

    def score(self):
        return evaluate(self.gold, self.events, self.judgments, self.probes)["metrics"]

    def test_changed_with_unsupported_gap(self):
        metrics = self.score()
        self.assertEqual(metrics["lcs"], 100)
        self.assertAlmostEqual(metrics["vat"], 100 * 2500 / 3000)
        self.assertEqual(metrics["decision"], 75)
        self.assertIsNone(metrics["stability"])

    def test_absent_publication(self):
        self.events = self.events[-1:]
        self.judgments = []
        metrics = self.score()
        self.assertEqual((metrics["initial_answer"], metrics["lcs"], metrics["vat"]), (0, 0, 0))

    def test_unscored_or_unaligned_judgment(self):
        self.judgments.pop()
        with self.assertRaisesRegex(ValueError, "missing semantic verdict"):
            self.score()
        self.judgments[0]["time_ms"] += 1
        with self.assertRaisesRegex(ValueError, "unmatched"):
            self.score()

    def test_probe_answer_matches_display_in_both_input_formats(self):
        original = self.probes[-1]
        for fields in [dict(model_action="REPAIR", model_answer="pouring", public_belief_after="stirring"),
                       dict(model_action="REPAIR", public_belief_after=None),
                       dict(model_action="WAIT", public_belief_after="stirring"),
                       dict(model_action="WAIT", model_answer="stirring"), dict(model_action="INVALID")]:
            self.probes[-1] = dict(original, **fields)
            with self.subTest(fields=fields):
                with self.assertRaises(ValueError):
                    bind_tasks(self.gold, self.events, self.probes)
                with self.assertRaises(ValueError):
                    evaluate(self.gold, self.events, self.judgments, self.probes)

    def test_probe_binding_and_coverage(self):
        self.probes[2]["phase"] = self.probes[1]["phase"]
        with self.assertRaisesRegex(ValueError, "four phases"):
            self.score()
        self.probes = load(EXAMPLE, "probes")
        self.probes[-1]["query_time_ms"] -= 1
        with self.assertRaisesRegex(ValueError, "query time"):
            self.score()

    def test_illegal_action_and_truncated_trace(self):
        self.events[0]["payload"]["action"] = "REPAIR"
        with self.assertRaisesRegex(ValueError, "illegal public action"):
            self.score()
        self.events = []
        with self.assertRaisesRegex(ValueError, "trajectory IDs"):
            self.score()
        self.events = load(EXAMPLE, "traces")[:-1]
        with self.assertRaisesRegex(ValueError, "missing episode_end"):
            self.score()

    def test_stable_endpoint_is_inclusive_only_for_lcs(self):
        gold = dict(self.gold[0], transition_type="stable", lifecycle_type="stable",
                    evaluation_boundary_ms=1000, evaluation_horizon_ms=2000,
                    reference_answer_after="pouring")
        probes = copy.deepcopy(self.probes)
        probes[2]["query_time_ms"] = 500
        probes[3].update(query_time_ms=1500, current_reference="pouring")
        js = [j for j in self.judgments if j["reference_answer"] == "pouring"]
        result = score_one(gold, self.events, js, probes)
        self.assertEqual((result["stability"], result["lcs"]), (100, 0))

    def test_duplicate_verdict_key(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_verdict('{"correct":true,"correct":false}')

    def test_semantics_and_reference_replay(self):
        with self.assertRaisesRegex(ValueError, "missing binary verdict"):
            bind_tasks(self.gold, self.events, self.probes, {})
        gold = list(read_jsonl(ROOT / "configs/core400.jsonl"))
        traces = load(SPOT, "traces")
        cached = load(SPOT, "verdicts")
        self.assertEqual(len(cached), len({r["task_id"] for r in cached}))
        archive_probes = load(SPOT, "probes")
        tasks, judgments, scored = bind_tasks(gold, traces, archive_probes,
            {r["task_id"]: r["correct"] for r in cached})
        self.assertEqual(len(tasks), 708)
        replay = evaluate(gold, traces, judgments, scored, core400=True)
        direct = evaluate(gold, traces, load(SPOT, "judgments"), archive_probes, core400=True)
        self.assertEqual(replay, direct)
        direct.pop("per_trajectory")
        self.assertEqual(direct, json.loads((SPOT / "expected.json").read_text()))
        self.assertEqual([round(direct["metrics"][k], 2) for k in (
            "lcs", "initial_answer", "stability", "adaptivity", "vat", "understanding",
            "decision", "overall")], [8.50, 22.25, 27.00, 2.67, 22.60, 31, 40.77, 25.72])


if __name__ == "__main__":
    unittest.main()
