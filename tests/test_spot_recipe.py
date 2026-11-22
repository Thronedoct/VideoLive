from pathlib import Path
import unittest

from videolive.models.media import read_manifest
from videolive.training.recipe import NO_REPLY, read_schedule, reference_at, target_reply, verify_schedule


class SpotRecipeTest(unittest.TestCase):
    def test_display_conditioning(self):
        self.assertEqual(target_reply(None, "walking"), NO_REPLY)
        self.assertEqual(target_reply("No annotated action", "NONE"), NO_REPLY)
        self.assertEqual(target_reply("No annotated action", None), "No annotated action")
        self.assertEqual(target_reply("walking", "jumping"), "walking")
        self.assertEqual(target_reply("walking", "walking"), NO_REPLY)

    def test_full_training_manifest(self):
        root = Path(__file__).resolve().parents[1]
        rows = {row["trajectory_id"]: row for row in read_manifest(root / "configs/spot-train.jsonl")}
        schedule = read_schedule()
        summary = verify_schedule(rows, schedule)
        self.assertEqual(summary, dict(trajectories=2276, epochs=5, updates=4190, pairs_per_epoch=10524,
                                       instances_per_epoch=21048, silent=12319, publish=8729))
        # The canonical branch always follows the public state from preceding teacher turns.
        for job in schedule["trajectories"]:
            row = rows[job["trajectory_id"]]
            at = {t: public for t, public, _ in job["instances"][::2]}
            display = None
            for t in range(0, row["duration_ms"], 500):
                if t in at:
                    self.assertEqual(display, at[t])
                reply = target_reply(reference_at(row, t), display)
                if reply != NO_REPLY:
                    display = reply
