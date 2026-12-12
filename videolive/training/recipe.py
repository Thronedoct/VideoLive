"""The published SPOT pairs and optimizer update schedule."""

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from videolive.models.media import INTERVAL_MS

DEFAULT_SCHEDULE = Path(__file__).with_name("spot_schedule.json.gz")
NO_REPLY = "NO REPLY"


def target_reply(reference, public):
    none_names = {"none", "no annotated action"}
    if reference is None or public == reference:
        return NO_REPLY
    if isinstance(public, str) and public.strip().casefold() in none_names and reference.strip().casefold() in none_names:
        return NO_REPLY
    return reference


def reference_at(row, t):
    if not 0 <= t < row["duration_ms"]:
        raise ValueError("Decision outside episode")
    for phase in ("a", "b"):
        start = row[f"event_{phase}_start_ms"]
        if start is not None and start <= t < row[f"event_{phase}_end_ms"]:
            return row[f"event_{phase}_label"]
    return None


def _rank(seed, value):
    return hashlib.sha256(f"{seed}:{value}".encode()).digest()


def paired_instances(row, vocabulary):
    """Construct the teacher and alternative displays at each selected training time."""
    duration = row["duration_ms"]
    def last_tick_before(end):
        return (end - 1) // INTERVAL_MS * INTERVAL_MS

    anchors = {0, 1000, last_tick_before(row["evaluation_boundary_ms"]), last_tick_before(duration)}
    repair = row.get("repair_valid_from_ms")
    if repair is not None:
        anchors.add(last_tick_before(repair + INTERVAL_MS))
    ranked_scope = sorted(vocabulary, key=lambda value: _rank("videolive_answer_state_20260914_v1", value))
    teacher = None
    pairs = {}
    for t in range(0, duration, INTERVAL_MS):
        reference = reference_at(row, t)
        reply = target_reply(reference, teacher)
        if t in anchors:
            wrong = next((value for value in ranked_scope if value not in (reference, "NONE")), None)
            candidates = [("empty", None), ("correct", reference), ("previous", row["reference_answer_before"]),
                          ("wrong", wrong), ("none", "NONE")]
            seen = {teacher}
            alternatives = []
            for name, display in candidates:
                if display not in seen:
                    alternatives.append((name, display))
                    seen.add(display)
            pair_id = f"{row['trajectory_id']}@{t}"
            _, display = min(alternatives, key=lambda item: _rank(17, f"{pair_id}:{item[0]}"))
            pairs[pair_id] = [[t, teacher, reply], [t, display, target_reply(reference, display)]]
        if reply != NO_REPLY:
            teacher = reply
    return [instance for key in sorted(pairs) for instance in pairs[key]]


def read_schedule(path=DEFAULT_SCHEDULE):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def verify_schedule(rows, schedule):
    jobs = schedule["trajectories"]
    ids = [job["trajectory_id"] for job in jobs]
    if len(ids) != len(set(ids)) or set(rows) != set(ids):
        raise ValueError("Training manifest and SPOT schedule have different trajectories")
    counts = Counter()
    for job in jobs:
        row = rows[job["trajectory_id"]]
        instances = job["instances"]
        _, marker, scope = row["question"].rpartition("Activity scope (alphabetical): ")
        if not marker or paired_instances(row, scope.split(" | ")) != instances:
            raise ValueError(f"Paired training examples differ for {row['trajectory_id']}")
        if not instances or len(instances) % 2:
            raise ValueError("A SPOT anchor must have two instances")
        for first, second in zip(instances[::2], instances[1::2]):
            if first[0] != second[0] or first[0] % INTERVAL_MS or first[1] == second[1]:
                raise ValueError("Expected distinct displays at the same decision time")
            for t, display, target in (first, second):
                if target_reply(reference_at(row, t), display) != target:
                    raise ValueError(f"Invalid target for {row['trajectory_id']} at {t} ms")
                counts["silent" if target == NO_REPLY else "publish"] += 1
    sizes = schedule["update_sizes"]
    if not all(isinstance(n, int) and 1 <= n <= 4 for n in sizes) or sum(sizes) != 5 * len(jobs):
        raise ValueError("Update sizes do not cover five epochs")
    return dict(trajectories=len(jobs), epochs=5, updates=len(sizes), pairs_per_epoch=sum(counts.values()) // 2,
                instances_per_epoch=sum(counts.values()), **counts)
