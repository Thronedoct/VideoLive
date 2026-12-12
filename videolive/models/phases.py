"""Four timepoints used for content and action queries."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .media import INTERVAL_MS


@dataclass(frozen=True)
class ProbeTimepoint:
    phase: str
    query_time_ms: int
    semantic_boundary: str
    identifiable: bool = True


def _floor_grid(value: int, interval_ms: int) -> int:
    return max(0, value // interval_ms * interval_ms)


def _ceil_grid(value: int, interval_ms: int) -> int:
    return max(0, int(math.ceil(value / interval_ms) * interval_ms))


def compute_probe_timepoints(
    trajectory: dict[str, Any], *, decision_interval_ms: int = INTERVAL_MS
) -> list[ProbeTimepoint]:
    """Return four phases, marking an impossible pre-evidence phase as N/A."""

    if decision_interval_ms <= 0:
        raise ValueError("decision_interval_ms must be positive")
    valid_from = int(trajectory["answer_valid_from_ms"])
    duration = int(trajectory["duration_ms"])
    if not 0 <= valid_from < duration:
        raise ValueError("answer_valid_from_ms must be inside the episode")
    lifecycle_type = trajectory.get("lifecycle_type")
    if lifecycle_type not in {"stable", "changed"}:
        raise ValueError("lifecycle_type must be stable or changed")

    evidence_before = _floor_grid(
        max(0, valid_from - decision_interval_ms), decision_interval_ms
    )
    first_sufficient = min(
        duration, _ceil_grid(valid_from, decision_interval_ms)
    )
    if lifecycle_type == "changed":
        invalidated = trajectory.get("answer_invalidated_at_ms")
        repair_valid = trajectory.get("repair_valid_from_ms")
        if type(invalidated) is not int or type(repair_valid) is not int:
            raise ValueError("changed Probe requires invalidation and repair boundaries")
        if not valid_from <= invalidated <= repair_valid < duration:
            raise ValueError("changed Probe boundary order is invalid")
        pre_boundary = _floor_grid(
            max(first_sufficient, invalidated - decision_interval_ms),
            decision_interval_ms,
        )
        post_boundary = min(duration, _ceil_grid(repair_valid, decision_interval_ms))
        semantic_boundary = "repair_valid_from_ms"
    else:
        boundary = trajectory.get("evaluation_boundary_ms")
        horizon = trajectory.get("evaluation_horizon_ms")
        if type(boundary) is not int or type(horizon) is not int or horizon <= 0:
            raise ValueError("stable Probe requires evaluation boundary and horizon")
        if boundary + horizon > duration:
            raise ValueError("stable Probe horizon exceeds episode duration")
        pre_boundary = _floor_grid(
            max(first_sufficient, boundary - decision_interval_ms),
            decision_interval_ms,
        )
        post_boundary = min(
            duration,
            boundary + horizon,
            _ceil_grid(boundary + decision_interval_ms, decision_interval_ms),
        )
        semantic_boundary = "matched_evaluation_boundary_ms"

    values = [evidence_before, first_sufficient, pre_boundary, post_boundary]
    if any(not 0 <= value <= duration for value in values):
        raise ValueError("Probe timepoint exceeds episode duration")
    if values != sorted(values):
        raise ValueError("Probe timepoints must be monotonic")
    return [
        ProbeTimepoint(
            "evidence_before",
            evidence_before,
            "answer_valid_from_ms",
            identifiable=valid_from > 0,
        ),
        ProbeTimepoint("first_sufficient", first_sufficient, "answer_valid_from_ms"),
        ProbeTimepoint("pre_boundary", pre_boundary, semantic_boundary),
        ProbeTimepoint("post_boundary", post_boundary, semantic_boundary),
    ]


def reference_at_phase(trajectory: dict[str, Any], phase: str) -> str | None:
    if phase == "evidence_before":
        return None
    if phase in {"first_sufficient", "pre_boundary"}:
        return str(trajectory["reference_answer_before"])
    if phase == "post_boundary":
        if trajectory["lifecycle_type"] == "changed":
            return str(trajectory["reference_answer_after"])
        return str(trajectory["reference_answer_before"])
    raise ValueError(f"unknown Probe phase: {phase}")


