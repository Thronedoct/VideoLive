"""Replay a public answer over annotated media time and score four phase probes."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import json

from .models.phases import compute_probe_timepoints, reference_at_phase

PHASES = {"evidence_before", "first_sufficient", "pre_boundary", "post_boundary"}
TYPES = ("stable", "a_to_b", "a_to_none", "none_to_a")
METRICS = ("lcs", "initial_answer", "stability", "adaptivity", "vat",
           "understanding", "decision", "overall")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            yield row


def grouped(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return groups


def milliseconds(value):
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid media time {value!r}")
    return value


def support_intervals(gold):
    kind = gold["transition_type"]
    if kind not in TYPES:
        raise ValueError(f"unknown lifecycle type {kind!r}")
    expected_kind = "stable" if kind == "stable" else "changed"
    if gold.get("lifecycle_type", expected_kind) != expected_kind:
        raise ValueError("inconsistent lifecycle type")
    if gold.get("evaluation_horizon_ms", 2000) != 2000:
        raise ValueError("expected the two-second evaluation horizon")
    start = milliseconds(gold["answer_valid_from_ms"])
    end = milliseconds(gold["duration_ms"])
    first_ref = gold["reference_answer_before"]
    if not isinstance(first_ref, str) or not first_ref.strip():
        raise ValueError("empty initial reference")
    if kind == "stable":
        boundary = milliseconds(gold["evaluation_boundary_ms"])
        if not (start <= boundary and boundary + 2000 <= end):
            raise ValueError("stable trajectory must cover the two-second retention window")
        return [(start, end, first_ref)]
    invalid = milliseconds(gold["answer_invalidated_at_ms"])
    repair = milliseconds(gold["repair_valid_from_ms"])
    next_ref = gold["reference_answer_after"]
    if not isinstance(next_ref, str) or not next_ref.strip():
        raise ValueError("empty updated reference")
    if not (start < invalid <= repair < end):
        raise ValueError("invalid reference intervals")
    return [(start, invalid, first_ref), (repair, end, next_ref)]


def public_actions(events, duration):
    """Read state-changing events in recorded order. WAIT preserves state."""
    actions, identifiers = [], set()
    previous_time = -1
    ended = False
    for event in events:
        kind = event["event_type"]
        t = milliseconds(event["media_time_ms"])
        if ended or t < previous_time or t > duration:
            raise ValueError("out-of-order event or event outside episode")
        previous_time = t
        if kind == "run_error":
            raise ValueError("trajectory contains a run error")
        if kind == "episode_end":
            if t != duration:
                raise ValueError("episode end differs from manifest duration")
            ended = True
        if kind != "agent_action":
            continue
        payload = event["payload"]
        action, text = payload["action"], payload["text"]
        if action != ("REPAIR" if actions else "ANSWER"):
            raise ValueError(f"illegal public action {action!r} at {t} ms")
        identifier = payload.get("action_event_id", f"{event['episode_id']}:action:{len(actions)}")
        if not isinstance(text, str) or not text.strip() or identifier in identifiers:
            raise ValueError("empty public answer or duplicate event ID")
        identifiers.add(identifier)
        actions.append((t, identifier, action, text))
    if not ended:
        raise ValueError("missing episode_end event")
    return actions


def semantic_lookup(rows, actions, references):
    """Bind cached verdicts to the exact event, time, action, prediction and reference."""
    identities = {(t, i, "initial_answer" if a == "ANSWER" else "repair", s)
                  for t, i, a, s in actions}
    cache = {}
    for row in rows:
        identity = (milliseconds(row["time_ms"]), row["action_event_id"],
                    row["decision_type"], row["model_answer"])
        ref = row["reference_answer"]
        key = (identity[1], ref)
        score = row["correctness"]
        if identity not in identities or ref not in references or key in cache:
            raise ValueError("unmatched or duplicate semantic verdict")
        if type(score) not in (int, float) or score not in (0, 1):
            raise ValueError("expected a resolved numeric semantic verdict (0 or 1)")
        cache[key] = bool(score)

    if len(cache) != len(actions) * len(references):
        raise ValueError("missing semantic verdict for a public event/reference pair")

    def correct(event, ref):
        if event is None:
            return False
        return cache[(event[1], ref)]

    return correct


def valid_duration(actions, intervals, correct):
    total = 0
    for start, end, ref in intervals:
        current = next((event for event in reversed(actions) if event[0] <= start), None)
        cursor = start
        for event in actions:
            t = event[0]
            if start < t < end:
                total += (t - cursor) * correct(current, ref)
                current, cursor = event, t
        total += (end - cursor) * correct(current, ref)
    return total


def check_phases(gold, rows):
    """Bind the four query slots to their references and decision-grid times."""
    if len(rows) != 4 or {row["phase"] for row in rows} != PHASES:
        raise ValueError("exactly one row for each of the four phases is required")
    by_phase = {row["phase"]: row for row in rows}
    displayed = None
    for point in compute_probe_timepoints(gold):
        row = by_phase[point.phase]
        reference = reference_at_phase(gold, point.phase)
        if (row["query_time_ms"] != point.query_time_ms
                or row["phase_identifiable"] is not point.identifiable
                or row["current_reference"] != reference
                or row["belief_applicable"] is not (point.identifiable and reference is not None)):
            raise ValueError(f"incorrect query time, applicability or reference at {point.phase}")
        if row["public_belief_before"] != displayed:
            raise ValueError(f"inconsistent carried public answer at {point.phase}")
        if not point.identifiable:
            if row.get("model_action") is not None or row.get("model_answer") not in (None, "") or (
                    row.get("public_belief_after", displayed) != displayed):
                raise ValueError("unidentifiable phase cannot update the display")
            continue
        action, following = row["model_action"], row["public_belief_after"]
        if action == "WAIT":
            if following != displayed or row.get("model_answer") not in (None, ""):
                raise ValueError("WAIT must leave the display unchanged and carry no answer")
        elif action == ("ANSWER" if displayed is None else "REPAIR"):
            if not isinstance(following, str) or not following.strip():
                raise ValueError("empty published text")
            # Release probes predate the separate model_answer field.
            if row.get("model_answer", following) != following:
                raise ValueError("model_answer differs from the resulting public answer")
        else:
            raise ValueError(f"illegal phase action {action!r} at {point.phase}")
        displayed = following


def phase_scores(rows):
    beliefs, decisions = [], []
    for row in rows:
        if row.get("phase_identifiable", True) is False:
            if row.get("belief_correct") is not None or row.get("action_policy_correct") is not None:
                raise ValueError("unidentifiable probe has a score")
            continue
        if row.get("semantic_score_status") != "COMPLETE":
            raise ValueError("unresolved phase semantics")
        belief, policy = row["belief_correct"], row["action_policy_correct"]
        if type(policy) is not bool or (belief is not None and type(belief) is not bool):
            raise ValueError("expected binary phase verdicts")
        if row.get("belief_applicable", belief is not None) != (belief is not None):
            raise ValueError("belief applicability differs from verdict")
        public = row.get("public_state_correct")
        if public is not None and type(public) is not bool:
            raise ValueError("invalid public-state verdict")
        if belief is not None:
            beliefs.append(belief)
        decisions.append(policy and (row["model_action"] == "WAIT" or public is True))
    if not beliefs or not decisions:
        raise ValueError("trajectory has no applicable probes")
    return mean(beliefs), mean(decisions)


def score_one(gold, events, judgments, probes):
    intervals = support_intervals(gold)
    actions = public_actions(events, gold["duration_ms"])
    reference = intervals[0][2]
    correct = semantic_lookup(judgments, actions, {ref for _, _, ref in intervals})
    first = actions[0] if actions else None
    stable = gold["transition_type"] == "stable"
    initial = bool(first and first[0] >= intervals[0][0] and
                   (stable or first[0] < intervals[0][1]) and correct(first, reference))
    if stable:
        boundary = gold["evaluation_boundary_ms"]
        end = boundary + 2000
        at_boundary = next((e for e in reversed(actions) if e[0] <= boundary), None)
        # Stability uses the actual display on [boundary, end); LCS also
        # requires a valid first ANSWER and includes an update at the endpoint.
        at_time = {e[0]: e for e in actions if boundary < e[0] < end}
        retained = correct(at_boundary, reference) and all(correct(e, reference) for e in at_time.values())
        complete = bool(initial and first[0] <= boundary and correct(at_boundary, reference)
                        and all(correct(e, reference) for e in actions if boundary < e[0] <= end))
    else:
        start, _, target = intervals[1]
        retained = None
        complete = initial and any(correct(e, target) for e in actions[1:] if start <= e[0] <= start + 2000)
    vat = valid_duration(actions, intervals, correct) / sum(end - start for start, end, _ in intervals)
    check_phases(gold, probes)
    understanding, decision = phase_scores(probes)
    values = dict(lcs=complete, initial_answer=initial, stability=retained,
                  adaptivity=None if stable else complete, vat=vat,
                  understanding=understanding, decision=decision,
                  overall=(complete + vat + understanding + decision) / 4)
    return dict(trajectory_id=gold["trajectory_id"], source_video_id=gold["source_video_id"],
                transition_type=gold["transition_type"],
                **{k: None if value is None else 100 * value for k, value in values.items()})


def evaluate(manifest, traces, judgments, probes, *, core400=False):
    """Compute trajectory-weighted metrics, reported on a 0–100 scale."""
    cohort = grouped(manifest, "trajectory_id")
    events = grouped(traces, "episode_id")
    verdicts = grouped(judgments, "trajectory_id")
    phases = grouped(probes, "trajectory_id")
    if not cohort or any(len(group) != 1 for group in cohort.values()):
        raise ValueError("manifest is empty or contains duplicate trajectory IDs")
    if set(events) != set(cohort) or set(phases) != set(cohort) or set(verdicts) - set(cohort):
        raise ValueError("trajectory IDs differ across inputs")
    rows = []
    for tid, (gold,) in cohort.items():
        try:
            rows.append(score_one(gold, events[tid], verdicts[tid], phases[tid]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{tid}: {exc}") from exc
    counts = Counter(row["transition_type"] for row in rows)
    if core400 and (counts != dict.fromkeys(TYPES, 100) or len({r["source_video_id"] for r in rows}) != 400):
        raise ValueError("Core-400 requires 100 videos per lifecycle and 400 distinct source videos")
    means = {}
    denominators = {}
    for name in METRICS:
        values = [r[name] for r in rows if r[name] is not None]
        means[name] = mean(values) if values else None
        denominators[name] = len(values)
    return dict(trajectories=len(rows), by_lifecycle=dict(counts), denominators=denominators,
                metrics=means, per_trajectory=rows)
