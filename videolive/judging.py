"""Build independent semantic queries and attach cached judgments to model outputs."""
from .evaluation import check_phases, grouped, public_actions, support_intervals
from .semantics import build_judge_task


def bind_tasks(manifest, traces, probes, verdicts=None):
    """Return distinct prompts, natural verdict rows, and scored probes in source order."""
    tasks = {}
    judgments, scored = [], []
    events = grouped(traces, "episode_id")
    phases = grouped(probes, "trajectory_id")
    ids = [gold["trajectory_id"] for gold in manifest]
    if len(ids) != len(set(ids)) or set(ids) != set(events) or set(ids) != set(phases):
        raise ValueError("natural, probe and manifest cohorts differ")

    def resolve(question, reference, text):
        if not text:
            return False
        task = build_judge_task(question=question, reference=reference, prediction=text)
        key = task["task_id"]
        tasks[key] = task
        if verdicts is None:
            return None
        if key not in verdicts or type(verdicts[key]) is not bool:
            raise ValueError(f"missing binary verdict for {key}")
        return verdicts[key]

    for gold in manifest:
        tid, question = gold["trajectory_id"], gold["question"]
        refs = list(dict.fromkeys(ref for _, _, ref in support_intervals(gold)))
        for time, event_id, action, text in public_actions(events[tid], gold["duration_ms"]):
            for ref in refs:
                correct = resolve(question, ref, text)
                if verdicts is not None:
                    judgments.append(dict(trajectory_id=tid, time_ms=time, action_event_id=event_id,
                        decision_type="initial_answer" if action == "ANSWER" else "repair",
                        model_answer=text, reference_answer=ref, correctness=int(correct)))
        check_phases(gold, phases[tid])
        ordered = {p["phase"]: p for p in phases[tid]}
        displayed = None
        for slot in ("evidence_before", "first_sufficient", "pre_boundary", "post_boundary"):
            probe = ordered[slot]
            if probe["public_belief_before"] != displayed:
                raise ValueError(f"{tid}: inconsistent carried public answer at {slot}")
            identifiable = probe["phase_identifiable"]
            if type(identifiable) is not bool:
                raise ValueError(f"{tid}: expected binary phase_identifiable")
            if probe.get("belief_error") or probe.get("action_error"):
                raise ValueError(f"{tid}: unresolved probe error")
            row = dict(probe)
            if not identifiable:
                row.update(semantic_score_status="NOT_APPLICABLE", action_policy_correct=None,
                           belief_correct=None, public_state_correct=None)
            else:
                ref = row["current_reference"]
                if ref is not None and ref not in refs:
                    raise ValueError(f"{tid}: probe reference outside trajectory scope")
                def compare(field):
                    return resolve(question, ref, row[field]) if ref is not None else None
                previous = row["public_belief_before"]
                action, following = row["model_action"], row["public_belief_after"]
                legal_publication = ((action == "ANSWER" and previous is None)
                                     or (action == "REPAIR" and previous is not None))
                if following != previous and not legal_publication:
                    raise ValueError(f"{tid}: invalid public state change at {slot}")
                if following is not None and (not isinstance(following, str) or not following.strip()):
                    raise ValueError(f"{tid}: empty published text at {slot}")
                displayed = following
                previous_correct = compare("public_belief_before")
                belief_correct = compare("belief_probe_text")
                public_correct = compare("public_belief_after")
                if ref is None:
                    expected = "WAIT"
                elif previous is None:
                    expected = "ANSWER"
                else:
                    expected = "WAIT" if previous_correct else "REPAIR"
                row.update(semantic_score_status="COMPLETE",
                           action_policy_correct=row["model_action"] == expected and not row.get("action_parse_error"),
                           belief_correct=belief_correct if row.get("belief_applicable", True) else None,
                           public_state_correct=public_correct)
            if verdicts is not None:
                scored.append(row)
    return [tasks[key] for key in sorted(tasks)], judgments, scored
