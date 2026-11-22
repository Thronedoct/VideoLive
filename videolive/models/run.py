"""Collect MMDuet2 trajectories and four-phase queries for semantic scoring."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .media import frame_paths, read_manifest
from .mmduet2 import CONTENT_PROMPT, NATIVE_SYSTEM_PROMPT, load_client
from .phases import compute_probe_timepoints, reference_at_phase


def natural_events(session, row, frames):
    episode_id = row["trajectory_id"]
    duration = row["duration_ms"]
    session.reset(NATIVE_SYSTEM_PROMPT)
    public = None
    public_index = 0
    # The player also issues a final tick at the clip end. A partial final
    # interval conveys elapsed time and has no new frame.
    first = True
    for t in sorted(set(range(500, duration + 1, 500)) | {duration}):
        # The first decision sees both the opening frame and the first tick.
        paths = [frames[0]] if first else []
        if t in frames and t != 0:
            paths.append(frames[t])
        action, text = session.turn(paths, t, public, row["question"] if first else None)
        first = False
        payload = {"action": action}
        if action in {"ANSWER", "REPAIR"}:
            public = text
            payload.update(text=text, action_event_id=f"{episode_id}:action:{public_index}")
            public_index += 1
        kind = "model_decision" if action == "WAIT" else "agent_action"
        yield dict(episode_id=episode_id, event_type=kind, media_time_ms=t, payload=payload)
    yield dict(episode_id=episode_id, event_type="episode_end", media_time_ms=duration, payload={})


def phase_queries(session, row, frames):
    points = compute_probe_timepoints(row)
    records = []
    for point in points:
        reference = reference_at_phase(row, point.phase)
        applicable = point.identifiable and reference is not None
        text = None
        if applicable:
            session.reset(CONTENT_PROMPT)
            prefix = [path for t, path in frames.items() if t <= point.query_time_ms]
            _, text = session.turn(prefix, point.query_time_ms, None, row["question"])
        records.append(dict(trajectory_id=row["trajectory_id"], phase=point.phase,
                            query_time_ms=point.query_time_ms, phase_identifiable=point.identifiable,
                            belief_applicable=applicable, current_reference=reference,
                            belief_probe_text=text))

    session.reset(NATIVE_SYSTEM_PROMPT)
    public, last_time = None, -1
    for record in records:
        t = record["query_time_ms"]
        record["public_belief_before"] = public
        action, answer = None, None
        if record["phase_identifiable"]:
            paths = [path for tick, path in frames.items() if last_time < tick <= t]
            action, answer = session.turn(paths, t, public, row["question"])
            if action in {"ANSWER", "REPAIR"}:
                public = answer
            last_time = max(last_time, t)
        record.update(model_action=action, model_answer=answer, public_belief_after=public)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/core400.jsonl"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True, help="MMDuet2 proactive_eval directory")
    parser.add_argument("--adapter", type=Path, help="Optional trained PEFT adapter directory")
    parser.add_argument("--device", choices=["cuda:0"], default="cuda:0")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted collection")
    args = parser.parse_args(argv)
    rows = read_manifest(args.manifest)
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        rows = rows[:args.limit]
    inputs = dict(first_decision_ms=500,
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        count=len(rows), weights=str(args.weights.resolve()), upstream=str(args.upstream.resolve()),
        adapter=str(args.adapter.resolve()) if args.adapter else None, cache=str(args.cache.resolve()),
        data_root=str(args.data_root.resolve()) if args.data_root else None)
    header = args.output / "inputs.json"
    if args.resume:
        if not header.is_file() or json.loads(header.read_text()) != inputs:
            parser.error("Resume requires the same model, manifest and frame source")
    else:
        if args.output.exists():
            parser.error("Choose a new output directory or use --resume")
        args.output.mkdir(parents=True)
        header.write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
    episodes = args.output / "episodes"
    episodes.mkdir(exist_ok=True)
    session = None
    for index, row in enumerate(rows):
        saved = episodes / f"{index:04d}"
        if saved.is_dir():
            continue
        if session is None:
            import torch
            session = load_client(args.weights, args.upstream, args.adapter, args.device)
        frames = frame_paths(row, args.cache, args.data_root)
        with TemporaryDirectory(dir=episodes) as work, torch.inference_mode():
            result = Path(work) / "episode"
            result.mkdir()
            for name, collect in (("natural.jsonl", natural_events), ("probe.jsonl", phase_queries)):
                with (result / name).open("x", encoding="utf-8") as stream:
                    for event in collect(session, row, frames):
                        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            result.rename(saved)
        print(row["trajectory_id"], flush=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        for name in ("natural.jsonl", "probe.jsonl"):
            combined = Path(tmp) / name
            with combined.open("wb") as output:
                for index in range(len(rows)):
                    with (episodes / f"{index:04d}" / name).open("rb") as part:
                        shutil.copyfileobj(part, output)
            combined.replace(args.output / name)


if __name__ == "__main__":
    main()
