"""Build the public page from the ICLR release without models or media downloads."""
import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import build_findings as findings

SITE = Path(__file__).resolve().parents[1]
ROOT = SITE.parent
RESULTS = ROOT / "results"
DATA = SITE / "data"
sys.path.insert(0, str(ROOT))

from videolive.evaluation import METRICS, evaluate, read_jsonl, score_one
from videolive.identity import sha256_file

CASES = {
    "video_2984": ("Withdrawal", "Mixing stops"),
    "video_2418": ("Replacement", "Opening and pouring"),
    "video_4154": ("Retention", "Writing on paper"),
    "video_4606": ("Formation", "Stacking begins"),
}
MODELS = {"minicpmo": "MiniCPM-o", "qwen36": "Qwen3.6-27B"}


def write_json(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def paper_rows(table):
    rows = []
    group = "Human reference"
    for line in table.read_text(encoding="utf-8").splitlines():
        if "Incremental streaming interfaces" in line:
            group = "Incremental"
        elif "Causal-prefix streaming adapters" in line:
            group = "Causal-prefix"
        cells = line.split("&")
        if len(cells) != 9:
            continue
        numbers = [re.findall(r"\b\d+\.\d{2}\b", cell) for cell in cells[1:]]
        if not all(len(n) == 1 for n in numbers):
            continue
        label = cells[0].strip()
        if "methodname" in label:
            system = "MMDuet2 + SPOT"
        else:
            system = label.split(r"\textsuperscript")[0]
            if "Omni-Flash" in system:
                system += "-Realtime"
        rows.append(dict(system=system, interface=group, **dict(zip(METRICS, [float(n[0]) for n in numbers]))))
    if len(rows) != 31 or len({r['system'] for r in rows}) != 31:
        raise ValueError("Expected the human study, 29 configurations, and the SPOT row")
    return rows


def media(ffmpeg, row, stem, assets):
    start = row["source_media_start_ms"] / 1000
    duration = row["duration_ms"] / 1000
    clip = assets / (stem + ".webm")
    thumb = assets / (stem + ".jpg")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-threads", "2"]
    subprocess.run(command + ["-ss", f"{start:.3f}", "-i", row["video_path"], "-t", f"{duration:.3f}",
        "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1", "-filter_threads", "1",
        "-vf", "scale=720:-2,fps=25", "-c:v", "libvpx-vp9", "-threads", "2", "-row-mt", "1",
        "-crf", "36", "-b:v", "0", "-g", "25", "-c:a", "libopus", "-b:a", "48k", str(clip)], check=True)
    subprocess.run(command + ["-ss", "1.0", "-i", str(clip), "-frames:v", "1", "-q:v", "3", str(thumb)], check=True)
    if stem == "replacement":
        for second in (0.5, 5.0):
            filename = assets / f"opening-pouring-{int(second * 1000)}.jpg"
            subprocess.run(command + ["-ss", str(second), "-i", str(clip), "-frames:v", "1", "-q:v", "3", str(filename)], check=True)
    return {"video": "assets/" + clip.name, "poster": "assets/" + thumb.name}


def timing_steps(row, probes):
    """Score the slider with the release implementation. Only LCS and VAT are shown."""
    values = []
    onset = row["repair_valid_from_ms"]
    refs = [row["reference_answer_before"], row["reference_answer_after"]]
    for repair in range((onset + 499) // 500 * 500, row["duration_ms"] + 1, 500):
        events, judgments = [], []
        for i, time in enumerate((500, repair)):
            payload = dict(action=("ANSWER", "REPAIR")[i], text=refs[i], action_event_id=str(i))
            events.append(dict(episode_id=row["trajectory_id"], event_type="agent_action",
                               media_time_ms=time, payload=payload))
            for ref in refs:
                judgments.append(dict(time_ms=time, action_event_id=str(i), model_answer=refs[i],
                    decision_type=("initial_answer", "repair")[i], reference_answer=ref,
                    correctness=int(ref == refs[i])))
        events.append(dict(event_type="episode_end", media_time_ms=row["duration_ms"]))
        scores = score_one(row, events, judgments, probes)
        values.append(dict(ms=repair, complete=bool(scores["lcs"]), vat=scores["vat"]))
    return values


def replays(cohort):
    examples = json.loads((SITE / "tools/recorded.json").read_bytes())
    bundle = RESULTS / "spot-core400"

    def load(key):
        return list(read_jsonl(bundle / (key + ".jsonl")))

    traces, probes = load("traces"), load("probes")
    scored = evaluate(cohort, traces, load("judgments"), probes, core400=True)
    by_video = {r["source_video_id"]: r for r in cohort}
    ids = {by_video[v]["trajectory_id"] for v in CASES}
    baseline = {}
    for event in findings.baseline_records("publications"):
        tid = event["trajectory_id"]
        if tid in ids and event["reference_phase"] != "after":
            publication = dict(ms=event["time_ms"], action=event["action"], published=True,
                               answer=event["model_answer"])
            baseline.setdefault((tid, event["system"]), []).append(publication)
    base_scores = {r["trajectory_id"]: r for r in findings.baseline_records("trajectory-scores")
                   if r["system"] == "MMDuet2"}
    spot_scores = {r["trajectory_id"]: r for r in scored["per_trajectory"]}
    cases = []
    for source, (kind, title) in CASES.items():
        row = by_video[source]
        tid = row["trajectory_id"]
        records = {"MMDuet2": baseline.get((tid, "MMDuet2"), []), "MMDuet2 + SPOT": []}
        for event in traces:
            if event["episode_id"] != tid or event["event_type"] == "episode_end":
                continue
            payload = event["payload"]
            rec = dict(ms=event["media_time_ms"], action=payload["action"],
                       published=event["event_type"] == "agent_action")
            if rec["published"]:
                rec["answer"] = payload["text"]
            records["MMDuet2 + SPOT"].append(rec)
        for name, original in examples[source].items():
            if [e for e in original if e["published"]] != baseline.get((tid, name), []):
                raise ValueError(f"Publication mismatch for {source} / {name}")
            records[name] = original
        refs = [dict(from_ms=row["answer_valid_from_ms"], until_ms=row["answer_invalidated_at_ms"],
                     text=row["reference_answer_before"])]
        if row["repair_valid_from_ms"] is not None:
            refs.append(dict(from_ms=row["repair_valid_from_ms"], until_ms=None, text=row["reference_answer_after"]))
        scores = {name: {k: rows[tid][k] for k in ("lcs", "vat")}
                  for name, rows in (("MMDuet2", base_scores), ("MMDuet2 + SPOT", spot_scores))}
        cases.append(dict(lifecycle=kind, title=title, trajectory_id=tid, source_video=source,
                          duration_ms=row["duration_ms"], question=row["question"], references=refs,
                          traces=records, scores=scores, video=f"assets/{kind.lower()}.webm",
                          poster=f"assets/{kind.lower()}.jpg"))
        if source == "video_2418":
            cases[-1]["timing"] = timing_steps(row, [p for p in probes if p["trajectory_id"] == tid])
    write_json(DATA / "cases.json", cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, help="Optional original LaTeX table for cross-checking")
    parser.add_argument("--media-manifest", type=Path, help="Optional absolute-path manifest to re-cut clips")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    cohort = list(read_jsonl(ROOT / "configs/core400.jsonl"))
    with (RESULTS / "core400.csv").open(encoding="utf-8") as stream:
        rows = [{k: float(v) if k in METRICS else v for k, v in row.items()} for row in csv.DictReader(stream)]
    if args.table and rows != paper_rows(args.table):
        raise ValueError("Paper table differs from the release")
    if args.media_manifest:
        for r in read_jsonl(args.media_manifest):
            if r["source_video_id"] in CASES:
                media(args.ffmpeg, r, CASES[r["source_video_id"]][0].lower(), SITE / "assets")
    shutil.copyfile(RESULTS / "core400.csv", DATA / "results.csv")
    shutil.copyfile(RESULTS / "composition/core400_figure_records.csv", DATA / "figure3-videos.csv")
    write_json(DATA / "results.json", rows)
    replays(cohort)
    findings.main()
    evidence = json.loads((DATA / "provenance.json").read_bytes())
    evidence["release_sha256"] = {
        relative: sha256_file(ROOT / relative) for relative in (
            "configs/core400.jsonl", "results/core400.csv", "results/baselines/publications.jsonl.gz",
            "results/baselines/trajectory-scores.jsonl.gz", "results/baselines/phase-probes.jsonl.gz",
            "results/spot-core400/traces.jsonl", "results/transfer.csv")
    }
    write_json(DATA / "provenance.json", evidence)


if __name__ == "__main__":
    main()
