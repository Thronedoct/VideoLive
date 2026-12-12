"""Build the project page's public-answer counts and transfer table from release data."""

import csv
import gzip
import json
import shutil
from html import escape
from pathlib import Path


SITE = Path(__file__).resolve().parents[1]
ROOT = SITE.parent
STATUSES = ("correct", "incorrect", "unpublished")
TRANSFER_METRICS = (
    ("StreamingBench Proactive", (("Timing F1", "streamingbench_timing_f1"),
                                  ("Precision", "streamingbench_precision"),
                                  ("Early responses (%) ↓", "streamingbench_early_pct"))),
    ("RIVER", (("Content coverage (%)", "river_content_coverage"),)),
    ("OVO-Bench", (("CRR No-F1", "ovo_crr_no_f1"), ("SSR No-F1", "ovo_ssr_no_f1"))),
)


def baseline_records(name):
    with gzip.open(ROOT / "results/baselines" / (name + ".jsonl.gz"), "rt") as stream:
        yield from map(json.loads, stream)


def public_answer_counts():
    with (ROOT / "configs/core400.jsonl").open() as stream:
        deadlines = {
            row["trajectory_id"]: row["repair_valid_from_ms"] + row["evaluation_horizon_ms"]
            for row in map(json.loads, stream) if row["lifecycle_type"] == "changed"
        }
    with (ROOT / "results/baselines/coverage.csv").open() as stream:
        baselines = {row["system"] for row in csv.DictReader(stream)}
    with (SITE / "data/results.csv").open() as stream:
        counts = {
            row["system"]: dict.fromkeys(STATUSES, 0)
            for row in csv.DictReader(stream)
            if row["interface"] == "Incremental" and row["system"] in baselines
        }
    recognized = {
        (row["system"], row["trajectory_id"]) for row in baseline_records("phase-probes")
        if row["phase"] == "post_boundary" and row["belief_correct"] is True
        and row["system"] in counts and row["trajectory_id"] in deadlines
    }
    displays = {}
    for row in baseline_records("publications"):
        trajectory = row["trajectory_id"]
        key = (row["system"], trajectory)
        if key not in recognized or row["reference_phase"] != "after":
            continue
        time = row["time_ms"]
        # WAIT preserves the last publication, including one made before the change.
        if time <= deadlines[trajectory] and (key not in displays or time >= displays[key][0]):
            displays[key] = (time, "correct" if row["correctness"] == 1 else "incorrect")
    for key in recognized:
        status = displays[key][1] if key in displays else "unpublished"
        counts[key[0]][status] += 1

    pooled = {status: sum(row[status] for row in counts.values()) for status in STATUSES}
    return {f"All {len(counts)} interfaces": pooled, **counts}


def transfer_table():
    source = ROOT / "results/transfer.csv"
    with source.open() as stream:
        systems = {row["system"]: row for row in csv.DictReader(stream)}
    ordered = [systems[name] for name in ("MMDuet2", "MMDuet2 + ordinary SFT", "MMDuet2 + SPOT")]
    lines = []
    for benchmark, metrics in TRANSFER_METRICS:
        lines.append(f'    <tbody><tr><th colspan="4" scope="rowgroup">{benchmark}</th></tr>')
        for label, key in metrics:
            scores = "".join(f"<td>{float(row[key]):.2f}</td>" for row in ordered)
            lines.append(f'      <tr><th scope="row">{label}</th>{scores}</tr>')
        lines.append("    </tbody>")
    shutil.copyfile(source, SITE / "data/transfer.csv")
    return lines, ordered


def replace_region(html, name, lines):
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    before, region = html.split(start)
    _, after = region.split(end)
    return before + start + "\n" + "\n".join(lines) + "\n" + end + after


def summaries(html, pooled, transfer):
    with (ROOT / "results/core400.csv").open(encoding="utf-8") as f:
        table = {r["system"]: r for r in csv.DictReader(f)}
    with (ROOT / "configs/spot-train.jsonl").open(encoding="utf-8") as f:
        train = [r["source_video_id"] for r in map(json.loads, f)]
    coverage = ROOT / "results/baselines/coverage.csv"
    shutil.copyfile(coverage, SITE / "data/coverage.csv")
    with coverage.open() as f:
        systems = {r["system"]: int(r["scored_trajectories"]) for r in csv.DictReader(f)}
    incomplete = [name for name, n in systems.items() if n != 400]
    if len(incomplete) != 2 or any(systems[name] != 399 or not name.endswith("Omni-Flash-Realtime") for name in incomplete):
        raise ValueError("Check the coverage footnote against the new release")
    best = max(float(table[name]["lcs"]) for name in systems)
    initial = repaired = 0
    for record in baseline_records("trajectory-scores"):
        if record["adaptivity"] is not None:
            initial += int(bool(record["initial_answer"]))
            repaired += int(bool(record["lcs"]))
    recognized = sum(pooled.values())
    shown = recognized - pooled["unpublished"]
    html = replace_region(html, "highlights", [
        '<div class="highlights">',
        f'<div><strong>{best:.2f}%</strong>Best lifecycle completion across {len(systems)} baselines</div>',
        f'<div><strong>{100 * repaired / initial:.2f}%</strong>Timely repairs after a valid first answer ({repaired:,}/{initial:,})</div>',
        f'<div><strong>{100 * pooled["correct"] / recognized:.2f}%</strong>Correct displays after recognition ({pooled["correct"]}/{recognized})</div>',
        '</div>'])
    html = replace_region(html, "recognized-summary", [
        f'<p>Of the {recognized} recognized cases, {shown} had an answer on screen at the deadline. '
        f'In {pooled["incorrect"]} of those {shown} ({100 * pooled["incorrect"] / shown:.2f}%), the displayed answer was incorrect.</p>'])
    rows = []
    for name in ("MMDuet2", "MMDuet2 + SPOT"):
        cells = "".join(f"<td>{table[name][key]}</td>" for key in ("lcs", "vat", "overall"))
        rows.append(f'<tr><th scope="row">{name}</th>{cells}</tr>')
    html = replace_region(html, "spot-summary", [
        '<div class="spot-core"><div><h3>MMDuet2 on Core-400</h3>',
        f'<p>SPOT trains on {len(train):,} trajectories from {len(set(train)):,} source videos. '
        'Compare the same base model before and after training.</p></div>',
        '<table class="spot-table"><caption class="sr">Core-400 results</caption><thead><tr>'
        '<th scope="col">System</th><th scope="col">LCS</th><th scope="col">VAT</th><th scope="col">Overall</th></tr></thead>',
        '<tbody>', *rows, '</tbody></table></div>'])
    _, sft, spot = transfer
    return replace_region(html, "transfer-summary", [
        f'<p>Compared with ordinary SFT, SPOT lowers early responses on StreamingBench from '
        f'{sft["streamingbench_early_pct"]}% to {spot["streamingbench_early_pct"]}% and raises RIVER content coverage '
        f'from {sft["river_content_coverage"]}% to {spot["river_content_coverage"]}%.</p>'])


def main():
    counts = public_answer_counts()
    options = []
    with (SITE / "data/public-answer-status.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("system", "recognized_cases", *STATUSES))
        for system, row in counts.items():
            writer.writerow((system, sum(row.values()), *(row[key] for key in STATUSES)))
            attributes = " ".join(f'data-{key}="{row[key]}"' for key in STATUSES)
            options.append(f"      <option {attributes}>{escape(system)}</option>")
    index = SITE / "index.html"
    html = replace_region(index.read_text(encoding="utf-8"), "recognition-options", options)
    lines, transfer = transfer_table()
    html = replace_region(html, "transfer-rows", lines)
    index.write_bytes(summaries(html, next(iter(counts.values())), transfer).encode())


if __name__ == "__main__":
    main()
