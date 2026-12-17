"""Collect custom model outputs, export judge tasks and optionally replay the CPU demo."""

import argparse
from pathlib import Path

from videolive.cli import main as videolive
from videolive.models.media import INTERVAL_MS, frame_paths, read_manifest
from videolive.models.run import OUTPUTS, collect_episode

from .adapter import Adapter

FIXTURE = Path(__file__).resolve().parents[1] / "replay"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, help="Use a real video manifest instead of the toy sensor")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("outputs/core-frames"))
    args = parser.parse_args()
    if args.data_root and not args.manifest:
        parser.error("--data-root requires --manifest")
    manifest = args.manifest or FIXTURE / "manifest.jsonl"
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.mkdir(parents=True)
    session = Adapter()
    natural, probes = (args.output / name for name in OUTPUTS)
    for row in read_manifest(manifest):
        if args.manifest:
            frames = frame_paths(row, args.cache, args.data_root)
        else:
            # Simulated observations, independent of the manifest's reference labels.
            sensor = [None, "pouring", "pouring", "pouring", None,
                      "stirring", "stirring", "stirring", "stirring"]
            frames = {i * INTERVAL_MS: value for i, value in enumerate(sensor)}
        collect_episode(session, row, frames, args.output, append=True)

    inputs = ["--manifest", str(manifest), "--traces", str(natural), "--probes", str(probes)]
    videolive(["judge-tasks", *inputs, "--output", str(args.output / "tasks.jsonl")])
    if not args.manifest:
        videolive(["replay", *inputs, "--verdicts", str(FIXTURE / "verdicts.jsonl")])
    else:
        print(f"Ready to judge {args.output / 'tasks.jsonl'}")


if __name__ == "__main__":
    main()
