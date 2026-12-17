"""Resolve a portable VideoLive manifest against a local source-media directory."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_media(row, sources):
    """Catch mismatched modalities even when a wrong file has a matching hash."""
    video = Path(row["video_path"])
    audio = Path(row["audio_path"]) if row.get("audio_path") else None
    digests = row.get("media_sha256", {})
    identifier = row["trajectory_id"]
    if row.get("dataset") == "perception_test":
        expected = video.parent.parent / "audios" / video.with_suffix(".wav").name
        if audio != expected or row.get("audio_embedded_in_video"):
            raise ValueError(f"{identifier}: expected separate audio at {expected}")
    if audio and not row.get("audio_embedded_in_video"):
        if video == audio or (digests.get("video") and digests["video"] == digests.get("audio")):
            raise ValueError(f"{identifier}: separate audio must differ from the video")
    if row.get("source_video_id"):
        key = (row.get("dataset"), row["source_video_id"])
        media = (video, audio, digests.get("video"), digests.get("audio"))
        if sources.setdefault(key, media) != media:
            raise ValueError(f"{identifier}: inconsistent media paths or hashes for {key[1]}")


def prepare(manifest, root, output, verify):
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("The data root must be a directory")
    digests = {}
    sources = {}
    rows = []
    ids = set()
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            identifier = row["trajectory_id"]
            if identifier in ids:
                raise ValueError(f"Duplicate trajectory {identifier}")
            ids.add(identifier)
            check_media(row, sources)
            for kind in ("video", "audio"):
                key = kind + "_path"
                relative = row.get(key)
                if relative is None and kind == "audio":
                    continue
                path = Path(relative)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"{identifier}: expected a media path relative to the dataset root")
                path = root / path
                if not path.is_file():
                    raise FileNotFoundError(f"{identifier}: missing {path}")
                if verify:
                    expected = row["media_sha256"][kind]
                    if path not in digests:
                        digests[path] = hash_file(path)
                    if digests[path] != expected:
                        raise ValueError(f"{identifier}: {kind} SHA-256 mismatch for {relative}")
                row[key] = str(path)
            rows.append(row)
    if not rows:
        raise ValueError("Empty manifest")
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False, mode="w", encoding="utf-8") as f:
            temporary = Path(f.name)
        try:
            with temporary.open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            # An exclusive link makes publication atomic even for concurrent preparers.
            os.link(temporary, output)
        finally:
            temporary.unlink()
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/core400.jsonl"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional new JSONL with local absolute paths")
    parser.add_argument("--verify-hashes", action="store_true", help="Read and check the source media bytes")
    args = parser.parse_args()
    count = prepare(args.manifest, args.data_root, args.output, args.verify_hashes)
    print(f"Verified media paths for {count} trajectories" + (" and SHA-256 digests" if args.verify_hashes else ""))
