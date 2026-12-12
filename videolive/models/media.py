"""Question-aligned 2 FPS video frames used by the native MMDuet2 interface."""

from collections import OrderedDict
from functools import lru_cache
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..identity import digest_record, media_digest, sha256_file, snapshot

INTERVAL_MS = 500


def _version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def run_inputs(args, *, training):
    """Record the same data, code and acceleration contracts for both entry points."""
    return dict(
        schema=2, manifest=sha256_file(args.manifest),
        weights=snapshot(args.weights), upstream=snapshot(args.upstream, source=True),
        cache=str(args.cache.resolve()),
        data_root=str(args.data_root.resolve()) if args.data_root else None,
        interval_ms=INTERVAL_MS, decoder=decoder_version(),
        attention="sdpa-grouped-vision-v1", bounded_prefill=not training,
        libraries={name: _version(name) for name in
                   ("torch", "transformers", "peft", "qwen-vl-utils", "Pillow")})


@lru_cache(maxsize=1)
def decoder_version():
    return dict(algorithm="opencv-time-seek-jpeg-v1", opencv=next(
        (v for v in map(_version, ("opencv-python-headless", "opencv-python",
                                   "opencv-contrib-python", "opencv-contrib-python-headless")) if v), None))


def read_rgb(path):
    from PIL import Image
    with Image.open(path) as image:
        return image.convert("RGB")


class FrameCache:
    """Keep decoded RGB images for a single episode. Never share a session's text or KV."""

    def __init__(self, limit_bytes=128 << 20):
        self.limit = limit_bytes
        self.clear()

    def clear(self):
        self.images = OrderedDict()
        self.used = 0

    def get(self, path):
        if path in self.images:
            self.images.move_to_end(path)
            return self.images[path][0].copy()
        image = read_rgb(path)
        size = image.width * image.height * 4  # RGB uses up to four bytes/pixel in Pillow.
        if size <= self.limit:
            while self.used + size > self.limit:
                self.used -= self.images.popitem(last=False)[1][1]
            self.images[path] = (image, size)
            self.used += size
            return image.copy()
        return image


def read_manifest(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    ids = [row["trajectory_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated trajectory ID in manifest")
    return rows


def frame_paths(row, cache, data_root=None):
    """Use a prepared cache or decode missing frames from the source video."""
    tid = row["trajectory_id"]
    if Path(tid).name != tid or tid in {".", "..", ""}:
        raise ValueError("Expected a trajectory ID without path separators")
    source = Path(data_root) / row["video_path"] if data_root is not None else None
    expected = row.get("media_sha256", {}).get("video")
    if not expected:
        if source is None:
            raise FileNotFoundError("Need a manifest video digest or --data-root for verified frames")
        expected = media_digest(source)
    key = dict(video=row["video_path"], sha256=expected, start_ms=row["source_media_start_ms"],
               duration_ms=row["duration_ms"], interval_ms=INTERVAL_MS, decoder=decoder_version())
    # Separate generations allow concurrent readers and leave old, unverified caches intact.
    directory = Path(cache) / "v2" / digest_record(key)
    receipt = directory / "source.json"
    paths = {t: directory / f"frame_{t:08d}.jpg"
             for t in range(0, row["duration_ms"] + 1, INTERVAL_MS)}
    if receipt.is_file() and json.loads(receipt.read_text(encoding="utf-8")) == key:
        missing = [t for t, path in paths.items() if not path.is_file() or not path.stat().st_size]
    else:
        missing = list(paths)
    if not missing:
        return paths
    if source is None:
        raise FileNotFoundError("No complete verified frame cache. Supply --data-root to build it.")
    if media_digest(source) != expected:
        raise ValueError(f"Video SHA-256 differs from the manifest: {source}")
    import cv2

    directory.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise OSError(f"Could not open {source}")
        for t in missing:
            target = row["source_media_start_ms"] + t
            for fallback in (0, 1, 5, 10, 25, 50, 100):
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0, target - fallback))
                ok, frame = cap.read()
                if ok and frame is not None:
                    break
            else:
                raise OSError(f"Cannot decode frame at {target} ms from {source}")
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                raise OSError(f"Cannot encode {paths[t]}")
            with NamedTemporaryFile(dir=directory, delete=False) as temp:
                temp.write(encoded.tobytes())
            Path(temp.name).replace(paths[t])
    finally:
        cap.release()
    with NamedTemporaryFile(dir=directory, delete=False) as temp:
        temp.write(json.dumps(key, sort_keys=True).encode())
    Path(temp.name).replace(receipt)
    return paths
