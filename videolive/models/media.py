"""Question-aligned 2 FPS video frames used by the native MMDuet2 interface."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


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
    directory = Path(cache) / tid / "frames"
    times = range(0, row["duration_ms"] + 1, 500)
    paths = {t: directory / f"frame_{t:08d}.jpg" for t in times}
    missing = [t for t, path in paths.items() if not path.is_file()]
    if not missing:
        return paths
    if data_root is None:
        raise FileNotFoundError(f"Missing {paths[missing[0]]}. Supply --data-root to build frames.")
    import cv2

    directory.mkdir(parents=True, exist_ok=True)
    source = Path(data_root) / row["video_path"]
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
    return paths
