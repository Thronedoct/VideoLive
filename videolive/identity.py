"""Content identities shared by model collection, training and judging."""

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_record(record):
    raw = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _stamp(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@lru_cache(maxsize=4096)
def _media_digest(path, stamp):
    value = sha256_file(path)
    if _stamp(path) != stamp:
        raise ValueError(f"Source changed during hashing: {path}")
    return value


def media_digest(path):
    path = Path(path).resolve()
    return _media_digest(path, _stamp(path))


def _weight_digest(path):
    """Small files always get a full hash. Reuse large-shard hashes on POSIX only."""
    stamp = _stamp(path)
    if os.name != "posix" or stamp[2] < 256 << 20:
        return sha256_file(path)
    cache = os.environ.get("VIDEOLIVE_HASH_CACHE")
    if not cache:
        return sha256_file(path)
    directory = Path(cache)
    entry = directory / digest_record([str(path.resolve()), stamp])
    if entry.is_file():
        cached = entry.read_text(encoding="ascii").strip()
        if len(cached) == 64 and all(c in "0123456789abcdef" for c in cached):
            return cached
    value = sha256_file(path)
    if stamp != _stamp(path):
        raise ValueError(f"Weight changed during hashing: {path}")
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, delete=False) as tmp:
        tmp.write(value.encode())
    Path(tmp.name).replace(entry)
    return value


def snapshot(path, *, source=False):
    """Resolve symlinked model shards and fingerprint the contents the loader reads."""
    root = Path(path).resolve(strict=True)
    candidates = root.rglob("*.py") if source else root.iterdir()
    suffixes = {".safetensors", ".bin", ".model", ".jinja", ".tiktoken", ".json", ".txt", ".py"}
    files = {p.relative_to(root).as_posix(): _weight_digest(p) for p in sorted(candidates)
             if p.is_file() and p.suffix in suffixes and not p.name.startswith(".")}
    if not files:
        raise ValueError(f"No model or source files under {root}")
    return dict(path=str(root), sha256=files)
