"""Small shared helpers: atomic IO, hashing, compression, formatting."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import zstandard as zstd


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_hex(data: bytes | str, length: int | None = None) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    return digest[:length] if length else digest


def blake_int(data: str | bytes, bits: int = 64) -> int:
    if isinstance(data, str):
        data = data.encode("utf-8")
    nbytes = max(1, bits // 8)
    return int.from_bytes(hashlib.blake2b(data, digest_size=nbytes).digest(), "little")


def b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def b64d(data: str) -> bytes:
    return base64.b64decode(data.encode("ascii"))


def zstd_compress(data: bytes, level: int = 10) -> bytes:
    return zstd.ZstdCompressor(level=level).compress(data)


def zstd_decompress(data: bytes) -> bytes:
    # Streaming reader handles frames whose size was not written in the header.
    return zstd.ZstdDecompressor().stream_reader(data).read()


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


def load_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save_json(path: str | Path, obj: Any, indent: int | None = 2) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent))


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def truncate(text: str, limit: int = 400, suffix: str = "...") -> str:
    text = normalize_ws(text)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(suffix))].rstrip() + suffix


def human_bytes(n: float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0 or unit == "TB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.2f} TB"


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_name(name: str, fallback: str = "item") -> str:
    cleaned = _SAFE_NAME_RE.sub("_", (name or "").strip()).strip("._-")
    return cleaned[:80] or fallback


def dir_size(path: str | Path, patterns: tuple[str, ...] = ("**/*",)) -> int:
    path = Path(path)
    if not path.exists():
        return 0
    total = 0
    seen: set[Path] = set()
    for pattern in patterns:
        for item in path.glob(pattern):
            if item.is_file() and item not in seen:
                seen.add(item)
                try:
                    total += item.stat().st_size
                except OSError:
                    pass
    return total
