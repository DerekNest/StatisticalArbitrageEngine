"""Append-only JSONL storage rotated per UTC day, with gzip of finished days.

Layout: <root>/<stream>/<YYYY-MM-DD>.jsonl, and <YYYY-MM-DD>.jsonl.gz once the day is over.
Time complexity: O(1) per write (buffered); compression is O(file size) and runs off-loop.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

log = logging.getLogger(__name__)

NS_PER_DAY = 86_400_000_000_000


def day_index(ts_ns: int) -> int:
    """UTC day number (days since epoch) of a nanosecond timestamp."""
    return ts_ns // NS_PER_DAY


def day_string(idx: int) -> str:
    return datetime.fromtimestamp(idx * 86400, tz=UTC).strftime("%Y-%m-%d")


class JsonlStore:
    """One open file handle per stream; handles roll over when the UTC day changes."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._handles: dict[str, tuple[int, IO[str]]] = {}
        self.lines_written: dict[str, int] = {}

    def _open(self, stream: str, idx: int) -> IO[str]:
        folder = self.root / stream
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{day_string(idx)}.jsonl"
        # A hard kill can leave a partial last line; start a fresh line so readers can skip it.
        needs_newline = False
        if path.exists() and path.stat().st_size > 0:
            with path.open("rb") as probe:
                probe.seek(-1, os.SEEK_END)
                needs_newline = probe.read(1) != b"\n"
        handle = path.open("a", encoding="utf-8")
        if needs_newline:
            handle.write("\n")
        return handle

    def write(self, stream: str, ts_ns: int, line: str) -> None:
        """Append one already-serialized JSON line, filed under the UTC day of `ts_ns`."""
        idx = day_index(ts_ns)
        cur = self._handles.get(stream)
        if cur is None or cur[0] != idx:
            if cur is not None:
                cur[1].close()
            cur = (idx, self._open(stream, idx))
            self._handles[stream] = cur
        cur[1].write(line)
        cur[1].write("\n")
        self.lines_written[stream] = self.lines_written.get(stream, 0) + 1

    def write_obj(self, stream: str, ts_ns: int, obj: dict[str, Any]) -> None:
        self.write(stream, ts_ns, json.dumps(obj, separators=(",", ":")))

    def flush(self) -> None:
        for _, handle in self._handles.values():
            handle.flush()

    def close_stale(self, today_idx: int) -> None:
        """Close handles on finished days so they can be compressed."""
        for stream, (idx, handle) in list(self._handles.items()):
            if idx < today_idx:
                handle.close()
                del self._handles[stream]

    def close(self) -> None:
        for _, handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def compress_finished_days(self, today_idx: int) -> list[Path]:
        """Gzip every plain .jsonl for a day before `today_idx`. Safe to call repeatedly."""
        done: list[Path] = []
        if not self.root.exists():
            return done
        today = day_string(today_idx)
        for path in sorted(self.root.glob("*/*.jsonl")):
            if path.stem >= today:
                continue
            tmp = path.with_suffix(".jsonl.gz.tmp")
            target = path.with_suffix(".jsonl.gz")
            # Write to a temp name and rename so a crash never leaves a truncated .gz in place.
            with path.open("rb") as src, gzip.open(tmp, "wb", compresslevel=6) as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            tmp.replace(target)
            path.unlink()
            done.append(target)
            log.info("compressed %s", target)
        return done


def stream_files(root: Path, stream: str) -> list[Path]:
    """All files of a stream in chronological order (gz and plain)."""
    folder = root / stream
    if not folder.exists():
        return []
    files = [p for p in folder.iterdir() if p.name.endswith((".jsonl", ".jsonl.gz"))]
    return sorted(files, key=lambda p: p.name.split(".")[0])


def iter_lines(path: Path) -> Iterator[dict[str, Any]]:
    """Yield parsed records of one file, skipping any line that is not valid JSON."""
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def iter_stream(root: Path, stream: str, days: set[str] | None = None) -> Iterator[dict[str, Any]]:
    """Yield every record of a stream, optionally limited to the given YYYY-MM-DD days."""
    for path in stream_files(root, stream):
        if days is not None and path.name.split(".")[0] not in days:
            continue
        yield from iter_lines(path)


def list_days(root: Path, stream: str) -> list[str]:
    return sorted({p.name.split(".")[0] for p in stream_files(root, stream)})
