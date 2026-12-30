"""Walk a directory and decide what needs (re)indexing."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from . import config


@dataclass(frozen=True)
class FileEntry:
    rel_path: str
    size: int
    mtime_ns: int


def is_image_name(name: str) -> bool:
    if name in config.SKIP_FILE_NAMES or name.startswith(config.SKIP_FILE_PREFIXES):
        return False
    return os.path.splitext(name)[1].lower() in config.IMAGE_EXTS


def scan(root: Path) -> Iterator[FileEntry]:
    """Yield every allow-listed image under root. Never follows symlinked directories."""
    root = Path(root)
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            it = os.scandir(current)
        except (PermissionError, FileNotFoundError, OSError):
            continue
        with it:
            for entry in it:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        name = entry.name
                        if name in config.SKIP_DIR_NAMES or name.endswith(config.SKIP_DIR_SUFFIXES):
                            continue
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=True) and is_image_name(entry.name):
                        st = entry.stat()
                        rel = os.path.relpath(entry.path, root)
                        yield FileEntry(rel.replace(os.sep, "/"), st.st_size, st.st_mtime_ns)
                except OSError:
                    continue


@dataclass
class Plan:
    to_index: list[FileEntry] = field(default_factory=list)   # new or modified
    deleted: list[str] = field(default_factory=list)          # rel_paths gone from disk
    moved: list[tuple[str, str]] = field(default_factory=list)  # (old, new) same size+mtime
    unchanged: int = 0
    skipped_known_errors: int = 0


def make_plan(
    found: list[FileEntry],
    known: dict[str, tuple[int, int, int]],
    known_errors: dict[str, tuple[int, int]],
) -> Plan:
    """Compare disk to index. known: rel_path -> (id, size, mtime_ns)."""
    plan = Plan()
    found_paths = {f.rel_path for f in found}

    candidates_new: list[FileEntry] = []
    for f in found:
        k = known.get(f.rel_path)
        if k is not None:
            if k[1] == f.size and k[2] == f.mtime_ns:
                plan.unchanged += 1
            else:
                plan.to_index.append(f)           # modified in place
            continue
        err = known_errors.get(f.rel_path)
        if err is not None and err == (f.size, f.mtime_ns):
            plan.skipped_known_errors += 1        # failed before, file untouched since
            continue
        candidates_new.append(f)

    gone = {p: known[p] for p in known if p not in found_paths}

    # Move detection: a vanished path and a new path with identical (size, mtime_ns).
    # Only trust it when the signature is unique on both sides.
    gone_by_sig: dict[tuple[int, int], list[str]] = {}
    for p, (_id, size, mtime) in gone.items():
        gone_by_sig.setdefault((size, mtime), []).append(p)
    new_by_sig: dict[tuple[int, int], list[FileEntry]] = {}
    for f in candidates_new:
        new_by_sig.setdefault((f.size, f.mtime_ns), []).append(f)

    moved_old: set[str] = set()
    moved_new: set[str] = set()
    for sig, olds in gone_by_sig.items():
        news = new_by_sig.get(sig, [])
        if len(olds) == 1 and len(news) == 1:
            plan.moved.append((olds[0], news[0].rel_path))
            moved_old.add(olds[0])
            moved_new.add(news[0].rel_path)

    plan.to_index.extend(f for f in candidates_new if f.rel_path not in moved_new)
    plan.deleted = [p for p in gone if p not in moved_old]
    return plan
