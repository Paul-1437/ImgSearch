"""Incremental indexer: scan -> plan -> parallel decode -> GPU embed -> SQLite."""

from __future__ import annotations

import multiprocessing as mp
import shutil
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import config
from .db import IndexDB
from .decode import Decoded, decode_one, init_worker
from .embedder import Embedder
from .scanner import FileEntry, make_plan, scan


class IndexingError(RuntimeError):
    pass


def thumb_path(cache_dir: Path, library_id: str, image_id: int) -> Path:
    return Path(cache_dir) / library_id / str(image_id // 1000) / f"{image_id}.jpg"


@dataclass
class Progress:
    phase: str = "idle"            # idle | scanning | indexing | done | cancelled | error
    root: str = ""
    message: str = ""
    found: int = 0                 # files seen by the scanner
    total: int = 0                 # files to (re)index this run
    done: int = 0                  # processed this run (ok + errors)
    errors: int = 0                # failures this run
    moved: int = 0
    deleted: int = 0
    unchanged: int = 0
    images_per_sec: float = 0.0    # recent throughput
    gpu_busy_pct: float = 0.0      # ~100 => GPU-bound; low => decode/disk-bound
    started_at: float = 0.0
    elapsed: float = 0.0
    eta_seconds: float | None = None
    _samples: deque = field(default_factory=lambda: deque(maxlen=40), repr=False)

    def public(self) -> dict:
        d = asdict(self)
        d.pop("_samples", None)
        return d


class Indexer:
    def __init__(self, embedder: Embedder, cache_dir: Path | None = None):
        self.embedder = embedder
        self.cache_dir = Path(cache_dir) if cache_dir else config.default_cache_dir()
        self.progress = Progress()
        self.cancel_event = threading.Event()

    # ------------------------------------------------------------------ public
    def run(self, root: Path, *, reset: bool = False) -> Progress:
        """Index `root`. Safe to re-run; only new/changed files are processed."""
        p = self.progress = Progress(phase="scanning", root=str(root), started_at=time.time())
        self.cancel_event.clear()
        db = None
        try:
            root = Path(root).expanduser()
            if not root.is_dir():
                raise IndexingError(f"Folder not found: {root} (is the drive mounted?)")
            db = IndexDB(root, model_name=self.embedder.name, pretrained=self.embedder.pretrained,
                         dim=self.embedder.dim, force_model=reset)
            if reset:
                db.reset()
                shutil.rmtree(self.cache_dir / db.library_id, ignore_errors=True)   # ids restart at 1

            found: list[FileEntry] = []
            for i, entry in enumerate(scan(root)):
                found.append(entry)
                if i % 500 == 0:
                    p.found = len(found)
                    p.elapsed = time.time() - p.started_at
                if self.cancel_event.is_set():
                    break
            p.found = len(found)
            if self.cancel_event.is_set():
                return self._finish(p, db, "cancelled", "Cancelled during scan")

            known = db.known_files()
            if not found and known:
                raise IndexingError(
                    f"Scan found 0 images but the index holds {len(known)}. The drive may be unmounted or "
                    f"unreadable; refusing to delete the index entries."
                )

            plan = make_plan(found, known, db.known_errors())
            for old, new in plan.moved:
                db.rename_path(old, new)
            for image_id in db.delete_paths(plan.deleted):
                self._remove_thumb(db.library_id, image_id)
            db.commit()
            p.moved, p.deleted, p.unchanged = len(plan.moved), len(plan.deleted), plan.unchanged

            todo = sorted(plan.to_index, key=lambda f: f.rel_path)
            p.total = len(todo)
            p.phase = "indexing"
            p.message = f"{len(todo)} to index"
            if todo:
                self._index_files(root, db, todo, p)
            if self.cancel_event.is_set():
                return self._finish(p, db, "cancelled", f"Cancelled; {p.done}/{p.total} processed (resumable)")
            return self._finish(p, db, "done", f"Done: {db.count()} images indexed, {db.error_count()} unreadable")
        except Exception as e:
            p.phase, p.message = "error", f"{type(e).__name__}: {e}"
            if db:
                db.close()
            raise

    def cancel(self) -> None:
        self.cancel_event.set()

    # ----------------------------------------------------------------- internals
    def _finish(self, p: Progress, db: IndexDB, phase: str, message: str) -> Progress:
        db.commit()
        p.phase, p.message = phase, message
        p.elapsed = time.time() - p.started_at
        p.eta_seconds = 0.0 if phase == "done" else None
        db.close()
        return p

    def _remove_thumb(self, library_id: str, image_id: int) -> None:
        try:
            thumb_path(self.cache_dir, library_id, image_id).unlink(missing_ok=True)
        except OSError:
            pass

    def _update_rate(self, p: Progress, gpu_seconds: float) -> None:
        now = time.time()
        p.elapsed = now - p.started_at
        p._samples.append((now, p.done))
        if len(p._samples) >= 2:
            (t0, d0), (t1, d1) = p._samples[0], p._samples[-1]
            if t1 > t0:
                p.images_per_sec = round((d1 - d0) / (t1 - t0), 2)
        p.gpu_busy_pct = round(min(100.0, 100.0 * gpu_seconds / max(p.elapsed, 1e-6)), 1)
        remaining = p.total - p.done
        p.eta_seconds = remaining / p.images_per_sec if p.images_per_sec > 0 else None

    def _index_files(self, root: Path, db: IndexDB, todo: list[FileEntry], p: Progress) -> None:
        size = self.embedder.input_size
        window = max(config.BATCH_SIZE * 3, config.DECODE_WORKERS * 4)
        buffer: list[Decoded] = []
        gpu_seconds = 0.0
        since_commit = 0

        def flush() -> None:
            nonlocal gpu_seconds, since_commit
            if not buffer:
                return
            batch = np.stack([d.pixels for d in buffer])
            t0 = time.perf_counter()
            vecs = self.embedder.encode_images(batch)
            gpu_seconds += time.perf_counter() - t0
            for d, vec in zip(buffer, vecs):
                image_id = db.upsert_image(d.rel_path, d.size, d.mtime_ns, d.width, d.height,
                                           d.taken_at, d.camera, vec)
                self._write_thumb(db.library_id, image_id, d.thumb)
            since_commit += len(buffer)
            p.done += len(buffer)
            buffer.clear()
            if since_commit >= config.COMMIT_EVERY:
                db.commit()                      # batched commits: safe against an accidental eject
                since_commit = 0
            self._update_rate(p, gpu_seconds)

        def handle(d: Decoded) -> None:
            if d.error or d.pixels is None:
                db.record_error(d.rel_path, d.size, d.mtime_ns, d.error or "unknown decode error")
                p.errors += 1
                p.done += 1
                return
            buffer.append(d)
            if len(buffer) >= config.BATCH_SIZE:
                flush()

        ctx = mp.get_context("spawn")
        pool = ProcessPoolExecutor(max_workers=config.DECODE_WORKERS, mp_context=ctx, initializer=init_worker)
        inflight: dict[Future, FileEntry] = {}
        queue = iter(todo)
        exhausted = False

        def submit(f: FileEntry) -> None:
            fut = pool.submit(decode_one, str(root / f.rel_path), f.rel_path, f.size, f.mtime_ns, size)
            inflight[fut] = f

        try:
            while True:
                while not exhausted and len(inflight) < window and not self.cancel_event.is_set():
                    f = next(queue, None)
                    if f is None:
                        exhausted = True
                        break
                    submit(f)
                if not inflight:
                    break
                if self.cancel_event.is_set():
                    for fut in list(inflight):
                        if fut.cancel():
                            del inflight[fut]
                    if not inflight:
                        break

                finished, _ = wait(list(inflight), timeout=1.0, return_when=FIRST_COMPLETED)
                suspects: list[FileEntry] = []
                crashed = False
                for fut in finished:
                    entry = inflight.pop(fut)
                    try:
                        handle(fut.result())
                    except BrokenProcessPool:
                        crashed = True
                        suspects.append(entry)
                    except Exception as e:        # unexpected worker error
                        handle(Decoded(entry.rel_path, entry.size, entry.mtime_ns, error=f"{type(e).__name__}: {e}"))
                if crashed:
                    # A decoder process died (typically a native-library crash on a corrupt file).
                    # Everything still in flight is suspect: re-run each one in isolation so the
                    # culprit is identified and the innocent files still get indexed.
                    suspects.extend(inflight.values())
                    inflight.clear()
                    pool.shutdown(wait=False, cancel_futures=True)
                    for d in self._decode_isolated(root, suspects, size):
                        handle(d)
                    pool = ProcessPoolExecutor(max_workers=config.DECODE_WORKERS, mp_context=ctx,
                                               initializer=init_worker)
            flush()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            flush() if buffer else None
            db.commit()

    @staticmethod
    def _decode_isolated(root: Path, files: list[FileEntry], size: int):
        ctx = mp.get_context("spawn")
        pool = ProcessPoolExecutor(max_workers=1, mp_context=ctx, initializer=init_worker)
        try:
            for f in files:
                fut = pool.submit(decode_one, str(root / f.rel_path), f.rel_path, f.size, f.mtime_ns, size)
                try:
                    yield fut.result()
                except BrokenProcessPool:
                    yield Decoded(f.rel_path, f.size, f.mtime_ns, error="decoder crashed on this file")
                    pool.shutdown(wait=False, cancel_futures=True)
                    pool = ProcessPoolExecutor(max_workers=1, mp_context=ctx, initializer=init_worker)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _write_thumb(self, library_id: str, image_id: int, data: bytes | None) -> None:
        if not data:
            return
        path = thumb_path(self.cache_dir, library_id, image_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)               # atomic: the UI never sees half-written thumbnails
