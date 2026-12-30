"""In-memory similarity search over the indexed embeddings.

At 100-300k images x 768 dims this is one float32 matrix-vector product (tens of ms with
Accelerate-backed NumPy), so no vector database is needed.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from .db import IndexDB


@dataclass
class Hit:
    id: int
    score: float
    rel_path: str
    width: int | None
    height: int | None
    taken_at: str | None
    camera: str | None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Filters:
    date_from: str | None = None      # inclusive, "YYYY-MM-DD" or ISO datetime prefix
    date_to: str | None = None        # inclusive day: "2024-06-30" matches through the whole day
    camera: str | None = None         # case-insensitive substring
    folder: str | None = None         # rel_path prefix, e.g. "2024/Iceland"

    def is_empty(self) -> bool:
        return not (self.date_from or self.date_to or self.camera or self.folder)


class SearchIndex:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._clear()

    def clear(self) -> None:
        with self._lock:
            self._clear()

    def _clear(self) -> None:
        self.ids = np.zeros(0, dtype=np.int64)
        self.mat = np.zeros((0, 0), dtype=np.float32)
        self.paths: list[str] = []
        self.widths: list[int | None] = []
        self.heights: list[int | None] = []
        self.taken: list[str | None] = []
        self.cameras: list[str | None] = []
        self._pos: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.ids)

    # ------------------------------------------------------------------ loading
    def load(self, db: IndexDB) -> None:
        """Full reload (use after deletions / modifications / reset)."""
        with self._lock:
            self._clear()
            self._append(db, 0)

    def append_new(self, db: IndexDB) -> int:
        """Cheap incremental refresh: only rows added since the last load. Returns rows added."""
        with self._lock:
            last = int(self.ids[-1]) if len(self.ids) else 0
            return self._append(db, last)

    def _append(self, db: IndexDB, min_id: int) -> int:
        ids_parts, mat_parts = [], []
        added = 0
        for rows in db.iter_rows(min_id):
            ids_parts.append(np.fromiter((r["id"] for r in rows), dtype=np.int64, count=len(rows)))
            mat_parts.append(
                np.vstack([np.frombuffer(r["embedding"], dtype=np.float16) for r in rows]).astype(np.float32)
            )
            for r in rows:
                self.paths.append(r["rel_path"])
                self.widths.append(r["width"])
                self.heights.append(r["height"])
                self.taken.append(r["taken_at"])
                self.cameras.append(r["camera"])
            added += len(rows)
        if added:
            new_ids = np.concatenate(ids_parts)
            new_mat = np.vstack(mat_parts)
            start = len(self.ids)
            self.ids = np.concatenate([self.ids, new_ids]) if len(self.ids) else new_ids
            self.mat = np.vstack([self.mat, new_mat]) if len(self.mat) else new_mat
            for off, i in enumerate(new_ids.tolist()):
                self._pos[i] = start + off
        return added

    # ------------------------------------------------------------------ queries
    def _mask(self, f: Filters) -> np.ndarray | None:
        if f.is_empty():
            return None
        n = len(self.ids)
        mask = np.ones(n, dtype=bool)
        if f.date_from or f.date_to:
            lo = f.date_from or ""
            hi = (f.date_to + "\U0010ffff") if f.date_to else None     # include the whole end day
            for i, t in enumerate(self.taken):
                if t is None or t < lo or (hi is not None and t > hi):
                    mask[i] = False
        if f.camera:
            needle = f.camera.lower()
            for i, c in enumerate(self.cameras):
                if mask[i] and (c is None or needle not in c.lower()):
                    mask[i] = False
        if f.folder:
            prefix = f.folder.strip("/")
            for i, p in enumerate(self.paths):
                if mask[i] and not (p == prefix or p.startswith(prefix + "/")):
                    mask[i] = False
        return mask

    def search_vector(
        self, q: np.ndarray, k: int = 60, filters: Filters | None = None,
        per_folder_cap: int | None = None, exclude_id: int | None = None,
    ) -> list[Hit]:
        with self._lock:
            n = len(self.ids)
            if n == 0:
                return []
            q = np.asarray(q, dtype=np.float32).reshape(-1)
            qn = np.linalg.norm(q)
            if qn == 0:
                return []
            scores = self.mat @ (q / qn)
            mask = self._mask(filters) if filters else None
            if mask is not None:
                scores = np.where(mask, scores, -np.inf)
            if exclude_id is not None and exclude_id in self._pos:
                scores[self._pos[exclude_id]] = -np.inf

            # With a per-folder cap we need a deeper candidate pool to fill k results.
            pool = min(n, k * (12 if per_folder_cap else 1))
            if pool < n:
                cand = np.argpartition(-scores, pool - 1)[:pool]
            else:
                cand = np.arange(n)
            cand = cand[np.argsort(-scores[cand])]

            hits: list[Hit] = []
            per_folder: dict[str, int] = {}
            for i in cand:
                s = float(scores[i])
                if s == -np.inf:
                    break
                p = self.paths[i]
                if per_folder_cap:
                    folder = p.rsplit("/", 1)[0] if "/" in p else ""
                    if per_folder.get(folder, 0) >= per_folder_cap:
                        continue
                    per_folder[folder] = per_folder.get(folder, 0) + 1
                hits.append(Hit(int(self.ids[i]), s, p, self.widths[i], self.heights[i],
                                self.taken[i], self.cameras[i]))
                if len(hits) >= k:
                    break
            return hits

    def vector_for(self, image_id: int) -> np.ndarray | None:
        with self._lock:
            pos = self._pos.get(image_id)
            return None if pos is None else self.mat[pos].copy()
