"""SQLite index. One file per library under the program's private data directory."""

from __future__ import annotations

import sqlite3
import time
import uuid
from pathlib import Path

import numpy as np

from . import config

SCHEMA_VERSION = "2"

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    id         INTEGER PRIMARY KEY,
    rel_path   TEXT NOT NULL UNIQUE,
    size       INTEGER NOT NULL,
    mtime_ns   INTEGER NOT NULL,
    width      INTEGER,
    height     INTEGER,
    taken_at   TEXT,              -- ISO 8601 from EXIF, may be NULL
    camera     TEXT,
    embedding  BLOB NOT NULL,     -- float16, L2-normalised
    indexed_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_images_taken ON images(taken_at);
CREATE INDEX IF NOT EXISTS idx_images_camera ON images(camera);
CREATE TABLE IF NOT EXISTS errors (
    rel_path TEXT PRIMARY KEY,
    size     INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    message  TEXT NOT NULL,
    at       REAL NOT NULL
);
-- Finder-tag manifest: exactly the tags *we* added, so undo never touches the user's own tags.
-- Keyed by rel_path (not image id): the tags live on the files and outlast an index reset.
CREATE TABLE IF NOT EXISTS tag_runs (
    id          INTEGER PRIMARY KEY,
    started_at  REAL NOT NULL,
    vocab       TEXT,
    params      TEXT
);
CREATE TABLE IF NOT EXISTS tag_applied (
    rel_path   TEXT NOT NULL,
    tag        TEXT NOT NULL,
    score      REAL,
    run_id     INTEGER NOT NULL,
    applied_at REAL NOT NULL,
    PRIMARY KEY (rel_path, tag)
);
CREATE INDEX IF NOT EXISTS idx_tag_applied_tag ON tag_applied(tag);
CREATE INDEX IF NOT EXISTS idx_tag_applied_run ON tag_applied(run_id);
"""


class ModelMismatch(RuntimeError):
    """The index was built with a different model than the one now configured."""


class IndexDB:
    @classmethod
    def open_existing(cls, root: Path) -> "IndexDB":
        """Open an index without a model (for tag commands, status, undo). Never creates one."""
        path = config.index_dir(root) / config.INDEX_FILENAME
        if not path.is_file():
            raise FileNotFoundError(f"No index found in {Path(root)} (run `imgsearch clip-index` first)")
        return cls(root, model_name=None, pretrained=None, dim=None)

    def __init__(self, root: Path, *, model_name: str | None, pretrained: str | None, dim: int | None,
                 force_model: bool = False):
        """force_model=True adopts a different model: existing rows are discarded (needs re-index).

        model_name=None opens an existing index as-is, without checking or adopting a model."""
        self.root = Path(root).resolve()
        self.dir = config.index_dir(self.root)
        if self.dir != self.root / config.INDEX_DIRNAME:
            config.DATA.mkdir(mode=0o700, exist_ok=True)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / config.INDEX_FILENAME
        self.conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        # WAL + NORMAL: survives an unclean unmount, commits stay cheap.
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)          # CREATE IF NOT EXISTS: older indexes gain the tag tables
        self._init_meta(model_name, pretrained, dim, force_model)
        if self.get_meta("schema_version") != SCHEMA_VERSION:
            self.set_meta("schema_version", SCHEMA_VERSION)
            self.conn.commit()

    # -- meta ---------------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def _adopt_model(self, model_name: str, pretrained: str, dim: int | None) -> None:
        self.set_meta("model_name", model_name)
        self.set_meta("pretrained", pretrained)
        if dim is not None:
            self.set_meta("dim", str(dim))
        self.conn.commit()

    def _init_meta(self, model_name: str | None, pretrained: str | None, dim: int | None, force: bool) -> None:
        existing = self.get_meta("model_name")
        if model_name is None or pretrained is None:
            if existing is None:
                raise FileNotFoundError("This folder has no usable index (run `imgsearch clip-index` first)")
            return
        if existing is None:
            self.set_meta("schema_version", SCHEMA_VERSION)
            self.set_meta("library_id", uuid.uuid4().hex)
            self._adopt_model(model_name, pretrained, dim)
            return
        have = (existing, self.get_meta("pretrained"))
        want = (model_name, pretrained)
        stored_dim = self.get_meta("dim")
        dim_changed = dim is not None and stored_dim is not None and int(stored_dim) != dim
        if have != want or dim_changed:
            if not force:
                why = (f"Index was built with {have[0]}/{have[1]} but {want[0]}/{want[1]} is configured"
                       if have != want else f"Embedding dimension changed: index has {stored_dim}, model gives {dim}")
                raise ModelMismatch(f"{why}. Re-index with reset=True to rebuild it with the new model.")
            self.reset()                       # old vectors are meaningless for the new model
            self._adopt_model(model_name, pretrained, dim)
        elif dim is not None and stored_dim is None:
            self.set_meta("dim", str(dim))
            self.conn.commit()

    @property
    def library_id(self) -> str:
        return self.get_meta("library_id") or ""

    def reset(self) -> None:
        """Drop all indexed data (keeps library_id so thumbnail cache paths stay stable)."""
        self.conn.execute("DELETE FROM images")
        self.conn.execute("DELETE FROM errors")
        self.conn.commit()

    # -- images -------------------------------------------------------------
    def known_files(self) -> dict[str, tuple[int, int, int]]:
        """rel_path -> (id, size, mtime_ns)"""
        rows = self.conn.execute("SELECT id, rel_path, size, mtime_ns FROM images")
        return {r["rel_path"]: (r["id"], r["size"], r["mtime_ns"]) for r in rows}

    def known_errors(self) -> dict[str, tuple[int, int]]:
        rows = self.conn.execute("SELECT rel_path, size, mtime_ns FROM errors")
        return {r["rel_path"]: (r["size"], r["mtime_ns"]) for r in rows}

    def upsert_image(
        self, rel_path: str, size: int, mtime_ns: int, width: int | None, height: int | None,
        taken_at: str | None, camera: str | None, embedding: np.ndarray,
    ) -> int:
        blob = np.asarray(embedding, dtype=np.float16).tobytes()
        self.conn.execute(
            """INSERT INTO images(rel_path,size,mtime_ns,width,height,taken_at,camera,embedding,indexed_at)
               VALUES(?,?,?,?,?,?,?,?,?)
               ON CONFLICT(rel_path) DO UPDATE SET
                 size=excluded.size, mtime_ns=excluded.mtime_ns, width=excluded.width,
                 height=excluded.height, taken_at=excluded.taken_at, camera=excluded.camera,
                 embedding=excluded.embedding, indexed_at=excluded.indexed_at""",
            (rel_path, size, mtime_ns, width, height, taken_at, camera, blob, time.time()),
        )
        self.conn.execute("DELETE FROM errors WHERE rel_path=?", (rel_path,))
        row = self.conn.execute("SELECT id FROM images WHERE rel_path=?", (rel_path,)).fetchone()
        return int(row["id"])

    def record_error(self, rel_path: str, size: int, mtime_ns: int, message: str) -> None:
        self.conn.execute(
            """INSERT INTO errors(rel_path,size,mtime_ns,message,at) VALUES(?,?,?,?,?)
               ON CONFLICT(rel_path) DO UPDATE SET
                 size=excluded.size, mtime_ns=excluded.mtime_ns, message=excluded.message, at=excluded.at""",
            (rel_path, size, mtime_ns, message[:500], time.time()),
        )

    def delete_paths(self, rel_paths: list[str]) -> list[int]:
        ids: list[int] = []
        for p in rel_paths:
            row = self.conn.execute("SELECT id FROM images WHERE rel_path=?", (p,)).fetchone()
            if row:
                ids.append(int(row["id"]))
            self.conn.execute("DELETE FROM images WHERE rel_path=?", (p,))
            self.conn.execute("DELETE FROM errors WHERE rel_path=?", (p,))
            self.conn.execute("DELETE FROM tag_applied WHERE rel_path=?", (p,))   # file is gone
        return ids

    def rename_path(self, old: str, new: str) -> None:
        self.conn.execute("UPDATE images SET rel_path=? WHERE rel_path=?", (new, old))
        # Finder tags travel with a moved file, so the manifest must follow it.
        self.conn.execute("UPDATE OR REPLACE tag_applied SET rel_path=? WHERE rel_path=?", (new, old))

    def commit(self) -> None:
        self.conn.commit()

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) c FROM images").fetchone()["c"])

    def error_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) c FROM errors").fetchone()["c"])

    def errors(self, limit: int = 200) -> list[dict]:
        rows = self.conn.execute(
            "SELECT rel_path, message, at FROM errors ORDER BY at DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in rows]

    def get_image(self, image_id: int) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT id, rel_path, size, mtime_ns, width, height, taken_at, camera FROM images WHERE id=?",
            (image_id,),
        ).fetchone()

    def iter_rows(self, min_id: int = 0, chunk: int = 20000):
        """Stream (id, rel_path, width, height, taken_at, camera, embedding) rows with id > min_id."""
        cur = self.conn.execute(
            "SELECT id, rel_path, width, height, taken_at, camera, embedding "
            "FROM images WHERE id > ? ORDER BY id",
            (min_id,),
        )
        while True:
            rows = cur.fetchmany(chunk)
            if not rows:
                return
            yield rows

    # -- Finder-tag manifest --------------------------------------------------
    def create_tag_run(self, vocab: str, params: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO tag_runs(started_at, vocab, params) VALUES(?,?,?)", (time.time(), vocab, params))
        self.conn.commit()
        return int(cur.lastrowid)

    def record_tags(self, run_id: int, rows: list[tuple[str, str, float | None]]) -> None:
        """rows: (rel_path, tag, score). Call *before* writing the xattr, then commit."""
        now = time.time()
        self.conn.executemany(
            """INSERT INTO tag_applied(rel_path, tag, score, run_id, applied_at) VALUES(?,?,?,?,?)
               ON CONFLICT(rel_path, tag) DO UPDATE SET
                 score=excluded.score, run_id=excluded.run_id, applied_at=excluded.applied_at""",
            [(p, t, s, run_id, now) for p, t, s in rows],
        )

    def drop_tag_rows(self, pairs: list[tuple[str, str]]) -> None:
        self.conn.executemany("DELETE FROM tag_applied WHERE rel_path=? AND tag=?", pairs)

    def tag_rows(self, run_id: int | None = None, tag: str | None = None) -> list[sqlite3.Row]:
        sql, args = "SELECT rel_path, tag, score, run_id FROM tag_applied WHERE 1=1", []
        if run_id is not None:
            sql += " AND run_id=?"
            args.append(run_id)
        if tag is not None:
            sql += " AND tag=? COLLATE NOCASE"
            args.append(tag)
        return self.conn.execute(sql + " ORDER BY rel_path", args).fetchall()

    def tag_counts(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT tag, COUNT(*) AS n FROM tag_applied GROUP BY tag ORDER BY n DESC, tag").fetchall()

    def tag_run_list(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            """SELECT r.id, r.started_at, r.vocab, r.params,
                      (SELECT COUNT(*) FROM tag_applied a WHERE a.run_id=r.id) AS n
               FROM tag_runs r ORDER BY r.id DESC""").fetchall()

    def max_id(self) -> int:
        row = self.conn.execute("SELECT COALESCE(MAX(id), 0) m FROM images").fetchone()
        return int(row["m"])

    def close(self) -> None:
        try:
            self.conn.commit()
            self.conn.close()
        except sqlite3.Error:
            pass
