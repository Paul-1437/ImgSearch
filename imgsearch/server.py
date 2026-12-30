"""Local HTTP API (127.0.0.1 only) consumed by the SwiftUI app — or by curl while developing."""

from __future__ import annotations

import mimetypes
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Callable

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__, config
from .db import IndexDB, ModelMismatch
from .embedder import Embedder
from .indexer import Indexer, IndexingError, thumb_path
from .search import Filters, SearchIndex


class Backend:
    """All mutable server state. Framework-free so it can be tested directly."""

    def __init__(self, embedder_factory: Callable[[], Embedder], cache_dir: Path | None = None):
        self.embedder_factory = embedder_factory
        self.cache_dir = Path(cache_dir) if cache_dir else config.default_cache_dir()
        self.embedder: Embedder | None = None
        self.embedder_state = "loading"          # loading | ready | error
        self.embedder_error: str | None = None
        self.indexer: Indexer | None = None
        self.search = SearchIndex()
        self.db: IndexDB | None = None           # read connection for the open library
        self.db_lock = threading.RLock()
        self.root: Path | None = None
        self._job: threading.Thread | None = None

    # ------------------------------------------------------------------ embedder
    def load_embedder(self) -> None:
        """Blocking. Failures are recorded (not raised) so the UI can show the exact reason."""
        try:
            self.embedder = self.embedder_factory()
            self.indexer = Indexer(self.embedder, self.cache_dir)
            self.embedder_state = "ready"
        except Exception as e:
            self.embedder_state, self.embedder_error = "error", f"{type(e).__name__}: {e}"

    def load_embedder_async(self) -> None:
        threading.Thread(target=self.load_embedder, daemon=True, name="embedder-load").start()

    def require_ready(self) -> Embedder:
        if self.embedder_state == "ready" and self.embedder is not None:
            return self.embedder
        if self.embedder_state == "loading":
            raise HTTPException(503, "Model is still loading")
        raise HTTPException(503, f"Model failed to load: {self.embedder_error}")

    # ------------------------------------------------------------------ library
    def indexing_active(self) -> bool:
        return self._job is not None and self._job.is_alive()

    def open_library(self, path: str, force_model: bool = False) -> None:
        emb = self.require_ready()
        root = Path(path).expanduser()
        if not root.is_dir():
            raise HTTPException(404, f"Folder not found: {root} (is the drive mounted?)")
        if self.indexing_active():
            raise HTTPException(409, "Indexing is running; cancel it before switching folders")
        try:
            db = IndexDB(root, model_name=emb.name, pretrained=emb.pretrained, dim=emb.dim,
                         force_model=force_model)
        except ModelMismatch as e:
            raise HTTPException(409, str(e))
        except OSError as e:
            raise HTTPException(400, f"Cannot create/open the index in {root}: {e}")
        with self.db_lock:
            if self.db:
                self.db.close()
            self.db, self.root = db, root.resolve()
            self.search.load(db)

    def start_index(self, path: str, reset: bool = False) -> None:
        self.require_ready()
        if self.indexing_active():
            raise HTTPException(409, "Indexing is already running")
        self.open_library(path, force_model=reset)
        assert self.indexer is not None and self.root is not None
        self._job = threading.Thread(target=self._index_job, args=(self.root, reset), daemon=True, name="indexer")
        self._job.start()

    def _index_job(self, root: Path, reset: bool) -> None:
        assert self.indexer is not None
        runner = threading.Thread(target=self._run_indexer, args=(root, reset), daemon=True)
        runner.start()
        while runner.is_alive():
            runner.join(timeout=3.0)
            # Let search see new images while indexing. Only once the indexer is past its
            # reset/plan step, otherwise we could pick up rows that are about to be deleted.
            if self.indexer.progress.phase == "indexing":
                with self.db_lock:
                    if self.db:
                        self.search.append_new(self.db)
        with self.db_lock:
            if self.db:
                self.search.load(self.db)          # final full reload picks up moves/deletes

    def _run_indexer(self, root: Path, reset: bool) -> None:
        assert self.indexer is not None
        try:
            if reset:
                self.search.clear()
            self.indexer.run(root, reset=reset)
        except Exception:
            pass                                   # surfaced via indexer.progress (phase="error")

    def cancel_index(self) -> None:
        if self.indexer:
            self.indexer.cancel()

    # ------------------------------------------------------------------ file access
    def abs_path(self, rel_path: str) -> Path:
        """Join and validate. The index file lives on a removable drive, so treat it as untrusted."""
        assert self.root is not None
        if os.path.isabs(rel_path):
            raise HTTPException(400, "Bad path in index")
        full = os.path.normpath(os.path.join(self.root, rel_path))
        if not full.startswith(str(self.root) + os.sep):
            raise HTTPException(400, "Bad path in index")
        if os.path.splitext(full)[1].lower() not in config.IMAGE_EXTS:
            raise HTTPException(400, "Not an image file")
        return Path(full)

    def status(self) -> dict:
        # A job may finish while counts are read. Only report inactive if it
        # had already finished before taking the library snapshot.
        active = self.indexing_active()
        lib = None
        if self.db is not None and self.root is not None:
            with self.db_lock:
                lib = {"root": str(self.root), "images": self.db.count(), "unreadable": self.db.error_count(),
                       "loaded_for_search": len(self.search), "library_id": self.db.library_id}
        emb: dict = {"state": self.embedder_state}
        if self.embedder_state == "error":
            emb["error"] = self.embedder_error
        elif self.embedder_state == "ready" and self.embedder is not None:
            emb["diagnostics"] = self.embedder.diagnostics()
        return {
            "version": __version__, "embedder": emb, "library": lib,
            "indexing": self.indexer.progress.public() if self.indexer else None,
            "indexing_active": active,
        }


# ---------------------------------------------------------------------- HTTP layer
class IndexRequest(BaseModel):
    path: str
    reset: bool = False


class OpenRequest(BaseModel):
    path: str


class SearchRequest(BaseModel):
    query: str | None = None
    like_id: int | None = None
    k: int = Field(60, ge=1, le=500)
    date_from: str | None = None
    date_to: str | None = None
    camera: str | None = None
    folder: str | None = None
    per_folder_cap: int | None = Field(None, ge=1, le=100)


def create_app(backend: Backend, token: str | None = None) -> FastAPI:
    app = FastAPI(title="imgsearch", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])
    expected = token or secrets.token_urlsafe(24)
    app.state.token = expected

    def check(value: str | None) -> None:
        if not value or not secrets.compare_digest(value, expected):
            raise HTTPException(401, "Missing or invalid token")

    def auth_header(request: Request) -> None:
        check(request.headers.get("x-token"))

    def auth_header_or_query(request: Request) -> None:
        # Image URLs are handed to UI components that can't set headers, so GETs of files allow ?token=
        check(request.headers.get("x-token") or request.query_params.get("token"))

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    @app.get("/status", dependencies=[Depends(auth_header)])
    def status() -> dict:
        return backend.status()

    @app.post("/library/open", dependencies=[Depends(auth_header)])
    def open_library(req: OpenRequest) -> dict:
        backend.open_library(req.path)
        return backend.status()

    @app.post("/index", status_code=202, dependencies=[Depends(auth_header)])
    def index(req: IndexRequest) -> dict:
        backend.start_index(req.path, req.reset)
        return {"started": True}

    @app.post("/index/cancel", dependencies=[Depends(auth_header)])
    def cancel() -> dict:
        backend.cancel_index()
        return {"cancelling": backend.indexing_active()}

    @app.post("/search", dependencies=[Depends(auth_header)])
    def search(req: SearchRequest) -> dict:
        emb = backend.require_ready()
        if backend.root is None:
            raise HTTPException(409, "No folder is open")
        if (req.query is None) == (req.like_id is None):
            raise HTTPException(422, "Provide exactly one of 'query' or 'like_id'")
        t0 = time.perf_counter()
        if req.query is not None:
            text = req.query.strip()
            if not text:
                raise HTTPException(422, "Empty query")
            vec = emb.encode_text([text])[0]
            exclude = None
        else:
            vec = backend.search.vector_for(req.like_id)  # type: ignore[arg-type]
            if vec is None:
                raise HTTPException(404, "Unknown image id")
            exclude = req.like_id
        filters = Filters(req.date_from, req.date_to, req.camera, req.folder)
        hits = backend.search.search_vector(vec, req.k, filters, req.per_folder_cap, exclude)
        return {
            "hits": [h.to_dict() for h in hits],
            "took_ms": round((time.perf_counter() - t0) * 1000, 1),
            "searched": len(backend.search),
        }

    @app.get("/thumb/{image_id}", dependencies=[Depends(auth_header_or_query)])
    def thumb(image_id: int) -> FileResponse:
        if backend.db is None:
            raise HTTPException(409, "No folder is open")
        path = thumb_path(backend.cache_dir, backend.db.library_id, image_id)
        if not path.is_file():
            raise HTTPException(404, "No thumbnail")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/image/{image_id}", dependencies=[Depends(auth_header_or_query)])
    def image(image_id: int) -> FileResponse:
        row = _row(image_id)
        full = backend.abs_path(row["rel_path"])
        if not full.is_file():
            raise HTTPException(404, "File is missing (drive unmounted or file moved)")
        return FileResponse(full, media_type=mimetypes.guess_type(str(full))[0] or "application/octet-stream")

    @app.get("/info/{image_id}", dependencies=[Depends(auth_header)])
    def info(image_id: int) -> dict:
        row = _row(image_id)
        full = backend.abs_path(row["rel_path"])
        return {**dict(row), "abs_path": str(full), "exists": full.is_file()}

    @app.get("/errors", dependencies=[Depends(auth_header)])
    def errors(limit: int = 200) -> dict:
        if backend.db is None:
            raise HTTPException(409, "No folder is open")
        with backend.db_lock:
            return {"errors": backend.db.errors(min(limit, 1000))}

    def _row(image_id: int):
        if backend.db is None:
            raise HTTPException(409, "No folder is open")
        with backend.db_lock:
            row = backend.db.get_image(image_id)
        if row is None:
            raise HTTPException(404, "Unknown image id")
        return row

    return app
