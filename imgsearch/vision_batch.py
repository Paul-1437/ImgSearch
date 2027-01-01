"""Resumable, read-only vision passes. One committed result per file."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time


from . import config, photo_record, vision
from .metadata import digest
from .scanner import is_image_name

DATABASE = config.DATA / "vision.sqlite3"
SCHEMA = """
CREATE TABLE IF NOT EXISTS vision_runs(
 id INTEGER PRIMARY KEY, root TEXT NOT NULL, settings TEXT NOT NULL,
 started TEXT DEFAULT CURRENT_TIMESTAMP, total INTEGER, state TEXT);
CREATE TABLE IF NOT EXISTS vision_results(
 cache_key TEXT PRIMARY KEY, sha TEXT NOT NULL, observation TEXT NOT NULL,
 seconds REAL, attempts INTEGER);
CREATE TABLE IF NOT EXISTS vision_items(
 run INTEGER, number INTEGER, relative TEXT, state TEXT, cache_key TEXT, error TEXT,
 PRIMARY KEY(run, number));
"""


def discover(root, limit):
    if not root.is_dir() or (limit is not None and limit < 1):
        raise ValueError("Choose an existing directory and a positive limit")
    def failed(exc):
        raise exc

    paths = []
    for current, dirs, names in os.walk(root, onerror=failed):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".")
                         and d not in config.SKIP_DIR_NAMES
                         and not d.lower().endswith(config.SKIP_DIR_SUFFIXES)
                         and not (Path(current) / d).is_symlink())
        for name in sorted(names):
            path = Path(current) / name
            if (not name.startswith(".") and is_image_name(name)
                    and not path.is_symlink() and path.is_file()):
                paths.append(path.relative_to(root))
                if len(paths) == limit:
                    return paths
    if not paths:
        raise ValueError("No supported images found")
    return paths


@contextmanager
def awake(enabled):
    process = None
    if enabled and sys.platform == "darwin":
        process = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    try:
        yield
    finally:
        if process is not None:
            process.terminate()
            process.wait()


def settings(args):
    compact = getattr(args, "compact", False)
    prompt = vision.COMPACT_PROMPT if compact else vision.PROMPT
    return json.dumps(dict(model=args.model, endpoint=vision.endpoint(args.url),
                           reasoning=args.reasoning, revision=args.revision,
                           prompt=hashlib.sha256(prompt.encode()).hexdigest(),
                           pipeline="jpeg640-q90-320/schema1" if compact else "jpeg1280-q90-v1/schema1"), sort_keys=True)


def fingerprint(root, relative, profile):
    path = root / relative
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("Path replaced or linked")
    sha = digest(path)
    key = hashlib.sha256((profile + sha).encode()).hexdigest()
    return sha, key


def request_with_retry(request, parallel=False):
    import httpx
    for retry in range(3):
        try:
            return request()
        except (httpx.RequestError, httpx.HTTPStatusError, vision.ServerReplyError, vision.InvalidReply) as exc:
            memory = False
            if isinstance(exc, httpx.HTTPStatusError):
                code = exc.response.status_code
                memory = vision.memory_rejection(exc.response)
                if code < 500 and code not in (408, 429) and not memory:
                    raise
                reason = f"HTTP {code}"
            elif isinstance(exc, vision.ServerReplyError):
                memory = exc.memory
                reason = str(exc)
            elif isinstance(exc, vision.InvalidReply):
                reason = str(exc)
            else:
                reason = type(exc).__name__
            if memory and parallel:
                # Drain all active work before trying the rejected request alone.
                return None
            if retry == 2:
                raise
            if memory:
                reason = "oMLX memory limit reached"
            delay = (25, 60)[retry] if memory else (5, 20)[retry]
            print(f"{reason}. Retrying in {delay}s.", file=sys.stderr, flush=True)
            time.sleep(delay)


def recognize(client, args, path, sha, parallel):
    def analyze():
        return vision.analyze(client, args.model, path, reasoning=args.reasoning,
                              expected_sha=sha, compact=getattr(args, "compact", False))

    result = request_with_retry(analyze, parallel)
    if result is None:
        return None
    if path.resolve(strict=True) != path or digest(path) != sha:
        raise ValueError("Source changed during analysis")
    return result


def save_result(db, key, sha, result):
    # The caller commits this together with the matching vision_items row.
    obs = result["observation"]
    values = (sha, json.dumps(obs), result["seconds"], result["attempts"])
    if db.execute("INSERT OR IGNORE INTO vision_results VALUES(?,?,?,?,?)",
                  (key, *values)).rowcount:
        return key
    # Inference is not deterministic. Preserve earlier snapshots when two
    # files with identical bytes carry different valid observations.
    old = db.execute("SELECT sha,observation,seconds,attempts FROM vision_results WHERE cache_key=?",
                     (key,)).fetchone()
    if old[0] == sha and tuple(old[2:]) == values[2:]:
        try:
            if json.loads(old[1]) == obs:
                return key
        except (ValueError, TypeError, RecursionError):
            pass  # A malformed cache entry must not block a valid photo record.
    variant = key + ":" + hashlib.sha256(photo_record.encode([obs, *values[2:]])).hexdigest()
    db.execute("INSERT OR IGNORE INTO vision_results VALUES(?,?,?,?,?)", (variant, *values))
    return variant


class RecognitionClock:
    """Count overlapping requests once, excluding cache-only stretches."""

    def __init__(self):
        self.total = 0.0
        self.started = None

    def start(self):
        self.started = time.monotonic()

    def seconds(self):
        if self.started is None:
            return self.total
        return self.total + (time.monotonic() - self.started)

    def stop(self):
        self.total = self.seconds()
        self.started = None


def jobs(db, client, args, root, paths, profile, workers, clock, connect=None):
    """Workers share the HTTP pool. Only the coordinator reads and writes SQLite."""
    import httpx
    from . import decode
    decode.init_worker()
    attrs = photo_record.reader()
    offline = getattr(args, "offline", False)
    backlog = iter(enumerate(paths, 1))
    active = {}
    by_key = {}
    retry = []
    exhausted = False
    outage = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while active or retry or not exhausted:
            while outage is None and len(active) < workers and (retry or not exhausted):
                if retry:
                    group = retry.pop()
                    number, relative = group[0]
                else:
                    job = next(backlog, None)
                    if job is None:
                        exhausted = True
                        break
                    number, relative = job
                    group = [job]
                try:
                    sha, key = fingerprint(root, relative, profile)
                    # Check this particular file even when identical image bytes
                    # are already cached or being processed by another worker.
                    problem = None
                    try:
                        saved = photo_record.recover(attrs, root / relative, sha, key, args.model)
                    except (ValueError, OSError, RuntimeError) as exc:
                        problem = exc
                        saved = None
                    if saved is not None:
                        if fingerprint(root, relative, profile) != (sha, key):
                            raise ValueError("Source changed during recognition recovery")
                        key = save_result(db, key, sha, saved)
                        yield number, relative, "restored", key, None
                        continue
                    if key in by_key:
                        by_key[key].extend(group)
                        continue
                    cached = db.execute("""SELECT cache_key FROM vision_results
                        WHERE sha=? AND (cache_key=? OR cache_key GLOB ?)
                        ORDER BY cache_key LIMIT 1""", (sha, key, key + ":*")).fetchone()
                    if cached:
                        yield number, relative, "cached", cached[0], None
                        continue
                    if offline:
                        if problem:
                            raise problem
                        raise ValueError("Offline cache miss: no matching SQLite result or photo record")
                except (ValueError, OSError, RuntimeError) as exc:
                    yield number, relative, "failed", None, exc
                    continue
                # Contact the server only on the first cache miss, on the coordinator.
                if connect is not None:
                    client = request_with_retry(connect)
                    connect = None
                if not active:
                    clock.start()
                future = pool.submit(recognize, client, args, root / relative, sha, workers > 1)
                active[future] = sha, key
                by_key[key] = group
            if not active:
                continue
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            if len(done) == len(active):
                clock.stop()
            for future in done:
                sha, key = active.pop(future)
                group = by_key.pop(key)
                try:
                    result = future.result()
                except (httpx.HTTPError, vision.ServerReplyError) as exc:
                    # Stop scheduling, but commit successful siblings before pausing.
                    outage = exc
                    continue
                except (ValueError, OSError, RuntimeError, SyntaxError) as exc:
                    for number, relative in group:
                        yield number, relative, "failed", None, exc
                    continue
                if result is None:
                    workers = 1
                    retry.extend([[job] for job in group])
                    print("Memory limit reached. Continuing one image at a time.", file=sys.stderr)
                    continue
                key = save_result(db, key, sha, result)
                number, relative = group[0]
                yield number, relative, "ok", key, None
                # Recheck pending duplicates before reusing the committed observation.
                retry.extend([[job] for job in group[1:]])
            if outage is not None and not active:
                raise outage


def index(client, args, *, connect=None):
    root = args.folder.resolve(strict=True)
    paths = discover(root, args.limit)
    profile = settings(args)
    workers = getattr(args, "concurrency", 1)
    if not 1 <= workers <= 8:
        raise ValueError("Concurrency must be between 1 and 8")
    context_root = (getattr(args, "context_root", None) or root).resolve(strict=True)
    if not root.is_relative_to(context_root):
        raise ValueError("--context-root must contain the indexed folder")
    parents = [context_root.name, *root.relative_to(context_root).parts][:-1]
    run_settings = json.dumps(dict(json.loads(profile), parents=parents, concurrency=workers))
    args.database.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.database, timeout=30)) as db, awake(not args.allow_sleep):
        db.executescript(SCHEMA)
        with db:
            run = db.execute("INSERT INTO vision_runs(root,settings,total,state) VALUES(?,?,?,?)",
                             (str(root), run_settings, len(paths), "running")).lastrowid
        print(f"Vision run {run} • {len(paths)} photos", file=sys.stderr, flush=True)
        counts = {"ok": 0, "cached": 0, "restored": 0, "failed": 0}
        started = time.monotonic()
        state = "paused"
        try:
            clock = RecognitionClock()
            work = jobs(db, client, args, root, paths, profile, workers, clock, connect)
            for completed, (number, relative, status, key, exc) in enumerate(work, 1):
                error = None
                if exc is not None:
                    if not root.is_dir():
                        raise RuntimeError("Library unavailable. Reconnect and rerun.") from exc
                    error = f"{type(exc).__name__}: {str(exc)[:240]}"
                with db:
                    db.execute("INSERT INTO vision_items VALUES(?,?,?,?,?,?)",
                               (run, number, str(relative), status, key, error))
                counts[status] += 1
                elapsed = max(.001, time.monotonic() - started)
                rate = counts["ok"] * 60 / max(.001, clock.seconds())
                remaining = len(paths) - completed
                eta = "0.0 min" if not remaining else "--"
                if rate and remaining:
                    eta = f"{remaining / rate:.1f} min"
                print(f"[{completed}/{len(paths)}] {status}  {rate:.2f} new/min  ETA {eta}  {relative}",
                      file=sys.stderr, flush=True)
            state = "partial" if counts["failed"] else "complete"
        finally:
            with db:
                db.execute("UPDATE vision_runs SET state=? WHERE id=?", (state, run))
        return {"run": run, "state": state, "database": str(args.database), **counts,
                "seconds": round(elapsed, 2)}
