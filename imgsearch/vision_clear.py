"""Preview and explicitly confirm removal of folder-scoped batch recognition."""
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys


def clear(database, folder, confirm=None, *, verified_only=False):
    folder = folder.resolve(strict=True)
    if not folder.is_dir() or folder == folder.parent:
        raise ValueError("Choose a specific photo directory")
    database = database.resolve(strict=True)
    mode = "ro" if confirm is None else "rw"
    with closing(sqlite3.connect(database.as_uri() + "?mode=" + mode, uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        # Recompute the preview under a write lock before accepting its confirmation.
        db.execute("BEGIN" if confirm is None else "BEGIN IMMEDIATE")
        roots = {}
        for run, root, state in db.execute("SELECT id,root,state FROM vision_runs"):
            root = Path(root)
            if state == "running" and (root.is_relative_to(folder) or folder.is_relative_to(root)):
                raise ValueError("Overlapping run is marked running. Stop indexing before clearing.")
            roots[run] = root

        match = hashlib.sha256()
        records, paths, keys, retained = [], set(), set(), set()
        counts = Counter()
        checked = {}
        if verified_only:
            from .finder_tags import MacXattr
            from .photo_audit import audit, stamp
            attrs = MacXattr()
        query = """SELECT i.*, v.settings, r.sha, r.observation, r.seconds, r.attempts
                   FROM vision_items i JOIN vision_runs v ON i.run=v.id
                   LEFT JOIN vision_results r ON r.cache_key=i.cache_key ORDER BY i.run,i.number"""
        for row in db.execute(query):
            run, number, relative, key = (row[k] for k in ("run", "number", "relative", "cache_key"))
            path = roots[run] / relative
            if Path(relative).is_absolute() or ".." in path.parts:
                raise ValueError("Invalid stored path")
            if path.is_relative_to(folder):
                if verified_only:
                    state, proof = audit(attrs, path, row) if row["observation"] else ("failed", None)
                    counts[state] += 1
                    if state != "verified":
                        if key:
                            retained.add(key)
                        continue
                    match.update(json.dumps(proof).encode())
                    checked[path] = proof[0]
                match.update(json.dumps([run, number, str(path), key]).encode())
                records.append((run, number))
                paths.add(path)
                if key:
                    keys.add(key)
            elif key:
                retained.add(key)

        orphaned = keys - retained
        runs = sorted({run for run, _ in records})
        report = dict(folder=str(folder), runs=runs, photos=len(paths), records=len(records),
                      cache_entries_to_remove=len(orphaned), shared_entries_kept=len(keys & retained))
        if verified_only:
            report.update(verified_only=True, states=dict(counts))
        payload = [str(database), report, match.hexdigest(), sorted(orphaned)]
        token = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
        if confirm is None:
            return dict(report, preview=True, confirm=token if records else None)
        if not records or confirm != token:
            raise ValueError("Confirmation does not match. Preview again without --confirm.")
        # A drive may disconnect or an early file may change during a long pass.
        if verified_only and any(path.resolve(strict=True) != path or stamp(path) != before
                                 for path, before in checked.items()):
            raise ValueError("Library changed during verification. Preview again.")
        db.executemany("DELETE FROM vision_items WHERE run=? AND number=?", records)
        db.executemany("DELETE FROM vision_results WHERE cache_key=?", [(k,) for k in orphaned])
        # Preserve run IDs, original selection counts, and all publication/undo records.
        db.executemany("""UPDATE vision_runs SET state=CASE WHEN EXISTS
            (SELECT 1 FROM vision_items WHERE run=vision_runs.id)
            THEN 'trimmed' ELSE 'cleared' END WHERE id=?""", [(r,) for r in runs])
        return dict(report, preview=False)


def run_clear(args):
    try:
        report = clear(args.database, args.folder, args.confirm, verified_only=args.operation == "cache")
        print(json.dumps(report, ensure_ascii=False), flush=True)
        if report["preview"]:
            print("Success! Preview only. No cache entries were deleted.", file=sys.stderr)
        else:
            count = report["cache_entries_to_remove"]
            noun = "entry" if count == 1 else "entries"
            print(f"Success! Cache cleanup complete. Removed {count} cache {noun}.", file=sys.stderr)
        return 0
    except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
        print(f"Cache error: {exc}", file=sys.stderr)
        return 1
