"""Preview and explicitly confirm removal of folder-scoped batch recognition."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys


def clear(database, folder, confirm=None):
    folder = folder.resolve(strict=True)
    if not folder.is_dir() or folder == folder.parent:
        raise ValueError("Choose a specific photo directory")
    database = database.resolve(strict=True)
    mode = "ro" if confirm is None else "rw"
    with closing(sqlite3.connect(database.as_uri() + "?mode=" + mode, uri=True)) as db, db:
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
        for run, number, relative, key in db.execute(
                "SELECT run,number,relative,cache_key FROM vision_items ORDER BY run,number"):
            path = roots[run] / relative
            if Path(relative).is_absolute() or ".." in path.parts:
                raise ValueError("Invalid stored path")
            if path.is_relative_to(folder):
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
        payload = [str(database), report, match.hexdigest(), sorted(orphaned)]
        token = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
        if confirm is None:
            return dict(report, preview=True, confirm=token if records else None)
        if not records or confirm != token:
            raise ValueError("Confirmation does not match. Preview again without --confirm.")
        db.executemany("DELETE FROM vision_items WHERE run=? AND number=?", records)
        db.executemany("DELETE FROM vision_results WHERE cache_key=?", [(k,) for k in orphaned])
        # Preserve run IDs, original selection counts, and all publication/undo records.
        db.executemany("""UPDATE vision_runs SET state=CASE WHEN EXISTS
            (SELECT 1 FROM vision_items WHERE run=vision_runs.id)
            THEN 'trimmed' ELSE 'cleared' END WHERE id=?""", [(r,) for r in runs])
        return dict(report, preview=False)


def run_clear(args):
    try:
        print(json.dumps(clear(args.database, args.folder, args.confirm), ensure_ascii=False))
        return 0
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Clear error: {exc}", file=sys.stderr)
        return 1
