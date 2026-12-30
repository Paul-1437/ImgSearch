"""Reviewed, journaled publication of Spotlight keywords only."""
from contextlib import closing
import json
from pathlib import Path
import plistlib
import sqlite3
import subprocess
import sys
import unicodedata

from .finder_tags import MacXattr
from .metadata import digest, PREFIX, FIELDS
from .vision_review import items, read_run
from .search_terms import vocabulary

FIELD = PREFIX + FIELDS[0]
TABLES = """
CREATE TABLE IF NOT EXISTS keyword_plans(
 id INTEGER PRIMARY KEY, run INTEGER, root TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS keyword_changes(
 plan INTEGER, number INTEGER, relative TEXT, identity TEXT, sha TEXT,
 original BLOB, proposed BLOB, state TEXT, updated TEXT DEFAULT CURRENT_TIMESTAMP,
 PRIMARY KEY(plan,number));
"""


def normalize(value):
    return unicodedata.normalize("NFC", value.strip()).casefold()


def decode(raw):
    if raw is None:
        return []
    try:
        terms = plistlib.loads(raw)
    except Exception as exc:
        raise ValueError("Unreadable keyword attribute") from exc
    if not isinstance(terms, list) or not all(isinstance(s, str) for s in terms):
        raise ValueError("Unexpected keyword format")
    return terms


def spotlight(path):
    raw = subprocess.check_output(["mdls", "-plist", "-", "-name", "kMDItemKeywords",
                                   "-name", "kMDItemContentType", str(path)], timeout=8)
    info = plistlib.loads(raw)
    if not info.get("kMDItemContentType"):
        raise ValueError("Spotlight record unavailable")
    terms = info.get("kMDItemKeywords", [])
    if not isinstance(terms, list) or not all(isinstance(t, str) for t in terms):
        raise ValueError("Unknown Spotlight keywords")
    return terms


def check_visible(path, terms):
    known = {normalize(t) for t in terms}
    if any(normalize(t) not in known for t in spotlight(path)):
        raise ValueError("Additional Spotlight keywords require manual review")


def identify(root, row):
    path = root / row["relative"]
    if not path.is_relative_to(root) or path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("Unsafe source path")
    stat = path.stat()
    if stat.st_nlink != 1 or digest(path) != row["sha"]:
        raise ValueError("Linked or changed source")
    return path, f"{stat.st_dev}/{stat.st_ino}/{getattr(stat, 'st_birthtime', 0)}"


ERRORS = (OSError, ValueError, RuntimeError, subprocess.SubprocessError, plistlib.InvalidFileException)


def preview(db, attrs, run, selected=None, *, include_folders=False, include_related=False):
    record = read_run(db, run)
    root = Path(record["root"])
    parents = json.loads(record["settings"]).get("parents", [])
    if not root.is_absolute():
        raise ValueError("Invalid root")
    db.executescript(TABLES)
    changes = []
    skipped = []
    with db:
        plan = db.execute("INSERT INTO keyword_plans(run,root) VALUES(?,?)",
                          (run, str(root))).lastrowid
        for row in items(db, run):
            number = row["number"]
            if selected and number not in selected:
                continue
            try:
                if not row["observation"]:
                    raise ValueError("No observation")
                path, identity = identify(root, row)
                raw = attrs.get(str(path), FIELD)
                old = decode(raw)
                check_visible(path, old)
                seen = {normalize(t) for t in old}
                added = []
                groups = vocabulary(json.loads(row["observation"]), root, row["relative"], parents)
                sources = {"visual": groups["visual"], "folder": groups["folder"] if include_folders else [],
                           "related": groups["related"] if include_related else []}
                terms = [term for values in sources.values() for term in values]
                for term in terms:
                    if not isinstance(term, str) or not term.isprintable() or len(term) > 120:
                        raise ValueError("Review keyword text")
                    key = normalize(term)
                    if key and key not in seen:
                        added.append(term.strip())
                        seen.add(key)
                if not added:
                    raise ValueError("No new keywords")
                proposed = plistlib.dumps(old + added, fmt=plistlib.FMT_BINARY)
                if len(proposed) > 65536:
                    raise ValueError("Keyword attribute exceeds 64 KiB")
                db.execute("""INSERT INTO keyword_changes
                    (plan,number,relative,identity,sha,original,proposed,state)
                    VALUES(?,?,?,?,?,?,?,'ready')""",
                    (plan, number, row["relative"], identity, row["sha"], raw, proposed))
                changes.append(dict(number=number, path=str(path), existing=old, add=added, sources={
                    k: [t for t in values if t in added] for k, values in sources.items()}))
            except ERRORS as exc:
                skipped.append(dict(number=number, reason=str(exc)))
    return dict(root=str(root), plan=plan, changes=changes, skipped=skipped)


def mark(db, row, state):
    with db:
        db.execute("""UPDATE keyword_changes SET state=?,updated=CURRENT_TIMESTAMP
                       WHERE plan=? AND number=?""", (state, row["plan"], row["number"]))


def change(db, attrs, root, row, operation):
    path, identity = identify(root, row)
    if identity != row["identity"]:
        raise ValueError("File identity changed")
    name = str(path)
    current = attrs.get(name, FIELD)
    before, after, state = row["original"], row["proposed"], row["state"]
    if state in ("writing", "restoring"):
        if current not in (before, after):
            raise ValueError("Interrupted operation with conflicting metadata")
        state = ("applied" if current == after else
                 "undone" if state == "restoring" else "ready")
        mark(db, row, state)
    if current != (after if state == "applied" else before):
        raise ValueError("Keywords changed since preview or publication")
    if operation == "verify":
        return state
    undo = operation == "undo"
    if state != ("applied" if undo else "ready"):
        return state
    if not undo:
        check_visible(path, decode(before))
    target = before if undo else after
    mark(db, row, "restoring" if undo else "writing")
    if identify(root, row)[1] != identity or attrs.get(name, FIELD) != current:
        raise ValueError("File or metadata changed before write")
    if target is None:
        attrs.remove(name, FIELD)
    else:
        attrs.set(name, FIELD, target)
    if attrs.get(name, FIELD) != target or identify(root, row)[1] != identity:
        raise ValueError("Write verification failed")
    state = "undone" if undo else "applied"
    mark(db, row, state)
    return state


def execute(db, attrs, plan, operation):
    db.row_factory = sqlite3.Row
    record = db.execute("SELECT root FROM keyword_plans WHERE id=?", (plan,)).fetchone()
    if not record or operation not in ("apply", "undo", "verify"):
        raise ValueError("Unknown plan or operation")
    root = Path(record["root"])
    results, conflicts = [], []
    rows = db.execute("SELECT * FROM keyword_changes WHERE plan=? ORDER BY number", (plan,)).fetchall()
    for row in rows:
        try:
            state = change(db, attrs, root, row, operation)
            results.append(dict(number=row["number"], state=state))
        except ERRORS as exc:
            conflicts.append(dict(number=row["number"], reason=str(exc)))
    return dict(plan=plan, results=results, conflicts=conflicts)


def run(args):
    try:
        attrs = MacXattr()
        with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=rw", uri=True)) as db:
            if args.action == "preview":
                result = preview(db, attrs, args.run, args.only, include_folders=args.include_folders,
                                 include_related=args.include_related)
            else:
                result = execute(db, attrs, args.plan, args.action)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 2 if result.get("conflicts") or result.get("skipped") else 0
    except ERRORS + (sqlite3.Error,) as exc:
        print(f"Metadata error: {exc}", file=sys.stderr)
        return 1


def register(commands):
    from .vision_batch import DATABASE
    descriptions = {
        "preview": "Save a Spotlight keyword plan without changing photos.",
        "apply": "Write the planned keywords to photo metadata.",
        "verify": "Check file identity and keyword attributes. Spotlight search can lag.",
        "undo": "Restore the original keyword attributes from a saved plan.",
    }
    for name, description in descriptions.items():
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.set_defaults(fn=run, action=name)
        cmd.add_argument("--database", type=Path, default=DATABASE, help="SQLite file containing vision results and undo history")
        if name == "preview":
            cmd.add_argument("--run", type=int, required=True, help="recognition run ID from vision runs")
            cmd.add_argument("--include-folders", action="store_true", help="include folder labels")
            cmd.add_argument("--include-related", action="store_true", help="include loose search terms")
            cmd.add_argument("--only", type=int, nargs="+", help="selected review numbers")
        else:
            cmd.add_argument("--plan", type=int, required=True, help="plan ID returned by metadata preview")
            if name != "verify":
                cmd.add_argument("--yes", action="store_true", required=True, help="confirm the metadata changes")
