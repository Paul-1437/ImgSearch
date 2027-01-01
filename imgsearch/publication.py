"""Reviewed, journaled publication of Spotlight metadata."""
from contextlib import closing
import json
from pathlib import Path
import plistlib
import sqlite3
import subprocess
import sys
import unicodedata
from uuid import uuid4

from . import manifest, photo_record
from .finder_tags import MacXattr
from .metadata import digest, PREFIX, FIELDS
from .vision_review import items, read_run
from .search_terms import vocabulary

FIELD = PREFIX + FIELDS[0]
DESCRIPTION = PREFIX + FIELDS[1]
RECORD = photo_record.RECORD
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


def spotlight_info(path):
    raw = subprocess.check_output(["mdls", "-plist", "-", "-name", "kMDItemKeywords",
                                   "-name", "kMDItemDescription", "-name", "kMDItemContentType", str(path)], timeout=8)
    info = plistlib.loads(raw)
    if not info.get("kMDItemContentType"):
        raise ValueError("Spotlight record unavailable")
    return info


def spotlight(path):
    info = spotlight_info(path)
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
    if (Path(row["relative"]).is_absolute() or not path.is_relative_to(root)
            or path.resolve(strict=True) != path or not path.is_file()):
        raise ValueError("Unsafe source path")
    stat = path.stat()
    if stat.st_nlink != 1 or digest(path) != row["sha"]:
        raise ValueError("Linked or changed source")
    return path, f"{stat.st_dev}/{stat.st_ino}/{getattr(stat, 'st_birthtime', 0)}"


ERRORS = (OSError, ValueError, RuntimeError, subprocess.SubprocessError, plistlib.InvalidFileException)


def require_empty_description(path):
    if spotlight_info(path).get(FIELDS[1]):
        raise ValueError("Spotlight already has a description")


def inspect_photo(attrs, path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Choose a regular photo file")
    name = str(path)
    keywords = decode(attrs.get(name, FIELD))
    caption = attrs.get(name, DESCRIPTION)
    description = plistlib.loads(caption) if caption is not None else None
    if caption is not None and not isinstance(description, str):
        raise ValueError("Unexpected description format")
    raw = attrs.get(name, RECORD)
    record = photo_record.parse(raw) if raw is not None else None
    return dict(keywords=keywords, description=description, recognition=record,
                image_matches=digest(path) == record.get("sha256") if record else None)


def preview(db, attrs, run, selected=None, *, include_folders=False, include_related=False,
            with_description=False, with_record=True, refresh_record=False, journal=None,
            automatic=False, dry_run=False):
    if (automatic or dry_run) and journal is None:
        raise ValueError("A standalone journal path is required")
    unchanged = []
    record = read_run(db, run)
    root = Path(record["root"])
    settings = json.loads(record["settings"])
    parents = settings.get("parents", [])
    if not root.is_absolute():
        raise ValueError("Invalid root")
    planned = []
    if journal is None:
        db.executescript(TABLES)
        columns = {r["name"] for r in db.execute("PRAGMA table_info(keyword_changes)")}
        for column in ("description", "recognition", "prior_record"):
            if column not in columns:
                db.execute(f"ALTER TABLE keyword_changes ADD COLUMN {column} BLOB")
    changes = []
    skipped = []
    with db:
        plan = str(journal) if journal else db.execute(
            "INSERT INTO keyword_plans(run,root) VALUES(?,?)", (run, str(root))).lastrowid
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
                obs = json.loads(row["observation"])
                groups = vocabulary(obs, root, row["relative"], parents)
                sources = {"visual": groups["visual"], "folder": groups["folder"] if include_folders else [],
                           "related": groups["related"] if include_related else []}
                terms = [term for values in sources.values() for term in values]
                if automatic and not any(t.strip() for t in terms):
                    raise ValueError("No searchable visual keywords")
                for term in terms:
                    if not isinstance(term, str) or not term.isprintable() or len(term) > 120:
                        raise ValueError("Review keyword text")
                    key = normalize(term)
                    if key and key not in seen:
                        added.append(term.strip())
                        seen.add(key)
                caption = recognition = prior_record = None
                if with_description:
                    if attrs.get(str(path), DESCRIPTION) is not None:
                        raise ValueError("Existing description requires review")
                    require_empty_description(path)
                    caption = "\n".join([obs["caption"], obs["caption_zh"]])
                if with_record:
                    if not settings.get("model"):
                        raise ValueError("Missing recognition model")
                    prior_record = attrs.get(str(path), RECORD)
                    owned = []
                    if refresh_record or (automatic and prior_record is not None):
                        if prior_record is None:
                            raise ValueError("No existing recognition record")
                        saved = photo_record.parse(prior_record)
                        owned = saved.get("added_keywords", [])
                        if (saved.get("version") != 2 or not set(owned).issubset(old)
                                or saved != photo_record.build(row, settings["model"], owned)):
                            raise ValueError("Recognition record or previously published terms changed")
                        if not added:
                            if automatic:
                                unchanged.append(dict(number=number, path=str(path), terms=terms))
                                continue
                            raise ValueError("No new keywords")
                    elif prior_record is not None:
                        raise ValueError("Existing recognition record requires review")
                    recognition = photo_record.build(row, settings["model"], owned + added)
                if not (added or caption or recognition):
                    raise ValueError("No new keywords")
                proposed = plistlib.dumps(old + added, fmt=plistlib.FMT_BINARY) if added else raw
                description = plistlib.dumps(caption, fmt=plistlib.FMT_BINARY) if caption else None
                provenance = photo_record.encode(recognition) if recognition else None
                if any(value and len(value) > 65536 for value in (proposed, description, provenance, prior_record)):
                    raise ValueError("Attribute exceeds 64 KiB")
                planned.append(dict(plan=plan, number=number, relative=row["relative"], identity=identity,
                                    sha=row["sha"], original=raw, proposed=proposed, state="ready",
                                    description=description, recognition=provenance, prior_record=prior_record))
                changes.append(dict(number=number, path=str(path), existing=old, add=added,
                                    description=caption, recognition=recognition, sources={
                    k: [t for t in values if t in added] for k, values in sources.items()}))
                if automatic:
                    changes[-1]["terms"] = terms
            except ERRORS as exc:
                skipped.append(dict(number=number, reason=str(exc)))
        if journal and not dry_run and (planned or not automatic):
            manifest.create(journal, root, planned)
        elif journal is None:
            db.executemany("""INSERT INTO keyword_changes
                (plan,number,relative,identity,sha,original,proposed,state,description,recognition,prior_record)
                VALUES(:plan,:number,:relative,:identity,:sha,:original,:proposed,:state,:description,
                       :recognition,:prior_record)""", planned)
    result = dict(root=str(root), plan=plan, changes=changes, skipped=skipped)
    if automatic:
        result["unchanged"] = unchanged
    return result


def mark(db, row, state):
    if isinstance(db, Path):
        return manifest.mark(db, row, state)
    with db:
        db.execute("""UPDATE keyword_changes SET state=?,updated=CURRENT_TIMESTAMP
                       WHERE plan=? AND number=?""", (state, row["plan"], row["number"]))


def change(db, attrs, root, row, operation):
    path, identity = identify(root, row)
    if identity != row["identity"]:
        raise ValueError("File identity changed")
    name = str(path)
    before = {FIELD: row["original"]}
    after = {FIELD: row["proposed"]}
    # Older plans only journaled keywords. Only a refresh can replace a saved record.
    for column, field in (("description", DESCRIPTION), ("recognition", RECORD)):
        if column in row.keys() and row[column] is not None:
            before[field] = row["prior_record"] if field == RECORD and "prior_record" in row.keys() else None
            after[field] = row[column]

    def read():
        return {field: attrs.get(name, field) for field in before}

    current = read()
    state = row["state"]
    if state in ("writing", "restoring"):
        if any(current[k] not in (before[k], after[k]) for k in before):
            raise ValueError("Interrupted operation with conflicting metadata")
        if current == after or current == before:
            state = ("applied" if current == after else
                     "undone" if state == "restoring" else "ready")
            mark(db, row, state)
        elif operation == "verify":
            raise ValueError(f"Partial metadata change ({state}). Repeat apply or undo")
    elif current != (after if state == "applied" else before):
        raise ValueError("Metadata changed since preview or publication")
    if operation == "verify":
        return state
    undo = operation == "undo"
    if state not in ("writing", "restoring", "applied" if undo else "ready"):
        return state
    if not undo:
        check_visible(path, decode(current[FIELD]))
        if DESCRIPTION in current and current[DESCRIPTION] is None:
            require_empty_description(path)
    target = before if undo else after
    mark(db, row, "restoring" if undo else "writing")
    for field, value in target.items():
        if current[field] == value:
            continue
        if identify(root, row)[1] != identity or read() != current:
            raise ValueError("File or metadata changed before write")
        if value is None:
            attrs.remove(name, field)
        else:
            attrs.set(name, field, value)
        current[field] = value
    if read() != target or identify(root, row)[1] != identity:
        raise ValueError("Write verification failed")
    state = "undone" if undo else "applied"
    mark(db, row, state)
    return state


def legacy_rows(db, plan):
    db.row_factory = sqlite3.Row
    record = db.execute("SELECT root FROM keyword_plans WHERE id=?", (plan,)).fetchone()
    if not record:
        raise ValueError("Unknown plan")
    root = Path(record["root"])
    rows = db.execute("SELECT * FROM keyword_changes WHERE plan=? ORDER BY number", (plan,)).fetchall()
    return root, rows


def execute(db, attrs, plan, operation):
    if operation not in ("apply", "undo", "verify"):
        raise ValueError("Unknown operation")
    if isinstance(plan, Path):
        with manifest.locked(plan) as (root, rows):
            return process(plan, attrs, str(plan), operation, root, rows)
    return process(db, attrs, plan, operation, *legacy_rows(db, plan))


def process(db, attrs, plan, operation, root, rows):
    results, conflicts = [], []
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
        if args.action == "inspect":
            print(json.dumps(inspect_photo(attrs, args.photo), indent=2, ensure_ascii=False))
            return 0
        if args.action in ("preview", "export"):
            folder = args.manifest
            if folder is None:
                folder = args.database.resolve().with_name("publication-" + uuid4().hex)
            folder = folder.absolute()
            with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("BEGIN")
                if args.action == "export":
                    root, rows = legacy_rows(db, args.plan)
                    manifest.create(folder, root, [dict(r) for r in rows])
                    result = dict(plan=str(folder), records=len(rows))
                else:
                    result = preview(db, attrs, args.run, args.only, include_folders=args.include_folders,
                                     include_related=args.include_related, journal=folder,
                                     with_description=args.with_description, with_record=args.with_record,
                                     refresh_record=args.refresh_record)
        elif args.plan.isdecimal():
            with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=rw", uri=True)) as db:
                result = execute(db, attrs, int(args.plan), args.action)
        else:
            result = execute(None, attrs, Path(args.plan), args.action)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 2 if result.get("conflicts") or result.get("skipped") else 0
    except ERRORS + (sqlite3.Error,) as exc:
        print(f"Metadata error: {exc}", file=sys.stderr)
        return 1


def register(commands):
    from .photo_audit import register as register_scan
    from .vision_batch import DATABASE
    register_scan(commands)
    inspect = commands.add_parser("inspect", help="Read photo attributes without SQLite or a model.")
    inspect.set_defaults(fn=run, action="inspect")
    inspect.add_argument("photo", type=Path)
    descriptions = {
        "export": "Copy a legacy numeric plan into a new standalone undo directory.",
        "preview": "Plan Spotlight keywords and recognition records without changing photos.",
        "apply": "Write the planned attributes to photo metadata.",
        "verify": "Check file identity and planned attributes. Spotlight search can lag.",
        "undo": "Restore the original attributes from a saved plan.",
    }
    for name, description in descriptions.items():
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.set_defaults(fn=run, action=name)
        cmd.add_argument("--database", type=Path, default=DATABASE, help="vision cache or legacy numeric plan database")
        if name in ("preview", "export"):
            cmd.add_argument("--manifest", type=Path, help="new private undo directory (default beside cache)")
        if name == "export":
            cmd.add_argument("--plan", type=int, required=True, help="legacy numeric plan ID")
        elif name == "preview":
            cmd.add_argument("--run", type=int, required=True, help="recognition run ID from vision runs")
            cmd.add_argument("--include-folders", action="store_true", help="include folder labels")
            cmd.add_argument("--include-related", action="store_true", help="include loose search terms")
            cmd.add_argument("--with-description", action="store_true", help="add bilingual captions to an empty Spotlight description")
            records = cmd.add_mutually_exclusive_group()
            records.add_argument("--with-record", action="store_true", default=True,
                                 help="store the full observation on the photo for offline recovery (default)")
            records.add_argument("--refresh-record", action="store_true",
                                 help="append new keywords to matching published photos and journal prior records")
            records.add_argument("--no-record", dest="with_record", action="store_false",
                                 help="omit the custom recognition attribute")
            cmd.add_argument("--only", type=int, nargs="+", help="selected review numbers")
        else:
            cmd.add_argument("--plan", required=True, help="manifest directory or legacy numeric plan ID")
            if name != "verify":
                cmd.add_argument("--yes", action="store_true", required=True, help="confirm the metadata changes")
