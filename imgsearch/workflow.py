"""One-command local recognition, reversible publication and search checks."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from uuid import uuid4

from . import config, publication, vision, vision_review
from .vision_batch import DATABASE

URL = config.VISION_URL
MODEL = config.VISION_MODEL


def register(sub):
    summary = "Recognize photos locally and write reversible Spotlight keywords and recovery records."
    cmd = sub.add_parser("index", help=summary, description=summary, allow_abbrev=False)
    cmd.add_argument("folder", type=Path, help="photo folder, including subfolders")
    cmd.add_argument("--dry-run", action="store_true", help="cache observations and preview without writing photos")
    cmd.add_argument("--offline", action="store_true", help="publish recoverable results without model requests")
    cmd.add_argument("--review", action="store_true", help="also create a private HTML review beside the cache")
    cmd.add_argument("--limit", type=int, help="only process the first N images in scan order")
    cmd.add_argument("--database", type=Path, default=DATABASE, help="recognition cache")
    cmd.add_argument("--key-file", type=Path, help="file containing IMGSEARCH_VISION_KEY")
    cmd.add_argument("--url", help="loopback endpoint")
    cmd.add_argument("--model", help="exact local model ID")
    cmd.add_argument("--revision", default="", help="recognition profile revision")
    cmd.add_argument("--concurrency", type=int, choices=range(1, 9), default=1)
    cmd.set_defaults(fn=start, operation="index", reasoning="auto", allow_sleep=False, publish=True)
    undo = sub.add_parser("undo", help="Restore attributes from a trusted publication manifest.")
    undo.add_argument("--plan", required=True, help="manifest directory printed by index")
    undo.set_defaults(fn=undo_manifest)


def undo_manifest(args):
    if args.plan.isdecimal():
        print("For numeric plans use metadata undo --plan ID --yes with the original database.", file=sys.stderr)
        return 1
    args.action = "undo"
    return publication.run(args)


def start(args):
    if sys.platform != "darwin":
        print("Spotlight publication requires macOS. Use vision index for recognition alone.", file=sys.stderr)
        return 1
    if args.key_file is None and not os.getenv("IMGSEARCH_VISION_KEY") and args.url == URL:
        # Only the private key in this source checkout, never a file in the photo folder or cwd.
        root = Path(__file__).resolve().parents[1]
        key = root / ".env"
        if (root / "pyproject.toml").is_file() and key.is_file() and not key.is_symlink():
            info = key.stat()
            if info.st_uid == os.getuid() and not info.st_mode & 0o077:
                args.key_file = key
    return vision.run(args)


def indexed(root, term):
    escaped = term.replace("\\", "\\\\").replace('"', '\\"')
    raw = subprocess.check_output(
        ["/usr/bin/mdfind", "-0", "-onlyin", str(root), f'kMDItemKeywords == "{escaped}"cd'],
        timeout=10, stderr=subprocess.DEVNULL)
    return {Path(os.fsdecode(p)) for p in raw.split(b"\0") if p}


def pending_search(root, photos, timeout=15):
    """Check a real keyword hit per file and all expected keywords in mdls."""
    pending = {p["number"]: p for p in photos}
    deadline = time.monotonic() + timeout
    while pending:
        hits = {}
        for number, photo in list(pending.items()):
            path = Path(photo["path"])
            terms = photo["terms"]
            try:
                term = terms[0]
                if term not in hits:
                    hits[term] = indexed(root, term)
                if path not in hits[term]:
                    from .metadata import same_hit
                    if not any(same_hit(hit, path) for hit in hits[term]):
                        continue
                visible = {publication.normalize(t) for t in publication.spotlight(path)}
                if all(publication.normalize(t) in visible for t in terms):
                    del pending[number]
            except publication.ERRORS:
                continue
        if time.monotonic() >= deadline:
            break
        if pending:
            time.sleep(.5)
    return sorted(pending)


def finish(args, run):
    attrs = publication.MacXattr()
    database = args.database.resolve()
    folder = database.with_name("publication-" + uuid4().hex)
    report = {}
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        if args.review:
            args.run, args.debug, args.failed_only = run, False, False
            args.output = database.with_name(f"review-{run}-{uuid4().hex}.html")
            previous = os.umask(0o077)
            try:
                vision_review.export(db, args)
            finally:
                os.umask(previous)
            report["review"] = str(args.output)
        plan = publication.preview(db, attrs, run, journal=folder, automatic=True, dry_run=args.dry_run)
        flags = []
        for item in vision_review.items(db, run):
            if item["observation"]:
                obs = json.loads(item["observation"])
                if vision_review.warnings(item, obs) or vision_review.needs_review(obs["uncertain"]):
                    flags.append(item["number"])
    changes, unchanged = plan["changes"], plan["unchanged"]
    report.update(plan=None, review_numbers=flags, skipped=plan["skipped"], unchanged=len(unchanged),
                  partial=bool(plan["skipped"]), dry_run=args.dry_run)
    if args.dry_run:
        report["proposed"] = changes
        return report

    photos = list(unchanged)
    conflicts = []
    if changes:
        report["plan"] = str(folder)
        print(f"Undo manifest: {folder}", file=sys.stderr, flush=True)
        applied = publication.execute(None, attrs, folder, "apply")
        checked = publication.execute(None, attrs, folder, "verify")
        conflicts = applied["conflicts"] + checked["conflicts"]
        success = {row["number"] for row in checked["results"] if row["state"] == "applied"}
        for photo in changes:
            if photo["number"] in success:
                photos.append(photo)
        if len(success) != len(changes) or conflicts:
            report["partial"] = True
    pending = pending_search(Path(plan["root"]), photos)
    report.update(published=len(photos) - len(unchanged), conflicts=conflicts,
                  searchable=len(photos) - len(pending), spotlight_pending=pending)
    if pending:
        report["partial"] = True
    return report
