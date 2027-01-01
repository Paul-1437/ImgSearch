"""Read-only publication checks shared by direct scans and cache maintenance."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from . import photo_record, publication
from .finder_tags import MacXattr
from .metadata import digest
from .search_terms import visual_terms
from .vision_batch import discover


def stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def audit(attrs, path, row=None):
    """Only verified rows may be pruned. Never redirect a missing stored path."""
    try:
        if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_nlink != 1:
            return "unsafe", None
        before = stamp(path)
        raw = attrs.get(str(path), photo_record.RECORD)
        if raw is None:
            return "pending", None
        record = photo_record.parse(raw)
        if record["version"] != 2:
            return "legacy", None
        if digest(path) != record["sha256"]:
            return ("changed" if stamp(path) == before else "unstable"), None
        if row is not None:
            model = json.loads(row["settings"])["model"]
            expected = photo_record.build(row, model, record["added_keywords"])
            if expected != record:
                return "different", None
        keywords = attrs.get(str(path), publication.FIELD)
        terms = publication.decode(keywords)
        visible = {publication.normalize(t) for t in terms}
        visual = visual_terms(record["observation"])
        if (not set(record["added_keywords"]).issubset(terms)
                or any(publication.normalize(t) not in visible for t in visual)):
            return "published", None
        if (stamp(path) != before or path.resolve(strict=True) != path
                or attrs.get(str(path), photo_record.RECORD) != raw
                or attrs.get(str(path), publication.FIELD) != keywords):
            return "unstable", None
        return "verified", [before, record["checksum"], hashlib.sha256(keywords or b"").hexdigest()]
    except (OSError, RuntimeError):
        return "unavailable", None
    except (ValueError, KeyError, TypeError):
        return "invalid", None


def scan(args):
    try:
        attrs = MacXattr()
        root = args.folder.resolve(strict=True)
        counts = Counter()
        for relative in discover(root, args.limit):
            state, _ = audit(attrs, root / relative)
            counts[state] += 1
            print(json.dumps(dict(relative=str(relative), state=state), ensure_ascii=False))
        print(json.dumps(dict(counts=counts)))
        return 0 if set(counts) == {"verified"} else 2
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Scan error: {exc}", file=sys.stderr)
        return 1


def register(commands):
    cmd = commands.add_parser("scan", help="Check photo records and keywords without SQLite or a model.")
    cmd.add_argument("folder", type=Path)
    cmd.add_argument("--limit", type=int, help="check the first N photos in scan order")
    cmd.set_defaults(fn=scan)
