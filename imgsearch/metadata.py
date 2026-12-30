"""Probe Spotlight on isolated copies, without loading an embedding model."""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

from .finder_tags import MacXattr
from .scanner import is_image_name

FIELDS = ("kMDItemKeywords", "kMDItemDescription")
PREFIX = "com.apple.metadata:"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def same_hit(hit, target):
    # Spotlight can return the paired system volume path for a Data volume file.
    if hit == target:
        return True
    try:
        return hit.samefile(target)
    except OSError:
        return False


def wait_search(folder, target, tokens, present, timeout, *, exclusive=True):
    deadline = time.monotonic() + timeout
    pending = dict(tokens)
    result = {}
    while pending:
        for field, token in list(pending.items()):
            query = f'{field} == "*{token}*"cd'
            output = subprocess.check_output(
                ["mdfind", "-0", "-onlyin", str(folder), query], timeout=5)
            hits = {Path(os.fsdecode(p)).resolve() for p in output.split(b"\0") if p}
            if exclusive and any(hit.exists() and not same_hit(hit, target) for hit in hits):
                result[field] = "fail"
            elif any(same_hit(hit, target) for hit in hits) == present:
                result[field] = "pass"
            else:
                continue
            del pending[field]
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if pending:
            time.sleep(min(.5, remaining))
    return {**result, **dict.fromkeys(pending, "pending")}


def diagnostics(source):
    volume = source.parent
    while not volume.is_mount():
        volume = volume.parent
    info = {"macOS": platform.mac_ver()[0], "format": source.suffix.lower(),
            "volume": str(volume), "indexing": "unknown", "filesystem": "unknown"}
    try:
        info["indexing"] = subprocess.check_output(
            ["mdutil", "-s", str(volume)], timeout=5, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        data = subprocess.check_output(["diskutil", "info", "-plist", str(volume)],
                                       timeout=5, stderr=subprocess.DEVNULL)
        info["filesystem"] = plistlib.loads(data).get("FilesystemType", "unknown")
    except (OSError, subprocess.SubprocessError, plistlib.InvalidFileException):
        pass
    return info


def probe(source, timeout, attrs=None, existing=None, persistence=False):
    if attrs is None:
        attrs = MacXattr()

    def read(path, field):
        return attrs.get(path, PREFIX + field)

    original = digest(source)
    baseline = {f: read(source, f) for f in FIELDS}
    report = {}
    with tempfile.TemporaryDirectory(prefix="ImgSearchProbe-", dir=source.parent) as tmp:
        folder = Path(tmp).resolve()
        control = folder / ("control" + source.suffix)
        shutil.copyfile(source, control)
        for fields in (FIELDS[:1], FIELDS[1:], FIELDS):
            target = folder / ("-".join(fields) + source.suffix)
            shutil.copyfile(source, target)
            for field, raw in baseline.items():
                if raw is not None:
                    attrs.set(target, PREFIX + field, raw)
            if digest(target) != original or any(read(target, f) != baseline[f] for f in FIELDS):
                raise ValueError("Copy did not preserve image data or metadata")
            tokens = {f: "imgsearch" + uuid.uuid4().hex for f in fields}
            extended = persistence and fields == FIELDS
            if extended:
                tokens[FIELDS[0]] += " 红色外套"
                tokens[FIELDS[1]] += " red coat"
            case = report["+".join(fields)] = {}
            if existing:
                case["baseline"] = wait_search(folder, target, existing, True, timeout,
                                               exclusive=False)
            try:
                for field, token in tokens.items():
                    value = [token] if field == FIELDS[0] else token
                    raw = plistlib.dumps(value, fmt=plistlib.FMT_BINARY)
                    attrs.set(target, PREFIX + field, raw)
                    if read(target, field) != raw:
                        raise ValueError("Attribute readback failed")
                case["search"] = wait_search(folder, target, tokens, True, timeout)
                if extended:
                    target = target.rename(folder / ("renamed" + source.suffix))
                    case["rename"] = wait_search(folder, target, tokens, True, timeout)
                    subprocess.run(["mdimport", "-i", str(target)], check=True, timeout=30,
                                   stdout=subprocess.DEVNULL)
                    case["reimport"] = wait_search(folder, target, tokens, True, timeout)
            finally:
                for field in fields:
                    if baseline[field] is not None:
                        attrs.set(target, PREFIX + field, baseline[field])
                    elif read(target, field) is not None:
                        attrs.remove(target, PREFIX + field)
            if digest(target) != original or any(read(target, f) != baseline[f] for f in FIELDS):
                raise ValueError("Undo verification failed")
            case["restore"] = "pass"
            observed = {f: t for f, t in tokens.items() if case["search"][f] == "pass"}
            case["removal"] = dict.fromkeys(tokens, "pending")
            if observed:
                case["removal"].update(wait_search(folder, target, observed, False, timeout))
            if existing:
                case["after_undo"] = wait_search(folder, target, existing, True, timeout,
                                                 exclusive=False)
        if digest(control) != original:
            raise ValueError("Control image changed")
    return report


def run(args):
    try:
        if sys.platform != "darwin" or not shutil.which("mdfind"):
            raise ValueError("Spotlight requires macOS and mdfind")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("Timeout must be positive and finite")
        source = args.image.resolve(strict=True)
        if not source.is_file() or not is_image_name(source.name):
            raise ValueError("Provide one supported image file")
        existing = {}
        for field, phrase in zip(FIELDS, (args.existing_keyword, args.existing_description)):
            if phrase is not None:
                if not re.fullmatch(r"[\w -]{1,120}", phrase) or not phrase.strip():
                    raise ValueError("Use a short phrase with letters, numbers, spaces, _ or -")
                existing[field] = phrase
        info = diagnostics(source)
        report = probe(source, args.timeout, existing=existing, persistence=args.persistence)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Metadata self-test failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"environment": info, "cases": report}, indent=2))
    statuses = {s for case in report.values() for step in case.values()
                if isinstance(step, dict) for s in step.values()}
    return 1 if "fail" in statuses else 2 if "pending" in statuses else 0


def register_metadata(sub):
    group = sub.add_parser("metadata", help="test, publish and restore Spotlight keywords")
    from .publication import register
    commands = group.add_subparsers(required=True)
    register(commands)
    test = commands.add_parser("selftest", help="Test Spotlight on disposable copies.",
                               description="Test keyword and description searches on temporary copies.")
    test.add_argument("image", type=Path, help="make temporary copies beside this image")
    test.add_argument("--timeout", type=float, default=15, help="seconds per search phase")
    test.add_argument("--existing-keyword", help="known searchable keyword to verify before and after")
    test.add_argument("--existing-description", help="known phrase in the existing description")
    test.add_argument("--persistence", action="store_true",
                      help="also rename and request reimport of the bilingual combined copy")
    test.set_defaults(fn=run)
    return commands
