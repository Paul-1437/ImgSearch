"""Portable recognition cache. The Spotlight fields remain independent of it."""
import hashlib
import json
import math
import re
import sys

from . import vision
from .finder_tags import MacXattr

RECORD = "com.imgsearch.recognition"
MAX_BYTES = 65536


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def build(row, model, added):
    # Only the observation and its provenance travel. Never serialize run settings.
    # A cache can hold multiple observations for the same image and profile.
    data = dict(version=2, model=model, sha256=row["sha"], cache_key=row["cache_key"].partition(":")[0],
                added_keywords=added, observation=vision.validate(row["observation"]),
                seconds=row["seconds"], attempts=row["attempts"])
    data["checksum"] = hashlib.sha256(encode(data)).hexdigest()
    return data


def parse(raw):
    if len(raw) > MAX_BYTES:
        raise ValueError("Recognition attribute exceeds 64 KiB")
    try:
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or type(data.get("version")) is not int:
            raise ValueError("Missing record version")
        if data["version"] == 1:
            return data  # Inspectable, but has no observation for recovery.
        if data["version"] != 2:
            raise ValueError("Unknown record version")
        checksum = data.pop("checksum")
        if checksum != hashlib.sha256(encode(data)).hexdigest():
            raise ValueError("Damaged record")
        data["checksum"] = checksum
        if (not isinstance(data["model"], str)
                or not all(re.fullmatch("[0-9a-f]{64}", data[k]) for k in ("sha256", "cache_key"))
                or not isinstance(data["added_keywords"], list)
                or not all(isinstance(word, str) for word in data["added_keywords"])
                or type(data["attempts"]) is not int or data["attempts"] not in (1, 2)
                or type(data["seconds"]) not in (float, int)
                or not math.isfinite(data["seconds"]) or data["seconds"] < 0):
            raise ValueError("Invalid recognition fields")
        data["observation"] = vision.validate(encode(data["observation"]))
        return data
    except (ValueError, KeyError, TypeError, RecursionError, OverflowError):
        raise ValueError("Invalid or unsupported recognition record") from None


def reader():
    return MacXattr() if sys.platform == "darwin" else None


def recover(attrs, path, sha, key, model):
    if attrs is None:
        return None
    raw = attrs.get(str(path), RECORD)
    if raw is None:
        return None
    data = parse(raw)
    if data["version"] != 2:
        raise ValueError("Legacy record has no observation")
    if data["sha256"] != sha:
        raise ValueError("Recognition record does not match image bytes")
    if data["cache_key"] != key or data["model"] != model:
        raise ValueError("Recognition profile differs")
    return data
