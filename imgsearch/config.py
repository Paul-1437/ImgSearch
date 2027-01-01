"""Constants and defaults. Everything tunable lives here."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

# --- Model -----------------------------------------------------------------
MODEL_NAME = "MobileCLIP2-L-14"
PRETRAINED = "dfndr2b"
PROGRAM = Path(__file__).resolve().parents[1]
DATA = PROGRAM / ".imgsearch"
VISION_URL = "http://127.0.0.1:8000/v1"
VISION_MODEL = "Qwen4-35B-A3B-oQ4h-mtp"


def vision_defaults():
    path = DATA / "model.json"
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        settings = {}
    if not isinstance(settings, dict) or any(
            name not in ("url", "model") or not isinstance(value, str) or not value.strip()
            for name, value in settings.items()):
        raise ValueError(f"Expected url and model strings in {path}")
    return (os.getenv("IMGSEARCH_VISION_URL", settings.get("url", VISION_URL)),
            os.getenv("IMGSEARCH_VISION_MODEL", settings.get("model", VISION_MODEL)))

# --- Files -----------------------------------------------------------------
# Allow-list: stills only. Videos are deliberately absent.
IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".heic", ".heif", ".hif", ".tif", ".tiff", ".webp", ".bmp",
    # RAW (embedded preview is used)
    ".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2",
}
RAW_EXTS = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2"}

SKIP_FILE_PREFIXES = ("._",)          # AppleDouble resource forks
SKIP_FILE_NAMES = {".DS_Store"}
SKIP_DIR_NAMES = {
    ".imgsearch", ".Trashes", ".Spotlight-V100", ".fseventsd", ".TemporaryItems",
    ".DocumentRevisions-V100", "__MACOSX", "node_modules",
}
# Directories whose name ends with these are treated as app bundles / libraries
# and not descended into (e.g. Photos.photoslibrary).
SKIP_DIR_SUFFIXES = (".photoslibrary", ".aplibrary", ".app")

# --- Index -----------------------------------------------------------------
INDEX_DIRNAME = ".imgsearch"
INDEX_FILENAME = "index.sqlite"
COMMIT_EVERY = 256                    # rows per SQLite transaction

# --- Decode / embed --------------------------------------------------------
THUMB_SIZE = 384                      # longest side of cached thumbnail
THUMB_QUALITY = 82
MODEL_INPUT = 224                     # MobileCLIP2-L-14 input resolution (verified at load)
DECODE_WORKERS = max(2, (os.cpu_count() or 4) - 2)
BATCH_SIZE = 64

# Self-test: a loud failure is better than a silent CPU fallback.
MIN_EXPECTED_IPS_ON_GPU = 8.0         # images/sec; below this we warn that the GPU may not be in use


def index_dir(root: Path) -> Path:
    root = Path(root).resolve(strict=True)
    legacy = root / INDEX_DIRNAME
    # Keep old tag journals attached to their existing library.
    if (legacy / INDEX_FILENAME).is_file():
        return legacy
    info = root.stat()
    identity = [str(root), info.st_ino, getattr(info, "st_birthtime_ns", None)]
    return DATA / "libraries" / hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def default_cache_dir() -> Path:
    """Private thumbnail cache beside the program."""
    override = os.environ.get("IMGSEARCH_CACHE")
    if override:
        return Path(override).expanduser()
    return DATA / "thumbs"
