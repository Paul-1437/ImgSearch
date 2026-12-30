"""Constants and defaults. Everything tunable lives here."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# --- Model -----------------------------------------------------------------
MODEL_NAME = "MobileCLIP2-L-14"
PRETRAINED = "dfndr2b"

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


def default_cache_dir() -> Path:
    """Thumbnail cache location (internal disk, not the external drive)."""
    override = os.environ.get("IMGSEARCH_CACHE")
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ImgSearch" / "thumbs"
    return Path.home() / ".cache" / "imgsearch" / "thumbs"
