"""Importable by spawned worker processes (tests/ is on sys.path)."""

import os

from imgsearch.decode import decode_one


def crash_decode(abs_path, rel_path, size, mtime_ns, model_input):
    """Simulates a native-codec crash on one specific file."""
    if "boom" in os.path.basename(abs_path):
        os._exit(1)
    return decode_one(abs_path, rel_path, size, mtime_ns, model_input)
