"""Read and write Finder tags.

A Finder tag is the extended attribute ``com.apple.metadata:_kMDItemUserTags``: a binary plist holding
an array of strings. A plain tag is ``"Beach"``; a coloured one is ``"Red\\n6"`` (name, newline, colour
number). Spotlight indexes the attribute as ``kMDItemUserTags``, which is what Finder's ``tag:`` search,
the sidebar and Smart Folders use.

Rules this module follows so it can never damage the user's own tagging:
* existing entries are kept verbatim (colours included) and only *appended to* / *removed from*;
* tag names are matched case-insensitively and never duplicated;
* if the existing attribute cannot be parsed, the file is left alone and an error is raised;
* writes use the macOS xattr API on the real file only (``XATTR_NOFOLLOW``: never through a symlink).

The xattr calls sit behind a tiny backend interface so everything else is testable on any OS.
"""

from __future__ import annotations

import ctypes
import errno
import os
import plistlib
import sys
from typing import Protocol

TAG_XATTR = "com.apple.metadata:_kMDItemUserTags"
ENOATTR = getattr(errno, "ENOATTR", 93)       # "attribute not found" on macOS
MAX_TAG_LEN = 100


class TagError(RuntimeError):
    """A file's tags could not be read or written (message is safe to show the user)."""


class UnsupportedPlatform(TagError):
    pass


# ----------------------------------------------------------------------------- backends
class XattrBackend(Protocol):
    def get(self, path: str, name: str) -> bytes | None: ...
    def set(self, path: str, name: str, value: bytes) -> None: ...
    def remove(self, path: str, name: str) -> None: ...


class MacXattr:
    """Real macOS xattrs via libc (no third-party package needed)."""

    XATTR_NOFOLLOW = 0x0001

    def __init__(self) -> None:
        if sys.platform != "darwin":
            raise UnsupportedPlatform(
                "Finder tags are macOS extended attributes; this OS cannot read or write them. "
                "Run this on the Mac that has the drive attached."
            )
        libc = ctypes.CDLL(None, use_errno=True)
        c_p, c_sz = ctypes.c_char_p, ctypes.c_size_t
        libc.getxattr.argtypes = [c_p, c_p, ctypes.c_void_p, c_sz, ctypes.c_uint32, ctypes.c_int]
        libc.getxattr.restype = ctypes.c_ssize_t
        libc.setxattr.argtypes = [c_p, c_p, ctypes.c_void_p, c_sz, ctypes.c_uint32, ctypes.c_int]
        libc.setxattr.restype = ctypes.c_int
        libc.removexattr.argtypes = [c_p, c_p, ctypes.c_int]
        libc.removexattr.restype = ctypes.c_int
        self._libc = libc

    def _raise(self, path: str) -> None:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e), path)

    def get(self, path: str, name: str) -> bytes | None:
        p, n = os.fsencode(path), name.encode()
        for _ in range(3):                                  # the attribute could change between calls
            size = self._libc.getxattr(p, n, None, 0, 0, self.XATTR_NOFOLLOW)
            if size < 0:
                if ctypes.get_errno() == ENOATTR:
                    return None
                self._raise(path)
            buf = ctypes.create_string_buffer(max(size, 1))
            got = self._libc.getxattr(p, n, buf, size, 0, self.XATTR_NOFOLLOW)
            if got >= 0:
                return buf.raw[:got]
            if ctypes.get_errno() == ENOATTR:
                return None
            if ctypes.get_errno() != errno.ERANGE:
                self._raise(path)
        raise TagError(f"Tags on {path} kept changing while reading")

    def set(self, path: str, name: str, value: bytes) -> None:
        buf = ctypes.create_string_buffer(value, len(value))
        if self._libc.setxattr(os.fsencode(path), name.encode(), buf, len(value), 0, self.XATTR_NOFOLLOW) != 0:
            self._raise(path)

    def remove(self, path: str, name: str) -> None:
        if self._libc.removexattr(os.fsencode(path), name.encode(), self.XATTR_NOFOLLOW) != 0:
            if ctypes.get_errno() != ENOATTR:
                self._raise(path)


class MemoryXattr:
    """In-memory stand-in (tests, dry runs). Mimics the failure modes that matter."""

    def __init__(self) -> None:
        self.data: dict[str, dict[str, bytes]] = {}
        self.read_only: set[str] = set()
        self.writes = 0

    def _check(self, path: str) -> None:
        if not os.path.exists(path):
            raise FileNotFoundError(errno.ENOENT, "No such file", path)

    def get(self, path: str, name: str) -> bytes | None:
        self._check(path)
        return self.data.get(path, {}).get(name)

    def set(self, path: str, name: str, value: bytes) -> None:
        self._check(path)
        if path in self.read_only:
            raise PermissionError(errno.EACCES, "Permission denied", path)
        self.data.setdefault(path, {})[name] = bytes(value)
        self.writes += 1

    def remove(self, path: str, name: str) -> None:
        self._check(path)
        if path in self.read_only:
            raise PermissionError(errno.EACCES, "Permission denied", path)
        self.data.get(path, {}).pop(name, None)
        self.writes += 1

    def move(self, old: str, new: str) -> None:           # a real filesystem keeps xattrs on rename
        if old in self.data:
            self.data[new] = self.data.pop(old)


def default_backend() -> XattrBackend:
    return MacXattr()


# ----------------------------------------------------------------------------- pure helpers
def validate_tag_name(name: str) -> str:
    """Normalise and check a tag name. Newline would corrupt the colour suffix; commas split tags in Finder."""
    n = " ".join(name.split()) if name else ""
    if not n:
        raise ValueError("empty tag name")
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise ValueError(f"tag name {name!r} contains control characters")
    if "," in n:
        raise ValueError(f"tag name {name!r} contains a comma (Finder treats commas as separators)")
    if len(n) > MAX_TAG_LEN:
        raise ValueError(f"tag name {name!r} is longer than {MAX_TAG_LEN} characters")
    return n


def entry_name(entry: str) -> str:
    """'Red\\n6' -> 'Red'."""
    return entry.split("\n", 1)[0]


def parse_entries(raw: bytes | None) -> list[str]:
    if raw is None:
        return []
    try:
        val = plistlib.loads(raw)
    except Exception as e:
        raise TagError(f"existing Finder-tag data is unreadable ({type(e).__name__}); leaving the file alone") from e
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise TagError("existing Finder-tag data has an unexpected shape; leaving the file alone")
    return val


def merge_entries(entries: list[str], names: list[str]) -> tuple[list[str], list[str]]:
    """Append tags not already present (case-insensitive on the name). Returns (new_entries, added)."""
    have = {entry_name(e).casefold() for e in entries}
    out, added = list(entries), []
    for raw in names:
        n = validate_tag_name(raw)
        if n.casefold() not in have:
            out.append(n)
            added.append(n)
            have.add(n.casefold())
    return out, added


def strip_entries(entries: list[str], names: list[str]) -> tuple[list[str], list[str]]:
    """Remove the named tags (any colour variant). Returns (new_entries, removed_names)."""
    drop = {n.casefold() for n in names}
    out, removed = [], []
    for e in entries:
        if entry_name(e).casefold() in drop:
            removed.append(entry_name(e))
        else:
            out.append(e)
    return out, removed


def encode_entries(entries: list[str]) -> bytes:
    return plistlib.dumps(entries, fmt=plistlib.FMT_BINARY)


# ----------------------------------------------------------------------------- file operations
def read_tags(backend: XattrBackend, path: str) -> list[str]:
    """Raw entries (colour suffix kept)."""
    return parse_entries(backend.get(path, TAG_XATTR))


def _write(backend: XattrBackend, path: str, entries: list[str]) -> None:
    if entries:
        backend.set(path, TAG_XATTR, encode_entries(entries))
    else:
        backend.remove(path, TAG_XATTR)


def add_tags(backend: XattrBackend, path: str, names: list[str]) -> list[str]:
    """Add tags that are not already there; returns the names actually added. Writes only if needed."""
    new, added = merge_entries(read_tags(backend, path), names)
    if added:
        _write(backend, path, new)
    return added


def remove_tags(backend: XattrBackend, path: str, names: list[str]) -> list[str]:
    new, removed = strip_entries(read_tags(backend, path), names)
    if removed:
        _write(backend, path, new)
    return removed


# ----------------------------------------------------------------------------- self-test
def selftest(backend: XattrBackend, directory: str) -> dict:
    """Round-trip check on a scratch file in `directory` (the library's .imgsearch folder).

    Verifies the three things that matter before touching real photos: our plist is read back
    identically, an existing coloured tag survives an add, and removing our tag restores the original.
    Then reports whether Spotlight is indexing that volume (Finder's tag search needs it)."""
    import subprocess
    import uuid

    out: dict = {"ok": False, "checks": {}, "spotlight": None}
    path = os.path.join(directory, f"tagtest-{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(path, "wb") as f:
            f.write(b"imgsearch tag self-test")
        original = ["Red\n6", "Holiday"]                      # a coloured tag and a plain one, as Finder writes them
        backend.set(path, TAG_XATTR, encode_entries(original))
        added = add_tags(backend, path, ["imgsearch-selftest", "holiday"])      # 'holiday' must be seen as present
        after = read_tags(backend, path)
        out["checks"]["adds_only_new_tag"] = added == ["imgsearch-selftest"]
        out["checks"]["keeps_existing_entries_verbatim"] = after[:2] == original
        removed = remove_tags(backend, path, ["imgsearch-selftest"])
        out["checks"]["removal_restores_original"] = removed == ["imgsearch-selftest"] and read_tags(backend, path) == original
        out["ok"] = all(out["checks"].values())
    except Exception as e:                                       # report, never raise: this is a diagnostic
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

    if sys.platform == "darwin":
        try:
            r = subprocess.run(["mdutil", "-s", directory], capture_output=True, text=True, timeout=10)
            text = (r.stdout + r.stderr).strip().replace("\n", " ")
            out["spotlight"] = text
            out["spotlight_enabled"] = "enabled" in text.lower() and "disabled" not in text.lower()
        except Exception as e:
            out["spotlight"] = f"could not check: {type(e).__name__}: {e}"
    return out
