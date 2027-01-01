"""Private, self-contained publication journals. No cache connection needed."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import plistlib
import tempfile


def pack(data):
    return plistlib.dumps(data, fmt=plistlib.FMT_BINARY)


def write(folder, name, data):
    # Replace a single small record, never rewrite a whole batch per photo.
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(pack(data))
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temp, folder / name)
            sync_dir(folder)
        finally:
            temp.unlink(missing_ok=True)


def sync_dir(folder):
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def checksum(row):
    return hashlib.sha256(pack({k: v for k, v in row.items() if k != "state"})).hexdigest()


def create(folder, root, rows):
    folder.mkdir(mode=0o700, exist_ok=False)
    hashes = {}
    for row in rows:
        if type(row["number"]) is not int or row["number"] < 1 or str(row["number"]) in hashes:
            raise ValueError("Invalid publication row number")
        number = str(row["number"])
        hashes[number] = checksum(row)
        mark(folder, row, row["state"])
    header = dict(version=1, root=str(root), hashes=hashes)
    # The header is the commit point. An interrupted preview cannot be applied.
    write(folder, "plan.plist", header)
    sync_dir(folder.parent)


def mark(folder, row, state):
    current = dict(row, state=state)
    # The header protects immutable fields. Also check each state transition
    # for accidental damage without changing the header or its advisory lock.
    current["digest"] = hashlib.sha256(pack(current)).hexdigest()
    write(folder, f'{row["number"]}.plist', current)


@contextmanager
def locked(folder):
    import fcntl
    with (folder / "plan.plist").open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            header = plistlib.load(stream)
            root = Path(header["root"])
            if header["version"] != 1 or not root.is_absolute():
                raise ValueError("Invalid publication manifest")
            rows = []
            for number, expected in header["hashes"].items():
                if not number.isascii() or not number.isdecimal():
                    raise ValueError("Invalid manifest number")
                with (folder / f"{number}.plist").open("rb") as source:
                    row = plistlib.load(source)
                stored = row.pop("digest")
                if (stored != hashlib.sha256(pack(row)).hexdigest()
                        or checksum(row) != expected or row["number"] != int(number)
                        or row["state"] not in ("ready", "writing", "applied", "restoring", "undone")):
                    raise ValueError("Damaged publication manifest")
                rows.append(row)
        except (AttributeError, KeyError, TypeError, plistlib.InvalidFileException) as exc:
            raise ValueError("Unreadable publication manifest") from exc
        yield root, sorted(rows, key=lambda r: r["number"])
