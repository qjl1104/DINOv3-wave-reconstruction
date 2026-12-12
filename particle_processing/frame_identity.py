"""Local image revisions for sweep caches and reusable content hashes for DINO."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import warnings


def stereo_frames(root):
    """SJTU uses a zero-based offset from the first common numbered image."""
    result = {}
    for side in ("left", "right"):
        folder = Path(root) / "data" / f"{side}_images"
        by_id = {}
        for path in folder.iterdir():
            if path.suffix.lower() not in {".bmp", ".png", ".jpg", ".jpeg"} or not path.is_file():
                continue
            suffix = re.search(r"\d+$", path.stem)
            if not suffix:
                raise ValueError(f"Missing numeric frame ID: {path}")
            number = int(suffix[0])
            if number in by_id:
                raise ValueError(f"Duplicate {side} frame {number}: {path} and {by_id[number]}")
            by_id[number] = str(path)
        numbers = sorted(by_id)
        if not numbers:
            raise ValueError(f"No numbered images in {folder}")
        for a, b in zip(numbers, numbers[1:]):
            if b != a + 1:
                raise ValueError(f"Missing {side} frame {a + 1} before {b}")
        if side == "left":
            first = numbers
        elif numbers != first:
            raise ValueError(f"Stereo frame IDs disagree: {first[0]}..{first[-1]} vs {numbers[0]}..{numbers[-1]}")
        result[side] = [by_id[i] for i in numbers]
    return result


if os.name == "nt":
    import ctypes
    from ctypes import wintypes
    import msvcrt

    class _FileBasicInfo(ctypes.Structure):
        _fields_ = [(key, ctypes.c_longlong) for key in
                    ("creation", "access", "write", "change")] + [("attributes", wintypes.DWORD)]

    _get_file_info = ctypes.WinDLL("kernel32", use_last_error=True).GetFileInformationByHandleEx
    _get_file_info.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _get_file_info.restype = wintypes.BOOL


def _revision(stream):
    st = os.fstat(stream.fileno())
    if os.name == "nt":
        # st_ctime can mean creation time on Windows. NTFS ChangeTime also changes
        # for an in-place write followed by restoration of the previous mtime.
        info = _FileBasicInfo()
        if not _get_file_info(msvcrt.get_osfhandle(stream.fileno()), 0,
                              ctypes.byref(info), ctypes.sizeof(info)):
            return None
        change = info.change
    else:
        change = st.st_ctime_ns
    if not st.st_ino or not change:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, change)


def _sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def file_revision(path):
    """Filesystem-local cache key. Read bytes only on volumes without file revisions."""
    with open(path, "rb") as stream:
        return _revision(stream) or ("sha256", _sha256(stream))


def _index_path():
    base = (os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME"))
    return Path(base or Path.home() / ".cache") / "wave_reconstruction" / "frame-sha256-v1.sqlite"


def frame_hashes(paths, *, index_path=None):
    """Return content SHA-256 in input order, preserving previously signed DINO profiles."""
    paths = list(paths)
    index_path = Path(index_path) if index_path is not None else _index_path()
    try:
        index_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        warnings.warn(f"Frame hash index unavailable at {index_path}. Reading source images: {exc}")
        return _ordered_hashes(paths, None)
    try:
        with closing(sqlite3.connect(index_path, timeout=30)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS frames(path TEXT PRIMARY KEY, revision TEXT, sha256 TEXT)")
            return _ordered_hashes(paths, db)
    except sqlite3.DatabaseError as exc:
        warnings.warn(f"Frame hash index unavailable at {index_path}. Reading source images: {exc}")
        return _ordered_hashes(paths, None)


def _ordered_hashes(paths, db):
    hashes, updates = [], []
    for path in paths:
        key = os.path.normcase(os.path.abspath(path))
        with open(path, "rb") as stream:
            revision = _revision(stream)
            token = json.dumps(revision)
            row = (db.execute("SELECT sha256 FROM frames WHERE path=? AND revision=?", (key, token)).fetchone()
                   if db is not None and revision else None)
            if row is not None:
                hashes.append(row[0])
                continue
            value = _sha256(stream)
            if revision and _revision(stream) != revision:
                raise RuntimeError(f"Image changed while computing its SHA-256: {path}")
            if revision and db is not None:
                updates.append((key, token, value))
            hashes.append(value)
    # Hold the write transaction only while publishing complete digests.
    if updates:
        try:
            with db:
                db.executemany("INSERT OR REPLACE INTO frames(path,revision,sha256) VALUES(?,?,?)", updates)
        except sqlite3.DatabaseError as exc:
            warnings.warn(f"Could not update the frame hash index; using the computed SHA-256 values: {exc}")
    return hashes
