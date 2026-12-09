"""Bind a positional pickle sidecar to the exact bytes of its primary archive."""
from contextlib import contextmanager
import errno
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import tempfile
import threading
import time


# Both files retain their first pickle object for existing consumers. The fixed
# footer also permits verification without deserializing large detection lists.
MAGIC = b"wave-sidecar-v1\x00"
FOOTER_SIZE = 64 + len(MAGIC)
# Legacy 3D archives were retriangulated from both named source tracks for every
# segment. The two production detection masks were compared with raw-image
# detector output at five frames per camera; their archived thinnings were
# replayed and compared point-for-point across all frames.
LEGACY = Path(__file__).with_name("legacy_archive_pairs.json")


def _hash(stream, length=None):
    digest = hashlib.sha256()
    while length is None or length:
        chunk = stream.read(1024 * 1024 if length is None else min(length, 1024 * 1024))
        if not chunk:
            break
        digest.update(chunk)
        if length is not None:
            length -= len(chunk)
    return digest.digest()


def file_sha256(path):
    with open(path, "rb") as stream:
        return _hash(stream).hex()


def sidecar_path(path, suffix):
    path = Path(path)
    return path.with_name(path.stem + suffix + ".pkl")


def _verify(primary, side):
    primary_digest = _hash(primary)
    size = side.seek(0, os.SEEK_END)
    side.seek(max(0, size - FOOTER_SIZE))
    footer = side.read()
    side.seek(0)
    if len(footer) == FOOTER_SIZE and footer.endswith(MAGIC):
        valid = primary_digest == footer[:32] and _hash(side, size - FOOTER_SIZE) == footer[32:64]
    else:
        key = primary_digest.hex() + ":" + _hash(side).hex()
        with LEGACY.open(encoding="utf-8") as archive:
            valid = key in json.load(archive)
    if not valid:
        raise ValueError(f"Unbound or mismatched archive pair: {primary.name}, {side.name}. "
                         "Regenerate the pair with its producer.")
    primary.seek(0)
    side.seek(0)


def load_pair(path, suffix):
    with open(path, "rb") as primary, sidecar_path(path, suffix).open("rb") as side:
        _verify(primary, side)
        data, labels = pickle.load(primary), pickle.load(side)
    if len(data) != len(labels):
        raise ValueError(f"Archive and {suffix} lengths differ: {path}")
    return data, labels


def pair_is_current(path, suffix):
    try:
        with open(path, "rb") as primary, sidecar_path(path, suffix).open("rb") as side:
            _verify(primary, side)
        return True
    except (OSError, ValueError):
        return False


@contextmanager
def writer_lock(path, *, timeout=None):
    """Reentrant for this thread. Other writers wait visibly, or for the supplied timeout."""
    path = Path(path).resolve()
    key = (os.getpid(), os.path.normcase(str(path)))
    # CLI and package callers can import this module under two names.
    # Keep ownership on the thread so both names see the same nesting.
    held = vars(threading.current_thread()).setdefault("_wave_reconstruction_writer_locks", set())
    if key in held:
        yield
        return
    # The OS drops this lock if its owner dies, including between the two renames.
    name = hashlib.sha256(key[1].encode()).hexdigest()
    with (Path(tempfile.gettempdir()) / ("wave-pair-" + name + ".lock")).open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
        else:
            import fcntl
        started = time.monotonic()
        next_notice = 1.0
        while True:
            try:
                if os.name == "nt":
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                elapsed = time.monotonic() - started
                if timeout is not None and elapsed >= timeout:
                    raise TimeoutError(f"Timed out after {elapsed:.1f}s waiting for writer lock: {path}") from exc
                if elapsed >= next_notice:
                    print(f"[lock] Waiting for another writer ({elapsed:.0f}s): {path}", flush=True)
                    next_notice = elapsed + 60
                time.sleep(.25 if timeout is None else min(.25, timeout - elapsed))
        held.add(key)
        try:
            yield
        finally:
            held.remove(key)
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def save_pair(path, suffix, data, labels):
    if len(data) != len(labels):
        raise ValueError(f"Archive and {suffix} lengths differ: {path}")
    path = Path(path)
    side = sidecar_path(path, suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        directory = Path(tmp)
        with (directory / path.name).open("wb") as primary:
            pickle.dump(data, primary)
        with (directory / side.name).open("w+b") as stream:
            pickle.dump(labels, stream)
            stream.seek(0)
            label_digest = _hash(stream)
            stream.write(bytes.fromhex(file_sha256(directory / path.name)) + label_digest + MAGIC)
        with writer_lock(path):
            backup = directory / "previous-sidecar"
            if side.exists():
                shutil.copyfile(side, backup)
            os.replace(directory / side.name, side)
            try:
                os.replace(directory / path.name, path)
            except OSError:
                if backup.exists():
                    os.replace(backup, side)
                else:
                    side.unlink()
                raise
