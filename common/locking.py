"""One lock for every writer of persistent history, across processes.

`serve.py`, `research.py`, `history.py` and `pipeline.py` can run at the same
time and share the snapshot store and the report archive. The lock file lives
outside the repo (OneDrive syncs it), one per checkout. The operating system
releases the lock when a process dies, so a crash never leaves it stuck.

Hold it only around reading and writing files, never around network work.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from config.settings import ROOT_DIR

TIMEOUT_SECONDS = 60.0
_POLL_SECONDS = 0.05
ENV_PATH = "NOVA_HISTORY_LOCK"

_threads = threading.RLock()
_depth = 0
_handle = None


class HistoryLockTimeout(OSError):
    """Another process or thread kept the history lock too long."""


def lock_path() -> Path:
    override = os.environ.get(ENV_PATH)
    if override:
        return Path(override)
    base = os.environ.get("LOCALAPPDATA") or Path.home() / ".cache"
    checkout = os.path.normcase(os.path.realpath(ROOT_DIR))
    name = hashlib.sha1(checkout.encode("utf-8")).hexdigest()
    return Path(base) / "nova-research" / "locks" / f"{name}.lock"


def _try_lock(handle) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(handle) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _acquire_file(deadline: float, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+b")  # noqa: SIM115 -- held open for as long as the lock is
    try:
        while not _try_lock(handle):
            if time.monotonic() >= deadline:
                raise HistoryLockTimeout(
                    f"history is being written by another process; lock {path} "
                    "was not released in time. Try again when it has finished."
                )
            time.sleep(_POLL_SECONDS)
    except BaseException:
        handle.close()
        raise
    return handle


@contextmanager
def history_lock(timeout: float = TIMEOUT_SECONDS):
    """Hold the history lock. Reentrant within one thread; one shared deadline."""
    global _depth, _handle
    deadline = time.monotonic() + timeout
    if not _threads.acquire(timeout=max(timeout, 0)):
        raise HistoryLockTimeout("history is being written by another thread")
    try:
        if _depth == 0:
            _handle = _acquire_file(deadline, lock_path())
        _depth += 1
        try:
            yield
        finally:
            _depth -= 1
            if _depth == 0:
                handle, _handle = _handle, None
                try:
                    _unlock(handle)
                finally:
                    handle.close()
    finally:
        _threads.release()
