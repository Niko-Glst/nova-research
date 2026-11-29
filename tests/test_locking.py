"""The history lock: reentrant, exclusive across threads and processes."""

import subprocess
import sys
import threading

import pytest

from common import locking
from config.settings import ROOT_DIR

# A child process that takes the lock, says so, then waits to be told to stop.
HOLDER = """
import sys
from common import locking
with locking.history_lock():
    print("held", flush=True)
    sys.stdin.readline()
"""


@pytest.fixture
def lock_file(tmp_path, monkeypatch):
    path = tmp_path / "history.lock"
    monkeypatch.setenv(locking.ENV_PATH, str(path))
    return path


def _holder():
    child = subprocess.Popen([sys.executable, "-c", HOLDER], cwd=ROOT_DIR, text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert child.stdout.readline().strip() == "held"
    return child


def test_default_path_is_outside_the_repo(monkeypatch):
    monkeypatch.delenv(locking.ENV_PATH, raising=False)
    assert ROOT_DIR not in locking.lock_path().parents


def test_reentrant_in_one_thread(lock_file):
    with locking.history_lock(timeout=1), locking.history_lock(timeout=1):
        pass
    with locking.history_lock(timeout=1):
        pass


def test_another_thread_waits_and_times_out(lock_file):
    seen = []

    def other():
        try:
            with locking.history_lock(timeout=0.2):
                seen.append("entered")
        except locking.HistoryLockTimeout:
            seen.append("timeout")

    with locking.history_lock(timeout=1):
        thread = threading.Thread(target=other)
        thread.start()
        thread.join()
    assert seen == ["timeout"]


def test_another_process_blocks_until_it_releases(lock_file):
    child = _holder()
    try:
        with pytest.raises(locking.HistoryLockTimeout), locking.history_lock(timeout=0.3):
            pass
        child.communicate("\n", timeout=10)
        with locking.history_lock(timeout=5):
            pass
    finally:
        child.kill()


def test_a_killed_holder_releases(lock_file):
    child = _holder()
    child.kill()
    child.wait(timeout=10)
    with locking.history_lock(timeout=5):
        pass


def test_a_timeout_leaves_the_lock_usable(lock_file):
    child = _holder()
    try:
        with pytest.raises(locking.HistoryLockTimeout), locking.history_lock(timeout=0.1):
            pass
    finally:
        child.kill()
        child.wait(timeout=10)
    with locking.history_lock(timeout=5):
        pass
