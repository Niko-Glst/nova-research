"""Whether this process is replaying a capture, which must leave no history.

The writers of persistent history call `refuse_in_replay` themselves, so the
guard holds whatever path leads to them (docs/PIPELINE.md section 5).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

_replaying = False
_recording = False


class ReplayWriteError(RuntimeError):
    """Something tried to write persistent history during a replay."""


def is_replaying() -> bool:
    return _replaying


def is_captured() -> bool:
    """Recording or replaying a capture: every answer must go through the tape."""
    return _replaying or _recording


@contextmanager
def recording() -> Iterator[None]:
    global _recording
    previous, _recording = _recording, True
    try:
        yield
    finally:
        _recording = previous


def refuse_in_replay(what: str) -> None:
    if _replaying:
        raise ReplayWriteError(f"Refused during replay: {what} would write fake history.")


@contextmanager
def replaying() -> Iterator[None]:
    global _replaying
    previous, _replaying = _replaying, True
    try:
        yield
    finally:
        _replaying = previous
