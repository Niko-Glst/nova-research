"""The one place the analysis reads the time, so a replay can pin it.

Unpinned, every function behaves like its standard-library counterpart. Pinned
(common/replay.py), they all answer with the moment of the capture, in the
capture machine's local time where no time zone is asked for.
"""

from __future__ import annotations

import time as _time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, tzinfo

_pinned: datetime | None = None


def now(tz: tzinfo | None = None) -> datetime:
    if _pinned is None:
        return datetime.now(tz)
    return _pinned.replace(tzinfo=None) if tz is None else _pinned.astimezone(tz)


def today() -> date:
    return now().date()


def timestamp() -> float:
    """Seconds since the epoch, like time.time()."""
    return _time.time() if _pinned is None else _pinned.timestamp()


@contextmanager
def pinned(moment: datetime) -> Iterator[None]:
    """Hold the clock at `moment`, which must carry its UTC offset."""
    global _pinned
    if moment.tzinfo is None:
        raise ValueError("pinned() needs a timezone-aware datetime")
    previous, _pinned = _pinned, moment
    try:
        yield
    finally:
        _pinned = previous
