"""One snapshot per symbol per Europe/Amsterdam day, in the CSV and the store."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from agents import signal_snapshots, snapshot_store


def _report(symbol="IBRX"):
    return SimpleNamespace(symbol=symbol, verdict="mixed", score=0.1, confidence=1.0,
                           technical=None, fundamental=None, sentiment=None, insider=None,
                           flows=None, model_version="5.0.0")


def _at(day, hour, minute=0):
    return datetime(2026, 11, day, hour, minute, tzinfo=timezone.utc)


@pytest.fixture(params=["csv", "store"])
def history(request):
    """The isolated history of conftest.py, before or after the migration."""
    if request.param == "store":
        if not snapshot_store.pyarrow_status()[0]:
            pytest.skip("pyarrow not installed")
        snapshot_store.STORE_DIR.mkdir()
        (snapshot_store.STORE_DIR / snapshot_store.MARKER_NAME).write_text("{}", encoding="utf-8")
    return request.param


def test_a_second_run_the_same_day_writes_nothing(history):
    assert signal_snapshots.record(_report(), now=_at(27, 9)) is not None
    assert signal_snapshots.record(_report(), now=_at(27, 15)) is None
    assert len(signal_snapshots.load_rows()) == 1


def test_another_symbol_and_another_day_are_recorded(history):
    signal_snapshots.record(_report(), now=_at(27, 9))
    assert signal_snapshots.record(_report("BBB"), now=_at(27, 9)) is not None
    assert signal_snapshots.record(_report(), now=_at(28, 9)) is not None
    assert len(signal_snapshots.load_rows()) == 3


def test_the_day_is_the_amsterdam_day(history):
    # 23:30 UTC on the 27th is 00:30 on the 28th in Amsterdam (UTC+1 in November).
    signal_snapshots.record(_report(), now=_at(27, 22, 30))
    assert signal_snapshots.record(_report(), now=_at(27, 23, 30)) is not None
    assert signal_snapshots.record(_report(), now=_at(28, 12)) is None


def test_recorded_today_names_the_existing_row(history):
    assert signal_snapshots.recorded_today("IBRX", now=_at(27, 12)) is None
    signal_snapshots.record(_report(), now=_at(27, 9))
    assert signal_snapshots.recorded_today("IBRX", now=_at(27, 12)).startswith("2026-11-27T09:00")
