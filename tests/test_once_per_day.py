"""One snapshot per symbol, date of the close used and model version."""

from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

from agents import signal_snapshots, snapshot_store
from common import exchange_calendar
from config.settings import load_pipeline_config, load_scoring_config
from tests.snapshot_helpers import closed

FRIDAY = "2026-11-27"


def _report(symbol="IBRX", close_date=FRIDAY, model="5.0.0", technical=None):
    return SimpleNamespace(symbol=symbol, verdict="mixed", score=0.1, confidence=1.0,
                           technical=technical or closed(close_date), fundamental=None,
                           sentiment=None, insider=None, flows=None, model_version=model)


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


def test_saturday_and_sunday_over_the_same_close_record_once(history):
    first = signal_snapshots.record(_report(), now=_at(28, 12))
    second = signal_snapshots.record(_report(), now=_at(29, 12))
    assert first.recorded and second.status == "exists"
    assert second.existing.startswith("2026-11-28T12:00")
    assert len(signal_snapshots.load_rows()) == 1


def test_another_close_symbol_or_model_is_recorded(history):
    signal_snapshots.record(_report(), now=_at(28, 12))
    assert signal_snapshots.record(_report("BBB"), now=_at(28, 12)).recorded
    assert signal_snapshots.record(_report(close_date="2026-11-30"), now=_at(30, 22)).recorded
    assert signal_snapshots.record(_report(model="6.0.0"), now=_at(29, 12)).recorded
    assert len(signal_snapshots.load_rows()) == 4


def test_an_open_session_or_no_close_records_nothing(history):
    open_ = _report(technical=closed(FRIDAY, session_open=True))
    assert signal_snapshots.record(open_, now=_at(27, 16)).status == "session_open"
    none = SimpleNamespace(symbol="IBRX", technical=None)
    assert signal_snapshots.record(none, now=_at(27, 16)).status == "no_close"
    assert signal_snapshots.load_rows() == []


def test_a_row_without_a_close_date_is_dated_from_when_it_was_made(history):
    old = _report(technical=closed(""))  # as written before the column existed
    row = signal_snapshots.snapshot_row(old, _at(28, 17))  # a Saturday
    if history == "store":
        frame = snapshot_store.wide_to_long([row], snapshot_store.LIVE_RUN,
                                            lambda r: r.get("model_version", ""))
        snapshot_store.append(frame, snapshot_store.STORE_DIR)
    else:
        signal_snapshots._append_row(signal_snapshots.SNAPSHOT_PATH, signal_snapshots.COLUMNS,
                                     row, True)
    assert signal_snapshots.record(_report(), now=_at(29, 12)).status == "exists"


class TestCalendar:
    @pytest.mark.parametrize("symbol, moment, expected", [
        ("IBRX", datetime(2026, 11, 28, 17, tzinfo=timezone.utc), date(2026, 11, 27)),
        ("IBRX", datetime(2026, 11, 27, 12, tzinfo=timezone.utc), date(2026, 11, 25)),
        ("AAA.AS", datetime(2026, 11, 30, 8, tzinfo=timezone.utc), date(2026, 11, 27)),
        ("X.TO", datetime(2026, 11, 29, 8, tzinfo=timezone.utc), date(2026, 11, 27)),
    ])
    def test_the_inferred_close(self, symbol, moment, expected):
        got = exchange_calendar.inferred_close_date(symbol, moment, load_pipeline_config())
        assert got == expected

    def test_the_data_check_stays_strict_for_an_unknown_exchange(self):
        with pytest.raises(KeyError, match="no exchange calendar"):
            exchange_calendar.calendar_for("X.TO", load_pipeline_config())

    def test_both_tables_of_closing_times_agree(self):
        scoring = load_scoring_config()["market_close"]
        shared = [c for s, c in load_pipeline_config()["exchanges"].items()
                  if s != "=X" and c["timezone"] in scoring]
        assert shared
        for calendar in shared:
            assert scoring[calendar["timezone"]] == calendar["close"], calendar["timezone"]
