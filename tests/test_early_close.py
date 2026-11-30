"""Half days: a listed one closes early, an exchange without any is unchanged."""

from datetime import date, datetime, timezone

import pytest

from common import exchange_calendar as cal
from config.settings import load_pipeline_config

CONFIG = load_pipeline_config()


def _utc(day, hour, minute=0):
    return datetime(2026, 11, day, hour, minute, tzinfo=timezone.utc)


@pytest.mark.parametrize("moment, expected", [
    (_utc(27, 17, 59), date(2026, 11, 26)),  # 12:59 in New York
    (_utc(27, 18, 0), date(2026, 11, 27)),  # 13:00, the early close
])
def test_a_half_day_is_finished_at_its_early_close(moment, expected):
    assert cal.last_finished_day(cal.calendar_for("AAA", CONFIG), moment) == expected


def test_an_ordinary_day_keeps_the_usual_close():
    calendar = cal.calendar_for("AAA", CONFIG)
    assert cal.last_finished_day(calendar, _utc(30, 18, 30)) == date(2026, 11, 29)


def test_an_exchange_without_half_days_is_unchanged():
    calendar = cal.calendar_for("AAA.AS", CONFIG)
    assert "early_closes" not in calendar
    assert cal.close_time(date(2026, 12, 24), calendar).strftime("%H:%M") == "17:30"


def test_an_old_row_recorded_after_the_early_close_is_dated_that_day():
    # Before half days were listed this was read as the session of the 25th
    # (the 26th is a holiday).
    assert cal.inferred_close_date("AAA", _utc(27, 19), CONFIG) == date(2026, 11, 27)


def test_every_half_day_is_a_session_with_an_earlier_close():
    for calendar in CONFIG["exchanges"].values():
        for day, early in calendar.get("early_closes", {}).items():
            assert cal.is_session(day, calendar), day
            assert early < calendar["close"], day
