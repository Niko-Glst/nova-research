"""When each exchange's sessions finish (config/pipeline.yaml `exchanges`)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

FX_SUFFIX = "=X"
# Only for dating old history rows of a listing without a calendar.
FALLBACK = {"timezone": "UTC", "close": "22:00", "holidays": []}


def calendar_for(symbol: str, config: dict) -> dict:
    """The calendar of a Yahoo symbol; KeyError when its exchange has none."""
    exchanges = config["exchanges"]
    if symbol.endswith(FX_SUFFIX):
        return exchanges[FX_SUFFIX]
    suffix = "." + symbol.rsplit(".", 1)[1] if "." in symbol else ""
    if suffix not in exchanges:
        raise KeyError(f"{symbol}: no exchange calendar for suffix {suffix!r} "
                       "in config/pipeline.yaml")
    return exchanges[suffix]


def _as_date(value) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def is_session(day: date, calendar: dict) -> bool:
    return day.weekday() < 5 and day not in {_as_date(h) for h in calendar["holidays"]}


def close_time(day: date, calendar: dict) -> time:
    """The day's closing time: the early one on a listed half day."""
    early = {_as_date(d): t for d, t in calendar.get("early_closes", {}).items()}
    return time.fromisoformat(early.get(day, calendar["close"]))


def last_finished_day(calendar: dict, now: datetime) -> date:
    """The latest calendar day whose session could have closed by `now`."""
    local = now.astimezone(ZoneInfo(calendar["timezone"]))
    close = close_time(local.date(), calendar)
    return local.date() if local.time() >= close else local.date() - timedelta(days=1)


def inferred_close_date(symbol: str, recorded_at: datetime, config: dict) -> date:
    """The session whose close a run at `recorded_at` would have seen. For history
    rows that do not store it; used to compare, never written back."""
    try:
        calendar = calendar_for(symbol, config)
    except KeyError:
        calendar = FALLBACK
    if recorded_at.tzinfo is None:
        recorded_at = recorded_at.replace(tzinfo=timezone.utc)
    day = last_finished_day(calendar, recorded_at)
    while not is_session(day, calendar):
        day -= timedelta(days=1)
    return day
