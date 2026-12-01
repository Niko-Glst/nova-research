"""Symbols whose price history only counts from a given day (a merger, say).

Yahoo joins the earlier company's prices onto the new ticker without a visible
break. `trim` drops them wherever prices are loaded; `usable` also refuses to
measure anything until `min_sessions` finished sessions exist. The symbols and
dates are in config/scoring.yaml `price_start`.
"""

from __future__ import annotations

from datetime import date, timezone

import pandas as pd

from common import clock
from config.settings import load_scoring_config


class InsufficientHistory(ValueError):
    """Too few sessions since the symbol's start date to measure anything."""


def _config() -> dict:
    return load_scoring_config()["price_start"]


def start_date(symbol: str) -> date | None:
    value = _config()["symbols"].get(symbol.strip().upper())
    return None if value is None else date.fromisoformat(str(value))


def trim(symbol: str, prices):
    """`prices` (a frame or series indexed by date) without rows before the start."""
    start = start_date(symbol)
    if start is None or prices.empty:
        return prices
    return prices[pd.DatetimeIndex(prices.index).date >= start]


def finished_sessions(prices) -> int:
    """Rows, less a last one whose session may still be running."""
    from agents.ta_analyst import session_still_open  # it imports this module

    if prices.empty:
        return 0
    now = clock.now(timezone.utc)
    index = pd.DatetimeIndex(prices.index)
    if index.tz is not None:
        still_open = session_still_open(prices, now)
    else:  # a cached copy names no exchange, so today's row is not counted
        still_open = index[-1].date() >= now.date()
    return len(prices) - int(still_open)


def usable(symbol: str, prices):
    """`prices` trimmed, or InsufficientHistory while the symbol is too new."""
    start = start_date(symbol)
    if start is None:
        return prices
    kept = trim(symbol, prices)
    have, need = finished_sessions(kept), _config()["min_sessions"]
    if have < need:
        raise InsufficientHistory(
            f"insufficient history: {have} of {need} sessions since {start.isoformat()}")
    return kept


def warning(symbol: str) -> str:
    """What a report on a listed symbol has to say, or an empty string."""
    start = start_date(symbol)
    if start is None:
        return ""
    return (f"Prices before {start.isoformat()} belong to the earlier company and are not "
            f"used. Yahoo's beta: insufficient history, not shown. Financials, share "
            f"counts and insider filings from before that date describe the earlier "
            f"company.")
