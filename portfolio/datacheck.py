"""Are the prices and exchange rates for this run there, fresh and in the right currency?

A price is stale when more than `max_missed_sessions` finished sessions of its
exchange are missing (config/pipeline.yaml). Errors stop the run; warnings are
listed with it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import yfinance as yf

from common.rate_limit import get_limiter

BASE = "EUR"
_FX = "=X"
HISTORY_PERIOD = "3mo"


@dataclass(frozen=True)
class Quote:
    symbol: str
    currency: str  # as Yahoo reports it
    last_date: date
    close: float
    missed: int  # finished sessions since last_date


@dataclass
class DataCheck:
    quotes: dict[str, Quote] = field(default_factory=dict)
    fx: dict[str, float] = field(default_factory=dict)  # units of currency per EUR
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_eur(self, amount: float, currency: str) -> float:
        return amount if currency == BASE else amount / self.fx[currency]


def fetch_history(symbol: str):
    get_limiter("yfinance").wait()
    return yf.Ticker(symbol).history(period=HISTORY_PERIOD, auto_adjust=False)


def fetch_currency(symbol: str) -> str | None:
    get_limiter("yfinance").wait()
    return (yf.Ticker(symbol).info or {}).get("currency")


def _calendar(symbol: str, config: dict) -> dict:
    exchanges = config["exchanges"]
    if symbol.endswith(_FX):
        return exchanges[_FX]
    suffix = "." + symbol.rsplit(".", 1)[1] if "." in symbol else ""
    if suffix not in exchanges:
        raise KeyError(f"{symbol}: no exchange calendar for suffix {suffix!r} "
                       "in config/pipeline.yaml")
    return exchanges[suffix]


def _is_session(day: date, calendar: dict) -> bool:
    return day.weekday() < 5 and day not in {_as_date(h) for h in calendar["holidays"]}


def _as_date(value) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def _last_finished_day(calendar: dict, now: datetime) -> date:
    """The latest calendar day whose session could have closed by `now`."""
    local = now.astimezone(ZoneInfo(calendar["timezone"]))
    close = time.fromisoformat(calendar["close"])
    return local.date() if local.time() >= close else local.date() - timedelta(days=1)


def missed_sessions(last: date, symbol: str, now: datetime, config: dict) -> int:
    calendar = _calendar(symbol, config)
    end, day, missed = _last_finished_day(calendar, now), last + timedelta(days=1), 0
    while day <= end:
        missed += _is_session(day, calendar)
        day += timedelta(days=1)
    return missed


def _check_one(symbol: str, now: datetime, config: dict, result: DataCheck,
               history: Callable, expected_currency: str | None,
               currency_of: Callable) -> Quote | None:
    calendar = _calendar(symbol, config)
    bars = history(symbol)
    if bars is None or bars.empty:
        result.errors.append(f"{symbol}: no price history")
        return None
    closes = bars["Close"].dropna()
    # A bar of a session still open is not a close.
    finished = _last_finished_day(calendar, now)
    closes = closes[[stamp.date() <= finished for stamp in closes.index]]
    if closes.empty:
        result.errors.append(f"{symbol}: no finished session in the history")
        return None
    last, close = closes.index[-1].date(), float(closes.iloc[-1])
    if (closes <= 0).any():
        result.errors.append(f"{symbol}: a price of zero or below")
        return None
    currency = expected_currency
    if expected_currency is not None:
        currency = currency_of(symbol)
        if currency != expected_currency:
            result.errors.append(f"{symbol}: Yahoo quotes it in {currency}, "
                                 f"the book says {expected_currency}")
            return None
    missed = missed_sessions(last, symbol, now, config)
    if missed > config["max_missed_sessions"]:
        result.errors.append(f"{symbol}: stale, last close {last}, {missed} sessions missing")
    elif missed:
        result.warnings.append(f"{symbol}: last close {last}, {missed} session missing")
    for stamp, move in closes.pct_change().dropna().items():
        if abs(move) > config["large_move"]:
            result.warnings.append(f"{symbol}: moved {move:+.0%} on {stamp.date()}")
    have = {stamp.date() for stamp in closes.index}
    day, gaps = min(have), []
    while day < last:
        if day not in have and _is_session(day, calendar):
            gaps.append(day)
        day += timedelta(days=1)
    if gaps:
        result.warnings.append(f"{symbol}: {len(gaps)} gap(s) in the history, "
                               f"latest {gaps[-1]}")
    return Quote(symbol, currency or "", last, close, missed)


def check(holdings: dict[str, str], cash_currencies, now: datetime, config: dict,
          history: Callable = fetch_history,
          currency_of: Callable = fetch_currency) -> DataCheck:
    """`holdings` maps each symbol (and the benchmark) to its expected currency."""
    result = DataCheck()
    wanted = {*holdings.values(), *cash_currencies} - {BASE}
    for symbol, expected in holdings.items():
        try:
            quote = _check_one(symbol, now, config, result, history, expected, currency_of)
        except Exception as exc:  # noqa: BLE001 -- reported, and it stops the run
            result.errors.append(f"{symbol}: {type(exc).__name__}: {exc}")
            continue
        if quote:
            result.quotes[symbol] = quote
    for currency in sorted(wanted):
        # Pence are a hundredth of a pound; Yahoo writes them GBp.
        major, scale = ("GBP", 100.0) if currency == "GBp" else (currency, 1.0)
        pair = f"{BASE}{major}{_FX}"
        try:
            quote = _check_one(pair, now, config, result, history, None, currency_of)
        except Exception as exc:  # noqa: BLE001 -- reported, and it stops the run
            result.errors.append(f"{pair}: {type(exc).__name__}: {exc}")
            continue
        if quote:
            result.quotes[pair] = quote
            result.fx[currency] = quote.close * scale
    return result
