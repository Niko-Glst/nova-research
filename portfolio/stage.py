"""Stage 3b: weekly values, M2, correlations and the rule check.

Runs inside the capture: it reads sources and returns results; the caller writes
the files into the run folder afterwards.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yaml
import yfinance as yf

from common import price_start
from common.rate_limit import get_limiter
from config.settings import ROOT_DIR
from correlations import analysis as correlation_analysis
from correlations import data as correlation_data
from correlations import html as correlation_html
from portfolio import allocation, ecb, factor_stage, forward, performance
from portfolio.book import TYPES, Book
from portfolio.datacheck import fetch_currency
from portfolio.degiro import balances, read_statement

INSTRUMENTS_PATH = ROOT_DIR / "config" / "nova_instruments.yaml"
WINDOWS = (104, 60)  # weeks: the first is the measure, the second shown beside it
CASH_TOLERANCE = 0.05  # DEGIRO leaves cents between its account and flatex


class StageError(ValueError):
    """The portfolio figures cannot be computed without guessing."""


@dataclass
class Portfolio:
    summary: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)  # name -> content
    frozen_close: str = ""  # the close today's weights belong to
    weights: dict[str, float] = field(default_factory=dict)


def fetch_bars(symbol: str, start: str) -> pd.DataFrame:
    """Daily Low, High, Close and splits, indexed by the exchange's own date."""
    get_limiter("yfinance").wait()
    bars = yf.Ticker(symbol).history(start=start, auto_adjust=False)
    if bars is None or bars.empty:
        raise StageError(f"{symbol}: no price history")
    index = pd.DatetimeIndex(bars.index)
    bars.index = (index.tz_localize(None) if index.tz is not None else index).normalize()
    return price_start.trim(symbol, bars[~bars.index.duplicated(keep="last")])


def fetch_total_return(symbol: str, start: str) -> pd.Series:
    """Daily dividend-adjusted closes (Yahoo's Adj Close)."""
    bars = fetch_bars(symbol, start)
    if "Adj Close" not in bars.columns:
        raise StageError(f"{symbol}: no dividend-adjusted prices")
    return bars["Adj Close"].dropna()


def allocation_test(book: Book, end: pd.Timestamp, config: dict, weights: dict[str, float],
                    history: Callable, rate: Callable) -> dict:
    """The rules of 3c on today's holdings: a universe picked with hindsight."""
    settings = config["allocation"]
    first = end - pd.DateOffset(years=settings["history_years"])
    fridays = pd.date_range(first, end, freq="W-FRI")
    start = (first - timedelta(days=14)).date().isoformat()
    closes = {p.symbol: (p.currency, history(p.symbol, start)) for p in book.positions}
    fx = {}
    for currency in sorted({c for c, _ in closes.values()} - {"EUR"}):
        major, scale = ("GBP", 100.0) if currency == "GBp" else (currency, 1.0)
        fx[currency] = history(f"EUR{major}=X", start) * scale
    returns = allocation.weekly_eur_returns(closes, fx, fridays)
    benchmark = config["benchmark"]
    bench = allocation.weekly_eur_returns(
        {benchmark["symbol"]: (benchmark["currency"], history(benchmark["symbol"], start))},
        fx, fridays)[benchmark["symbol"]]
    annual = rate((first - timedelta(days=14)).date())
    risk_free = performance.weekly_risk_free(annual, returns.index)
    return allocation.evaluate(returns, bench, risk_free, annual, weights, settings)


def correlations_page(symbols: list[str], benchmark: str, end: datetime) -> tuple[str, list[str]]:
    universe = correlation_data.Universe(name="nova_book", symbols=tuple(symbols),
                                         market_proxy=benchmark)
    # An empty cache: a stale cached price must never stand in for today's.
    with tempfile.TemporaryDirectory(prefix="nova-corr-") as cache:
        result = correlation_analysis.run_analysis(
            universe, base="EUR", frequencies=("weekly",), refresh=True, cache_dir=Path(cache),
            end=end.date().isoformat(), evaluate=False)
    return correlation_html.render(result), list(result.notes)


def last_finished_friday(now: datetime, as_of) -> pd.Timestamp:
    """The latest Friday that has closed everywhere (22:00 Amsterdam) and is
    covered by the book."""
    local = now.astimezone(ZoneInfo("Europe/Amsterdam"))
    day = local.date() if local.hour >= 22 else local.date() - timedelta(days=1)
    day = min(day, as_of)
    return pd.Timestamp(day - timedelta(days=(day.weekday() - 4) % 7))


def load_instruments(path: Path) -> dict[str, dict]:
    if not path.exists():
        raise StageError(f"no instrument map at {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def check_statement(book: Book, trades: pd.DataFrame, cash: pd.DataFrame,
                    instruments: dict) -> None:
    """The book and the statement it came from must agree."""
    held = trades[trades["day"] <= pd.Timestamp(book.as_of)]
    quantities = held.groupby("isin")["quantity"].sum()
    open_ = quantities[quantities.abs() > 1e-9]
    ours = {instruments.get(isin, {}).get("symbol") or isin: q for isin, q in open_.items()}
    wanted = {p.symbol: p.quantity for p in book.positions}
    differs = sorted(s for s in set(ours) | set(wanted)
                     if abs(ours.get(s, 0) - wanted.get(s, 0)) > 1e-9)
    money = cash[cash["day"] <= pd.Timestamp(book.as_of)].groupby("currency")["amount"].sum()
    currencies = set(money.index) | set(book.cash)
    off = sorted(c for c in currencies
                 if abs(money.get(c, 0.0) - book.cash.get(c, 0.0)) > CASH_TOLERANCE)
    if differs:
        raise StageError(f"book and statement disagree on the quantity of: {', '.join(differs)}")
    if off:
        raise StageError(f"book and statement disagree on cash in: {', '.join(off)}")


def check_balances(cash: pd.DataFrame, broker: pd.DataFrame, days) -> None:
    """Our running cash must be the broker's own balance on every Friday. Cash
    in a currency the broker states no balance for cannot be checked: it stops."""
    for day in days:
        upto = broker[broker["day"] <= day]
        moved = cash[cash["day"] <= day].groupby("currency")["amount"].sum()
        unstated = sorted(c for c, v in moved.items()
                          if abs(v) > CASH_TOLERANCE and c not in set(upto["currency"]))
        if unstated:
            raise StageError(f"cash on {day.date()} in {', '.join(unstated)} has no balance "
                             "on the statement")
        for currency, rows in upto.groupby("currency"):
            ours = cash.loc[(cash["day"] <= day) & (cash["currency"] == currency), "amount"].sum()
            theirs = rows["balance"].iloc[-1]
            if abs(ours - theirs) > CASH_TOLERANCE:
                raise StageError(f"cash on {day.date()} in {currency} is {ours:.2f} from the "
                                 f"rows but {theirs:.2f} on the statement")


def _todays_weights(book: Book, instruments: dict, closes: dict, fx: dict,
                    values: pd.DataFrame, end: pd.Timestamp) -> dict[str, float]:
    """Each holding's share of the book at `end`, from the same closes as the values."""
    today = values["value"].iloc[-1]
    weights = {}
    for p in book.positions:
        isin = next(i for i, e in instruments.items() if e.get("symbol") == p.symbol)
        currency, series = closes[isin]
        worth = p.quantity * performance.value_asof(series, end, p.symbol)
        if currency != "EUR":
            worth /= performance.value_asof(fx[currency], end, currency)
        weights[p.symbol] = worth / today
    return weights


def run(book: Book, now: datetime, config: dict, instruments_path: Path | None = None,
        bars: Callable = fetch_bars, currency_of: Callable = fetch_currency,
        rate: Callable = ecb.fetch_rate,
        correlate: Callable | None = correlations_page,
        history: Callable | None = fetch_total_return,
        factor_test: Callable | None = factor_stage.run,
        forward_path: Path | None = None) -> Portfolio:
    out = Portfolio()
    instruments = load_instruments(Path(instruments_path or INSTRUMENTS_PATH))
    trades, cash = read_statement(book.statement)
    check_statement(book, trades, cash, instruments)

    end = last_finished_friday(now, book.as_of)
    days = performance.fridays(end, max(WINDOWS) + 1)
    first = days[0]
    check_balances(cash, balances(book.statement), days)
    start = (first - timedelta(days=14)).date().isoformat()

    quantities = trades.groupby("isin")["quantity"].sum()
    in_window = set(trades.loc[(trades["day"] > first) & (trades["day"] <= end), "isin"])
    before = trades[trades["day"] <= first].groupby("isin")["quantity"].sum()
    needed = sorted(in_window | set(before[before.abs() > 1e-9].index))
    current = {p.symbol for p in book.positions}
    unmapped = sorted(set(needed) - set(instruments))
    if unmapped:
        raise StageError(f"instruments not in the map: {', '.join(unmapped)}")

    closes, problems, estimate, unavailable = {}, [], set(), []
    for isin in needed:
        entry = instruments[isin]
        symbol, currency = entry.get("symbol"), entry.get("currency")
        if not symbol:
            if abs(quantities.get(isin, 0)) > 1e-9:
                problems.append(f"{isin}: held now and has no price")
            elif entry.get("estimate") is True:
                estimate.add(isin)
            else:
                unavailable.append(isin)
            continue
        quoted = currency_of(symbol)
        if quoted != currency:
            problems.append(f"{symbol}: Yahoo quotes it in {quoted}, the map says {currency}")
            continue
        listing = bars(symbol, start)
        if "Stock Splits" not in listing.columns:
            problems.append(f"{symbol}: the price history does not say whether it split")
            continue
        splits = listing["Stock Splits"]
        real = performance.unadjust(listing, splits)
        problems += performance.check_listing(isin, trades, real, currency, splits, first)
        closes[isin] = (currency, real["Close"])
    if problems:
        raise StageError("; ".join(problems))

    fx = {}
    for currency in sorted((set(cash["currency"]) | {c for c, _ in closes.values()}
                            | set(trades["currency"])) - {"EUR"}):
        major, scale = ("GBP", 100.0) if currency == "GBp" else (currency, 1.0)
        fx[currency] = bars(f"EUR{major}=X", start)["Close"] * scale

    values = performance.weekly_book(trades, cash, days, closes, fx, frozenset(estimate))
    returns = performance.weekly_returns(values)
    benchmark = config["benchmark"]["symbol"]  # accumulating: its price holds the dividends
    bench_close = bars(benchmark, start)["Close"]
    bench = pd.Series({day: performance.value_asof(bench_close, day, benchmark) for day in days})
    bench = bench.pct_change().dropna()
    annual = rate((first - timedelta(days=14)).date())
    risk_free = performance.weekly_risk_free(annual, days[1:])

    measures = [asdict(performance.m2(returns, bench, risk_free, weeks, values))
                for weeks in WINDOWS]

    money = cash[cash["day"] <= pd.Timestamp(book.as_of)].groupby("currency")["amount"].sum()
    negative_weeks = 0
    for day in days:
        by_currency = cash[cash["day"] <= day].groupby("currency")["amount"].sum()
        total = sum(v if c == "EUR" else v / performance.value_asof(fx[c], day, c)
                    for c, v in by_currency.items() if abs(v) > 0.005)
        negative_weeks += total < -1.0
    rules = {
        "only stocks and ETFs": all(p.type in TYPES for p in book.positions),
        "no negative quantity": all(p.quantity > 0 for p in book.positions),
        "cash not below zero now": bool((money > -CASH_TOLERANCE).all()),
        "Fridays with negative cash in the window": int(negative_weeks),
    }

    if unavailable:
        out.warnings.append(
            f"no price and no consent to estimate: {', '.join(unavailable)}; the measured "
            "window starts after the last week that held one of them")
    if estimate:
        out.warnings.append(f"estimated at the own last trade price: {', '.join(sorted(estimate))}")
    older = int((values["earlier_close"] != "").sum())
    if older:
        out.warnings.append(f"{older} week(s) priced partly from a day before the Friday "
                            "(see weekly.csv)")
    if len(returns) < max(WINDOWS):
        out.warnings.append(f"{len(returns)} usable weeks, fewer than {max(WINDOWS)}")

    tested, weights = None, None
    if history is not None:
        # A failure here is stated; the value, M2 and correlations stand.
        try:
            weights = _todays_weights(book, instruments, closes, fx, values, end)
            tested = allocation_test(book, end, config, weights, history, rate)
            series = tested.pop("series", None)
            if series is not None:
                out.files["allocation.csv"] = pd.DataFrame(series).to_csv(index_label="friday")
        except Exception as exc:  # noqa: BLE001 -- shown as not computed, never filled in
            tested = {"status": f"not computed: {type(exc).__name__}: {exc}", "rules": {}}
            out.warnings.append(f"allocation {tested['status']}")

    decomposition = None
    if history is not None and factor_test is not None:
        # As above: a failure is stated and the other figures stand.
        try:
            decomposition = factor_test(book, returns, values["estimated"], end, history)
            out.files["factors.csv"] = factor_stage.table(decomposition)
            skipped = sorted(s for s, h in decomposition.get("holdings", {}).items()
                             if h["status"].startswith("not computed"))
            if skipped:
                out.warnings.append(f"factors not computed for: {', '.join(skipped)}")
        except Exception as exc:  # noqa: BLE001 -- shown as not computed, never filled in
            decomposition = {"status": f"not computed: {type(exc).__name__}: {exc}"}
            out.warnings.append(f"factors {decomposition['status']}")

    followed = None
    if history is not None:
        try:
            out.weights = weights or _todays_weights(book, instruments, closes, fx, values, end)
            out.frozen_close = str(end.date())
            frozen = forward.load(forward_path)
            if frozen is not None:
                followed = forward.measure(frozen, config["benchmark"],
                                           {p.symbol: p.quantity for p in book.positions},
                                           history)
        except Exception as exc:  # noqa: BLE001 -- shown as not computed, never filled in
            followed = {"status": f"not computed: {type(exc).__name__}: {exc}"}
            out.warnings.append(f"followed weights {followed['status']}")

    table = values.assign(book_return=returns, benchmark_return=bench, risk_free=risk_free)
    out.files["weekly.csv"] = table.to_csv(index_label="friday")
    notes = []
    if correlate is not None:
        page, notes = correlate(sorted(current), benchmark, end.to_pydatetime())
        out.files["correlations.html"] = page
    out.summary = {
        "window_end": str(end.date()), "m2": measures, "rules": rules,
        "benchmark": {k: config["benchmark"].get(k) for k in ("symbol", "name")},
        "estimated": sorted(estimate), "unavailable": unavailable, "allocation": tested,
        "factors": decomposition,
        "forward": followed,
        "correlation_notes": notes,
        "fx_note": "USD holdings carry currency risk; the hedged benchmark does not.",
        "sources": {"prices": "Yahoo", "fx": "Yahoo (values), FRED (correlations)",
                    "risk_free": "ECB 9-month AAA spot"},
    }
    return out
