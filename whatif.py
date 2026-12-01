"""Simulate "what if" on your own portfolio. Private output under data/book/.

Needs a book with a statement (python import_statement.py).
Applying today's weights to the past is hindsight; the page says so.
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yaml

from common import run_mode
from common.files import atomic_write_text
from config.settings import ROOT_DIR, load_pipeline_config
from portfolio import allocation, ecb, stage, whatif
from portfolio.book import load_book
from portfolio.degiro import read_statement

OUTPUT_DIR = ROOT_DIR / "data" / "book" / "simulations"
# Private, optional: {symbol: {proxy: SYMBOL, until: YYYY-MM-DD}}
PROXY_PATH = ROOT_DIR / "data" / "book" / "simulation_proxies.yaml"
# Private, optional: {max_fall: 0.25, max_day_loss: 0.04}, each a share.
LIMITS_PATH = ROOT_DIR / "data" / "book" / "risk_limits.yaml"
# Holdings are valued with dividend-adjusted closes, which move away from the
# real price of a past day as later dividends arrive.
MAX_BOOK_AGE_DAYS = 31
YEARS = (1, 3, 5)
HISTORY_YEARS = 10


def _eur_daily(closes: pd.Series, currency: str, fx: dict[str, pd.Series]) -> pd.Series:
    if currency == "EUR":
        return closes.dropna()
    rate = fx[currency].reindex(closes.index, method="ffill")
    return (closes / rate).dropna()


def _at(series: pd.Series, day: pd.Timestamp, what: str) -> float:
    """The latest value on or before `day`."""
    upto = series[:day].dropna()
    if upto.empty:
        raise whatif.WhatIfError(f"{what}: no value on or before {day.date()}")
    return float(upto.iloc[-1])


def _per_eur(currency: str, day: pd.Timestamp, fx: dict) -> float:
    return 1.0 if currency == "EUR" else _at(fx[currency], day, f"EUR{currency}")


def load_limits(path: Path) -> dict[str, float]:
    """The owner's own limits; absent file, no limits. A wrong value stops."""
    if not path.exists():
        return {}
    limits = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(limits, dict):
        raise whatif.WhatIfError(f"{path.name}: write each limit as `name: share`")
    for name, value in limits.items():
        if name not in ("max_fall", "max_day_loss") or not isinstance(value, float) \
                or not 0 < value < 1:
            raise whatif.WhatIfError(f"{path.name}: {name} must be a share such as 0.05")
    return limits


def collect(history=stage.fetch_total_return, rate=ecb.fetch_rate,
            today: date | None = None) -> dict:
    """Run every scenario. `history(symbol, start)` gives adjusted daily closes."""
    book = load_book()
    if book.statement is None:
        raise whatif.WhatIfError("the book names no broker statement")
    if not book.positions:
        raise whatif.WhatIfError("the book holds no positions")
    if ((today or date.today()) - book.as_of).days > MAX_BOOK_AGE_DAYS:
        raise whatif.WhatIfError(f"the book is of {book.as_of}: import a newer statement")
    limits = load_limits(LIMITS_PATH)
    proxies = yaml.safe_load(PROXY_PATH.read_text(encoding="utf-8")) if PROXY_PATH.exists() else {}
    proxies = {s: e for s, e in (proxies or {}).items()
               if s in {p.symbol for p in book.positions}}
    # Everything is measured on the book's own date, so its holdings and cash
    # are exactly those the money in and out led to.
    end = pd.Timestamp(book.as_of)
    currencies = {p.symbol: p.currency for p in book.positions}
    benchmark = load_pipeline_config()["benchmark"]
    first = end - pd.DateOffset(years=HISTORY_YEARS)
    start = (first - timedelta(days=14)).date().isoformat()
    fridays = pd.date_range(first, end, freq="W-FRI")

    _, cash = read_statement(book.statement)
    external = cash[cash["external"]]
    needed = (set(currencies.values()) | set(external["currency"]) | set(book.cash)
              | {e["currency"] for e in proxies.values() if "currency" in e})
    fx = {}
    for currency in sorted(needed - {"EUR"}):
        major, scale = ("GBP", 100.0) if currency == "GBp" else (currency, 1.0)
        fx[currency] = history(f"EUR{major}=X", start).dropna() * scale

    raw = {s: history(s, start) for s in currencies}
    index_raw = history(benchmark["symbol"], start)
    values = {p.symbol: p.quantity * _at(raw[p.symbol], end, p.symbol)
              / _per_eur(p.currency, end, fx) for p in book.positions}
    weights = {s: v / sum(values.values()) for s, v in values.items()}
    closes = {s: (currencies[s], raw[s]) for s in currencies}
    returns = allocation.weekly_eur_returns(closes, fx, fridays)
    index = allocation.weekly_eur_returns(
        {benchmark["symbol"]: (benchmark["currency"], index_raw)}, fx, fridays)[benchmark["symbol"]]

    daily = whatif.daily_returns(pd.DataFrame(
        {s: _eur_daily(raw[s], currencies[s], fx) for s in currencies})[:end])
    used = []
    for symbol, entry in proxies.items():
        currency = entry.get("currency", currencies[symbol])
        closes_of_proxy = history(entry["proxy"], start)
        proxy = allocation.weekly_eur_returns(
            {entry["proxy"]: (currency, closes_of_proxy)}, fx, fridays)[entry["proxy"]]
        switch = pd.Timestamp(str(entry["until"]))
        returns[symbol] = whatif.splice(returns[symbol], proxy, switch)
        proxy_daily = whatif.daily_returns(
            _eur_daily(closes_of_proxy, currency, fx)[:end].to_frame("proxy"))["proxy"]
        days = daily.index.union(proxy_daily.index)
        daily = daily.apply(whatif.on_days, days=days)
        daily[symbol] = whatif.splice(daily[symbol], whatif.on_days(proxy_daily, days), switch)
        used.append(f"{symbol}: {entry['proxy']} tot {entry['until']}")

    # Money in and out, in EUR, on the day it moved.
    flows = [(row.day, row.amount / _per_eur(row.currency, row.day, fx))
             for row in external.itertuples() if row.day <= end]
    if not flows:
        raise whatif.WhatIfError("the statement holds no deposits up to the book's date")

    first_flow = min(day for day, _ in flows)

    mix, coverage = whatif.weekly_mix(returns, weights)
    index_daily = _eur_daily(index_raw, benchmark["currency"], fx)
    mix_value = (1 + mix[mix.index >= first_flow - pd.Timedelta(days=7)]).cumprod()
    mix_value = pd.concat([pd.Series([1.0], index=[mix_value.index[0] - pd.Timedelta(days=7)]),
                           mix_value])

    results = {}
    for name, series in (("Alles in de wereldindex", index_daily),
                         ("Alles in je huidige mix (achteraf gekozen)", mix_value)):
        outcome = whatif.replay_flows(flows, series, end)
        outcome["xirr"] = whatif.money_weighted_return(flows, outcome["end_value"], end)
        results[name] = outcome

    cash_value = sum(amount / _per_eur(c, end, fx) for c, amount in book.cash.items())
    real_value = sum(values.values()) + cash_value
    real = {"end_value": real_value,
            "xirr": whatif.money_weighted_return(flows, real_value, end)}

    levels = (1 + returns).cumprod()  # NaN where there was no price
    index_levels = (1 + index).cumprod().to_frame("index")
    held = {}
    for years in YEARS:
        since = end - pd.DateOffset(years=years)
        held[years] = (whatif.bought_and_held(levels, weights, since, end),
                       whatif.bought_and_held(index_levels, {"index": 1.0}, since, end))

    complete = returns[list(weights)].dropna()
    sample, _ = whatif.weekly_mix(complete, weights)
    index_sample = index.reindex(sample.index).dropna()
    annual = rate((end - pd.Timedelta(days=30)).date())[:end]
    if annual.empty:
        raise whatif.WhatIfError("no risk-free rate up to the book's date")
    cash_mean = float(annual.iloc[-1]) / 100 / 52  # continuously compounded, per week
    index_mean = float(pd.Series(index_sample).add(1).apply(math.log).mean())
    ahead = {
        "Zoals je mix het deed (te rooskleurig)": whatif.year_ahead(sample),
        "Gemiddelde van de wereldindex": whatif.year_ahead(
            whatif.shift_mean(sample, index_mean)),
        "Alleen de risicovrije rente": whatif.year_ahead(whatif.shift_mean(sample, cash_mean)),
    }
    tests = None
    if limits:
        tests = {}
        if "max_day_loss" in limits:
            limit = limits["max_day_loss"]
            tests["day"] = {"limit": limit, **whatif.day_limits(daily, weights, limit)}
        if "max_fall" in limits:
            limit = limits["max_fall"]
            samples = {
                "Zoals je mix het deed (te rooskleurig)": sample,
                "Gemiddelde van de wereldindex": whatif.shift_mean(sample, index_mean),
                "Alleen de risicovrije rente": whatif.shift_mean(sample, cash_mean)}
            tests["year"] = {"limit": limit, "odds": {
                name: whatif.limit_odds(s, limit) for name, s in samples.items()}}
    return {"risk": whatif.risk_shares(complete, weights), "limits": tests,
            "end": str(end.date()), "real": real, "flows": results, "held": held,
            "ahead": ahead, "sample_weeks": len(sample), "proxies": used,
            "coverage_min": float(coverage[coverage.index >= first_flow].min())}


def write(result: dict, directory: Path) -> Path:
    run_mode.refuse_in_replay("whatif")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "wat_als.html"
    atomic_write_text(target, whatif.page(result))
    return target


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    run_mode.refuse_in_replay("whatif")
    try:
        result = collect()
    except (whatif.WhatIfError, OSError, ValueError, KeyError) as exc:
        print(f"geen simulatie: {exc}", file=sys.stderr)
        return 1
    print(write(result, OUTPUT_DIR / date.today().isoformat()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
