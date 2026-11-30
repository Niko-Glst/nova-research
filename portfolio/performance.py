"""Weekly Friday values of the book and its M2 (docs/PIPELINE.md, sections 2 and 3b).

Pure functions: prices and rates are passed in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

VOLATILITY_FLOOR = 0.002  # f
CAP = 3.0  # c
MAX_PRICE_AGE = pd.Timedelta(days=7)
# A real trade lies within this of the day's range, else the listing is wrong.
TRADE_TOLERANCE = 0.05
SPLIT_WINDOW = pd.Timedelta(days=7)


class PerformanceError(ValueError):
    """A value or a return cannot be computed without guessing."""


@dataclass(frozen=True)
class M2:
    weeks: int  # weekly returns used
    requested: int
    start: str
    end: str
    m2: float
    book_return: float
    benchmark_return: float
    risk_free_return: float
    book_volatility: float  # weekly, of the excess returns
    benchmark_volatility: float
    estimated_weeks: int = 0  # weeks whose value rests partly on an estimate
    max_estimated_share: float = 0.0


def fridays(end, count: int) -> pd.DatetimeIndex:
    """`count` Fridays ending with the last one on or before `end`."""
    return pd.date_range(end=pd.Timestamp(end).normalize(), periods=count, freq="W-FRI")


def value_asof(series: pd.Series, day: pd.Timestamp, what: str) -> float:
    """The latest value on or before `day`, no older than a week."""
    upto = series[:day].dropna()
    if upto.empty or day - upto.index[-1] > MAX_PRICE_AGE:
        raise PerformanceError(f"{what}: no value in the week up to {day.date()}")
    return float(upto.iloc[-1])


def unadjust(bars: pd.DataFrame, splits: pd.Series) -> pd.DataFrame:
    """Yahoo's prices are split-adjusted; give the ones quoted on the day."""
    factor = pd.Series(1.0, index=bars.index)
    for day, ratio in splits[splits > 0].items():
        factor[factor.index < day] *= ratio
    return bars[["Low", "High", "Close"]].mul(factor, axis=0)


def check_listing(isin: str, trades: pd.DataFrame, bars: pd.DataFrame, currency: str,
                  splits: pd.Series, since: pd.Timestamp) -> list[str]:
    """Does this price history fit the owner's own trades and splits? `bars` unadjusted."""
    problems = []
    own = trades[trades["isin"] == isin]
    for row in own[own["market"] & (own["day"] >= since) & (own["price"] > 0)].itertuples():
        if row.currency != currency:
            problems.append(f"{isin}: traded in {row.currency}, priced in {currency}")
            break
        upto = bars[:row.day]
        if upto.empty or row.day - upto.index[-1] > MAX_PRICE_AGE:
            problems.append(f"{isin}: no price near the trade of {row.day.date()}")
            continue
        low, high = upto["Low"].iloc[-1], upto["High"].iloc[-1]
        if not low * (1 - TRADE_TOLERANCE) <= row.price <= high * (1 + TRADE_TOLERANCE):
            problems.append(f"{isin}: trade of {row.day.date()} at {row.price:g} is outside "
                            f"the day's {low:.2f}-{high:.2f}")

    held = own.groupby("day")["quantity"].sum().cumsum()
    ours = {}
    for day, rows in own[own["split"] & (own["day"] >= since)].groupby("day"):
        bought = rows.loc[rows["quantity"] > 0, "quantity"].sum()
        sold = -rows.loc[rows["quantity"] < 0, "quantity"].sum()
        if bought and sold:
            ours[day] = bought / sold
    theirs = {}
    for day, ratio in splits[(splits > 0) & (splits.index >= since)].items():
        before = held[held.index < day]
        if len(before) and before.iloc[-1] > 1e-9:
            theirs[day] = float(ratio)
    for day, ratio in ours.items():
        if not any(abs(day - other) <= SPLIT_WINDOW and abs(value / ratio - 1) < 0.01
                   for other, value in theirs.items()):
            problems.append(f"{isin}: the statement splits on {day.date()}, the prices do not")
    for day, ratio in theirs.items():
        if not any(abs(day - other) <= SPLIT_WINDOW for other in ours):
            problems.append(f"{isin}: a split on {day.date()} is missing in the statement")
    return problems


def weekly_book(trades: pd.DataFrame, cash: pd.DataFrame, days: pd.DatetimeIndex,
                closes: dict[str, tuple[str, pd.Series]], fx: dict[str, pd.Series],
                estimate: frozenset[str] = frozenset()) -> pd.DataFrame:
    """Per Friday: value in EUR, external flow since the previous one, and its caveats.

    `closes` maps an ISIN to (currency, unadjusted daily closes). An ISIN without
    one is carried at the owner's own last trade price if it is in `estimate`
    (the owner's consent); otherwise that week has no value. `fx` holds units of
    each currency per EUR.
    """

    def to_eur(amount: float, currency: str, day: pd.Timestamp) -> float:
        if currency == "EUR" or amount == 0:
            return amount
        if currency not in fx:
            raise PerformanceError(f"no exchange rate for {currency}")
        return amount / value_asof(fx[currency], day, f"EUR{currency}")

    rows, previous = [], None
    for day in days:
        held = trades[trades["day"] <= day]
        quantities = held.groupby("isin")["quantity"].sum()
        value = estimated = 0.0
        unpriced, older = [], []
        for isin, quantity in quantities.items():
            if abs(quantity) < 1e-9:
                continue
            if quantity < 0:
                raise PerformanceError(f"{isin}: a negative position on {day.date()}")
            if isin in closes:
                currency, series = closes[isin]
                worth = to_eur(quantity * value_asof(series, day, isin), currency, day)
                if series[:day].dropna().index[-1] < day:
                    older.append(isin)
            elif isin in estimate:
                own = held[(held["isin"] == isin) & (held["price"] > 0)]
                if own.empty:
                    raise PerformanceError(f"{isin}: no own trade price to estimate from")
                priced = own.iloc[-1]
                worth = to_eur(quantity * priced["price"], priced["currency"], day)
                estimated += worth
            else:
                unpriced.append(isin)
                continue
            value += worth
        money = cash[cash["day"] <= day].groupby("currency")["amount"].sum()
        value += sum(to_eur(round(amount, 2), currency, day) for currency, amount in money.items())

        flow = weighted = 0.0
        if previous is not None:
            span = (day - previous).days
            period = cash[(cash["day"] > previous) & (cash["day"] <= day) & cash["external"]]
            for row in period.itertuples():
                amount = to_eur(row.amount, row.currency, row.day)
                flow += amount
                # Modified Dietz: the part of the week the money was in the book.
                weighted += amount * (day - row.day).days / span
        rows.append({"day": day, "value": np.nan if unpriced else value, "flow": flow,
                     "weighted_flow": weighted, "estimated": estimated,
                     "unpriced": " ".join(unpriced), "earlier_close": " ".join(older)})
        previous = day
    return pd.DataFrame(rows).set_index("day")


def weekly_returns(book: pd.DataFrame) -> pd.Series:
    """Modified Dietz return per week: deposits and withdrawals are not performance.

    The series starts after the last week without a value, and after the empty
    weeks before the first money.
    """
    unavailable = book["value"].isna()
    if unavailable.any():
        book = book.loc[book.index > unavailable[unavailable].index[-1]]
    funded = book["value"].abs() > 1e-9
    if not funded.any():
        return pd.Series(dtype=float)
    book = book.loc[funded.idxmax():]
    out = {}
    for (_, before), (day, now) in zip(book.iloc[:-1].iterrows(), book.iloc[1:].iterrows(),
                                       strict=True):
        base = before["value"] + now["weighted_flow"]
        if base <= 0:
            raise PerformanceError(f"week to {day.date()}: nothing invested to measure against")
        out[day] = (now["value"] - before["value"] - now["flow"]) / base
    return pd.Series(out, dtype=float)


def weekly_risk_free(annual_percent: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """exp(r/52) - 1 per week: r, the last rate published up to that Friday, is a
    continuously compounded spot rate."""
    return pd.Series({day: math.expm1(value_asof(annual_percent, day, "risk-free rate") / 100 / 52)
                      for day in days}, dtype=float)


def m2(book: pd.Series, benchmark: pd.Series, risk_free: pd.Series, requested: int,
       values: pd.DataFrame | None = None) -> M2:
    """The capped M2 of docs/PIPELINE.md over the last `requested` weekly returns."""
    frame = pd.concat({"book": book, "bench": benchmark, "rf": risk_free}, axis=1)
    frame = frame.dropna().tail(requested)
    if len(frame) < 2:
        raise PerformanceError(f"only {len(frame)} usable week(s)")
    book_total, bench_total, rf_total = (float(np.prod(1 + frame[c]) - 1)
                                         for c in ("book", "bench", "rf"))
    sigma_book = float((frame["book"] - frame["rf"]).std(ddof=1))
    sigma_bench = float((frame["bench"] - frame["rf"]).std(ddof=1))
    excess = book_total - rf_total  # D_T
    if excess == 0:
        value = rf_total
    else:
        ratio = sigma_bench / max(sigma_book, VOLATILITY_FLOOR)
        value = rf_total + excess * max(ratio, (1 / CAP) * (-excess / abs(excess)))
    estimated_weeks, share = 0, 0.0
    if values is not None:
        used = values.reindex(frame.index)
        shares = (used["estimated"] / used["value"]).fillna(0.0)
        estimated_weeks, share = int((used["estimated"] > 0).sum()), float(shares.max())
    return M2(estimated_weeks=estimated_weeks, max_estimated_share=share, weeks=len(frame), requested=requested, start=str(frame.index[0].date()),
              end=str(frame.index[-1].date()), m2=value, book_return=book_total,
              benchmark_return=bench_total, risk_free_return=rf_total,
              book_volatility=sigma_book, benchmark_volatility=sigma_bench)
