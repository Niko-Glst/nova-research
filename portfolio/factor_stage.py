"""The factor stage: the book and each holding against the factors."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta

import pandas as pd

from correlations import fred
from portfolio import factors, french, performance
from portfolio.book import Book

YEARS = 5
BONFERRONI_LEVEL = 0.05
# FRED series on the allowlist, and whether it quotes USD per unit of the currency.
FX_SERIES = {"EUR": ("DEXUSEU", True), "GBP": ("DEXUSUK", True), "CHF": ("DEXSZUS", False),
             "HKD": ("DEXHKUS", False)}


def usd_rates(currency: str, fridays: pd.DatetimeIndex, series: Callable) -> pd.Series | None:
    """USD per unit on each Friday from FRED, None without an allowlisted series."""
    major = "GBP" if currency == "GBp" else currency
    if major not in FX_SERIES:
        return None
    name, usd_per = FX_SERIES[major]
    daily = series(f"FRED:{name}")["Close"]
    daily = daily if usd_per else 1.0 / daily
    # The scale of pence cancels in returns.
    return pd.Series({day: performance.value_asof(daily, day, name) for day in fridays
                      if day >= daily.index[0]})


def _usd_returns(closes: pd.Series, currency: str, fridays: pd.DatetimeIndex,
                 series: Callable) -> pd.Series | None:
    """Weekly USD returns from daily dividend-adjusted closes in `currency`."""
    values = {day: performance.value_asof(closes, day, "price") for day in fridays
              if day >= closes.index[0]}
    returns = pd.Series(values).pct_change().dropna()
    if currency == "USD":
        return returns
    rates = usd_rates(currency, fridays, series)
    return None if rates is None else factors.to_usd(returns, rates)


def run(book: Book, book_returns: pd.Series, estimated: pd.Series,
        end: pd.Timestamp, history: Callable, daily_factors: Callable = french.fetch_daily,
        series: Callable = fred.fetch_fred_series) -> dict:
    """`book_returns` are the book's weekly EUR returns up to `end`.

    A holding whose dividend-adjusted history cannot be had is shown as not
    computed and left out of the family of tests; the book and the other holdings
    stand, as the book's returns come from the unadjusted closes. (A holding with
    no price bars at all stops the portfolio stage before this one.) A failure of
    the factor files or the exchange rates fails the whole decomposition.
    """
    daily, source = daily_factors()
    fridays = pd.date_range(end - pd.DateOffset(years=YEARS), end, freq="W-FRI")
    weekly, dropped = factors.weekly_factors(daily, fridays)
    if weekly.empty:
        raise french.FrenchError("the factor files cover none of the window")
    covered = fridays[fridays <= weekly.index[-1]]
    start = (covered[0] - timedelta(days=14)).date().isoformat()

    holdings, unsupported = {}, []
    for position in book.positions:
        try:
            closes = history(position.symbol, start)
            if closes.empty:
                raise ValueError(f"{position.symbol}: no price history")
        except (ValueError, OSError) as exc:  # no usable data, or the request failed
            holdings[position.symbol] = {"status": f"not computed: {exc}", "weeks": 0}
            continue
        returns = _usd_returns(closes, position.currency, covered, series)
        if returns is None:
            unsupported.append(position.symbol)
            holdings[position.symbol] = {
                "status": f"not computed: no FRED series for {position.currency}", "weeks": 0}
            continue
        holdings[position.symbol] = {**factors.regress(returns, weekly), "type": position.type}

    rates = usd_rates("EUR", pd.date_range(book_returns.index[0] - timedelta(days=7), end,
                                           freq="W-FRI"), series)
    actual = factors.to_usd(book_returns, rates)
    used = actual.index.intersection(weekly.index)
    # A week's return rests on an estimate if either of its two values does.
    marked = estimated.fillna(0) > 0
    tainted = marked | marked.shift(1, fill_value=False)
    clean = actual[~tainted.reindex(actual.index, fill_value=False).astype(bool)]
    tested = sum(1 for h in holdings.values() if h["status"] == "ok")
    return {
        "status": "ok", "source": {**source, "fx": "FRED daily"},
        "factors_through": str(weekly.index[-1].date()),
        "weeks_dropped_missing": dropped,
        "book_weeks_after_factor_data": int((actual.index > weekly.index[-1]).sum()),
        "book_estimated_weeks": int((estimated.reindex(used).fillna(0) > 0).sum()),
        "book": factors.regress(actual, weekly),
        # Shown beside the book even when short: the p-values then say how little it shows.
        "book_without_estimates": factors.regress(clean, weekly, factors.FLOOR_WEEKS),
        "holdings": holdings, "holdings_tested": tested,
        "bonferroni_alpha": BONFERRONI_LEVEL / tested if tested else None,
        "not_converted": unsupported,
    }


def table(result: dict) -> str:
    """One CSV row per subject."""
    rows = {"book (actual)": result["book"],
            "book without estimated weeks": result["book_without_estimates"],
            **result["holdings"]}
    out = []
    for name, r in rows.items():
        row = {"subject": name, "status": r["status"], "weeks": r.get("weeks")}
        if r["status"] == "ok":
            alpha = r["alpha"]
            row.update(alpha_a_year=alpha["times_52"],
                       alpha_standard_error_a_year=alpha["standard_error_times_52"],
                       alpha_p=alpha["p"])
            row["adjusted_r_squared"] = r["adjusted_r_squared"]
            for factor, beta in r["betas"].items():
                row[f"beta_{factor}"] = beta["value"]
                row[f"p_{factor}"] = beta["p"]
        out.append(row)
    return pd.DataFrame(out).to_csv(index=False)
