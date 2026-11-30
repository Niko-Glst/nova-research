"""Allocation rules walked forward point in time (docs/PIPELINE.md, section 3c).

Pure functions on weekly EUR returns. A rule's weights at Friday t use returns
up to and including t and earn from the week ending t+1. The test is the
deflated Sharpe ratio of the returns above the benchmark and, because the
holdings were picked with hindsight, also above equal weight on the same
holdings; without passing both no weight is shown.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backtests import walk_forward as stats
from portfolio import performance

PERIODS = 52
EQUAL, INVERSE_VOL, SHARPE, CURRENT = ("equal weight", "inverse volatility",
                                       "sharpe weighted", "current weights")
RULES = (EQUAL, INVERSE_VOL, SHARPE, CURRENT)
# Today's weights applied to the past were chosen knowing it: counted as a variant
# tried, never reported.
HINDSIGHT = (CURRENT,)


class AllocationError(ValueError):
    """The walk-forward cannot be run without guessing."""


def weekly_eur_returns(closes: dict[str, tuple[str, pd.Series]], fx: dict[str, pd.Series],
                       fridays: pd.DatetimeIndex) -> pd.DataFrame:
    """Weekly returns in EUR from daily closes. NaN before a holding's first price.

    A Friday takes the last close of its week; `fx` holds units of a currency per
    EUR (pence as pence), so a EUR price is the local price divided by it.
    """
    columns = {}
    for symbol, (currency, daily) in closes.items():
        daily = daily.dropna()
        values = []
        for day in fridays:
            if daily.empty or day < daily.index[0]:
                values.append(np.nan)
                continue
            price = performance.value_asof(daily, day, symbol)
            if currency != "EUR":
                price /= performance.value_asof(fx[currency], day, f"EUR{currency}")
            values.append(price)
        columns[symbol] = pd.Series(values, index=fridays)
    prices = pd.DataFrame(columns)
    return (prices / prices.shift(1) - 1).iloc[1:]


def target_weights(rule: str, window: pd.DataFrame, risk_free: pd.Series,
                   current: dict[str, float], floor: float) -> tuple[pd.Series, bool]:
    """Long-only weights summing to 1, and whether the rule fell back to equal."""
    names = window.columns
    equal = pd.Series(1.0 / len(names), index=names)
    if rule == EQUAL:
        return equal, False
    if rule == INVERSE_VOL:
        inverse = 1.0 / window.std(ddof=1).clip(lower=floor)
        return inverse / inverse.sum(), False
    if rule == SHARPE:
        excess = window.sub(risk_free.reindex(window.index), axis=0)
        score = (excess.mean() / excess.std(ddof=1).clip(lower=floor)).clip(lower=0)
        if score.sum() <= 0:
            return equal, True
        return score / score.sum(), False
    held = pd.Series(current, dtype=float).reindex(names).fillna(0.0)
    if held.sum() <= 0:
        raise AllocationError("none of today's holdings has enough history yet")
    return held / held.sum(), False


def walk(returns: pd.DataFrame, risk_free: pd.Series, rule: str, current: dict[str, float],
         estimation: int, cost: float, floor: float, min_holdings: int) -> dict:
    """Net weekly returns of one rule, rebalanced on the first Friday of a month.

    A holding joins at the first rebalance for which it has `estimation` weeks.
    `cost` is charged on the traded value, sum |target - drifted|, from the first
    week the new weights apply; the first purchase counts as 1.
    """
    out, weights, pending, turnover, fallbacks = {}, None, 0.0, 0.0, 0
    rebalanced = None
    entered: dict[str, str] = {}
    latest = None
    dates = returns.index
    for position, day in enumerate(dates):
        if weights is not None:
            held = weights[weights > 0]
            week = returns.loc[day, held.index]
            if week.isna().any():
                missing = ", ".join(week[week.isna()].index)
                raise AllocationError(f"no return in the week to {day.date()} for {missing}")
            gross = float((held * week).sum())
            out[day] = (1 + gross) * (1 - pending) - 1
            pending = 0.0
            weights = held * (1 + week) / (1 + gross)
        first_of_month = position == 0 or dates[position - 1].month != day.month
        if not first_of_month or position + 1 < estimation:
            continue
        window = returns.iloc[position + 1 - estimation: position + 1]
        eligible = window.columns[window.notna().all()]
        if len(eligible) < min_holdings:
            continue
        target, fell_back = target_weights(rule, window[eligible], risk_free, current, floor)
        for name in eligible:
            entered.setdefault(name, str(day.date()))
        before = weights if weights is not None else pd.Series(dtype=float)
        traded = float(target.sub(before, fill_value=0.0).abs().sum())
        pending = cost * traded
        turnover += traded
        fallbacks += fell_back
        weights = latest = target
        rebalanced = str(day.date())
    series = pd.Series(out, dtype=float)
    return {"returns": series, "turnover_per_year": turnover / len(series) * PERIODS
            if len(series) else float("nan"), "fallbacks": fallbacks, "entered": entered,
            "rebalanced": rebalanced,
            "latest": None if latest is None else latest.round(4).to_dict()}


def describe(returns: pd.Series, risk_free: pd.Series) -> dict:
    growth = (1 + returns).cumprod()
    excess = returns - risk_free.reindex(returns.index)
    peak = growth.cummax().clip(lower=1.0)
    return {"annual_return": float(growth.iloc[-1] ** (PERIODS / len(returns)) - 1),
            "volatility": float(returns.std(ddof=1) * math.sqrt(PERIODS)),
            "sharpe": float(excess.mean() / excess.std(ddof=1) * math.sqrt(PERIODS)),
            "max_drawdown": float((growth / peak - 1).min())}


def evaluate(returns: pd.DataFrame, benchmark: pd.Series, risk_free: pd.Series,
             annual_rate: pd.Series, current: dict[str, float], settings: dict) -> dict:
    """Every rule against the benchmark. `annual_rate` is the ECB rate in percent."""
    rules = settings.get("rules") or RULES
    if len(rules) > settings["trials_declared"]:
        raise AllocationError(f"{len(rules)} variants run but {settings['trials_declared']} "
                              "declared (allocation.trials_declared)")
    cost = settings["cost_bps"] / 10_000
    runs = {rule: walk(returns, risk_free, rule, current, settings["estimation_weeks"], cost,
                       settings["min_weekly_volatility"], settings["min_holdings"])
            for rule in rules}
    weeks = len(next(iter(runs.values()))["returns"])
    if weeks < settings["min_out_of_sample_weeks"]:
        return {"status": "not enough history", "out_of_sample_weeks": weeks,
                "trials": len(rules), "rules": {}}

    index = next(iter(runs.values()))["returns"].index
    bench = benchmark.reindex(index)
    if bench.isna().any():
        raise AllocationError("the benchmark lacks a week of the test period")
    bench = bench.copy()
    bench.iloc[0] = (1 + bench.iloc[0]) * (1 - cost) - 1  # it is bought once too
    rf = risk_free.reindex(index)
    active = {rule: runs[rule]["returns"] - bench for rule in rules}
    # One measure for the trials and the selected series: the Sharpe of the active returns.
    sharpes = np.array([a.mean() / a.std(ddof=1) * math.sqrt(PERIODS) for a in active.values()])
    # Above equal weight on the same holdings, the hindsight in the list cancels out.
    above_equal = {rule: runs[rule]["returns"] - runs[EQUAL]["returns"]
                   for rule in rules if rule != EQUAL}
    # Every variant tried counts, equal weight too: it is 0 above itself.
    equal_sharpes = np.array([0.0] + [a.mean() / a.std(ddof=1) * math.sqrt(PERIODS)
                                      for a in above_equal.values()])

    results, shown = {}, {}
    for number, rule in enumerate(rules):
        if rule in HINDSIGHT:
            continue
        run = runs[rule]
        series = run["returns"]
        dsr = stats.deflated_sharpe(active[rule].to_numpy(), sharpes, PERIODS)
        difference = stats.sharpe_difference_test(
            (series - rf).to_numpy(), (bench - rf).to_numpy(), PERIODS)
        against_equal = None
        if rule != EQUAL:
            against_equal = float(stats.deflated_sharpe(
                above_equal[rule].to_numpy(), equal_sharpes, PERIODS))
        bar = settings["min_deflated_sharpe"]
        passes = bool(dsr >= bar and against_equal is not None and against_equal >= bar)
        results[rule] = {**describe(series, rf), "active_sharpe": float(sharpes[number]),
                         "deflated_sharpe": float(dsr), "p_value": difference.p_value,
                         "deflated_sharpe_vs_equal": against_equal,
                         "turnover_per_year": run["turnover_per_year"],
                         "fallbacks": run["fallbacks"],
                         "passes": passes}
        if passes:
            shown[rule] = run["latest"]
    asof = [annual_rate[:day].iloc[-1] for day in index]
    first = next(iter(runs.values()))
    return {"status": "tested", "out_of_sample_weeks": weeks, "start": str(index[0].date()),
            "end": str(index[-1].date()), "trials": len(rules),
            "not_shown": [r for r in rules if r in HINDSIGHT],
            "negative_rate_weeks": int(sum(r < 0 for r in asof)),
            "benchmark": describe(bench, rf), "rules": results, "weights": shown,
            "entered": first["entered"], "rebalanced": first["rebalanced"],
            "series": {**{r: runs[r]["returns"] for r in results},
                                                    "benchmark": bench}}
