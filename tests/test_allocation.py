"""Stage 3c: point-in-time weights, costs, drift, the test and what it shows."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from backtests import walk_forward as stats
from portfolio import allocation, run_index

SETTINGS = {"trials_declared": 4, "estimation_weeks": 20, "min_out_of_sample_weeks": 10,
            "min_holdings": 2, "cost_bps": 10, "min_weekly_volatility": 0.005,
            "min_deflated_sharpe": 0.95}


def _weeks(count):
    return pd.date_range("2022-01-07", periods=count, freq="W-FRI")


def _returns(count=80, names=("A", "B"), seed=0):
    values = np.random.default_rng(seed).normal(0.002, 0.02, (count, len(names)))
    return pd.DataFrame(values, index=_weeks(count), columns=list(names))


def _walk(returns, rule=allocation.INVERSE_VOL, cost=0.0, current=None):
    zero = pd.Series(0.0, index=returns.index)
    return allocation.walk(returns, zero, rule, current or {"A": 0.5, "B": 0.5},
                           SETTINGS["estimation_weeks"], cost, 0.005, 2)


class TestWeights:
    def test_inverse_volatility_by_hand(self):
        window = pd.DataFrame({"A": [0.02, -0.02] * 5, "B": [0.04, -0.04] * 5},
                              index=_weeks(10))
        weights, _ = allocation.target_weights(allocation.INVERSE_VOL, window,
                                               window["A"] * 0, {}, 0.005)
        assert weights.round(4).tolist() == [0.6667, 0.3333]

    def test_a_near_zero_volatility_is_floored(self):
        window = pd.DataFrame({"A": [0.0] * 10, "B": [0.01, -0.01] * 5}, index=_weeks(10))
        weights, _ = allocation.target_weights(allocation.INVERSE_VOL, window,
                                               window["A"], {}, 0.005)
        assert weights["A"] < 0.75

    def test_sharpe_weights_fall_back_to_equal(self):
        window = _returns(20) - 0.1
        weights, fell_back = allocation.target_weights(allocation.SHARPE, window,
                                                       window["A"] * 0, {}, 0.005)
        assert fell_back and weights.tolist() == [0.5, 0.5]


class TestPointInTime:
    def test_later_returns_do_not_change_earlier_results(self):
        returns = _returns()
        changed = returns.copy()
        changed.iloc[50:] *= 3
        first, second = _walk(returns)["returns"], _walk(changed)["returns"]
        before = returns.index[:50]
        pd.testing.assert_series_equal(first.reindex(before).dropna(),
                                       second.reindex(before).dropna())

    def test_the_week_of_the_decision_is_used_and_not_earned(self):
        returns = _returns(24)
        # The first decision falls on the first Friday of a month with 20 weeks behind it.
        decision = next(i for i in range(19, 24)
                        if returns.index[i - 1].month != returns.index[i].month)
        result = _walk(returns.iloc[: decision + 1])
        assert result["returns"].empty and result["latest"] is not None
        changed = returns.iloc[: decision + 1].copy()
        changed.iloc[decision, 0] = 0.5
        assert _walk(changed)["latest"] != result["latest"]

    def test_the_first_purchase_is_charged_once(self):
        returns = _returns()
        free, paid = _walk(returns, allocation.EQUAL), _walk(returns, allocation.EQUAL, 0.01)
        first = paid["returns"].index[0]
        assert paid["returns"][first] == pytest.approx((1 + free["returns"][first]) * 0.99 - 1)

    def test_a_holding_joins_once_it_has_the_history(self):
        returns = _returns(80, ("A", "B", "C"))
        returns.iloc[:30, 2] = np.nan
        entered = _walk(returns, allocation.EQUAL)["entered"]
        assert entered["C"] > entered["A"]

    def test_a_missing_week_after_joining_stops(self):
        returns = _returns()
        returns.iloc[60, 0] = np.nan
        with pytest.raises(allocation.AllocationError, match="no return"):
            _walk(returns)


class TestEvaluate:
    def _evaluate(self, returns, settings=SETTINGS, benchmark=None):
        zero = pd.Series(0.0, index=returns.index)
        bench = returns.mean(axis=1) * 0 if benchmark is None else benchmark
        rate = pd.Series([-0.5, 2.0], index=pd.to_datetime(["2021-01-01", "2022-10-07"]))
        return allocation.evaluate(returns, bench, zero, rate, {"A": 0.5, "B": 0.5}, settings)

    def test_beating_the_index_alone_shows_no_weight(self):
        # Both holdings climb far above a flat index, but no rule beats equal weight.
        result = self._evaluate(_returns(200) + 0.01)
        assert result["rules"][allocation.EQUAL]["deflated_sharpe"] > 0.95
        assert not result["weights"] and result["negative_rate_weeks"] > 0
        assert allocation.CURRENT not in result["rules"] and result["trials"] == 4
        assert allocation.CURRENT not in result["series"]
        assert result["not_shown"] == [allocation.CURRENT]

    def test_a_passing_rule_shows_its_weights(self):
        # A bar of 0 opens the gate: the only path that shows a weight.
        result = self._evaluate(_returns(200) + 0.01, {**SETTINGS, "min_deflated_sharpe": 0.0})
        assert set(result["weights"]) == {allocation.INVERSE_VOL, allocation.SHARPE}
        page = run_index._allocation(result, "")
        assert "passes" in page and "A " in page and "%" in page
        assert "no weight is recommended" not in page

    def test_more_variants_than_declared_stops(self):
        with pytest.raises(allocation.AllocationError, match="declared"):
            self._evaluate(_returns(), {**SETTINGS, "trials_declared": 3})

    def test_too_little_history_is_a_result(self):
        result = self._evaluate(_returns(30))
        assert result["status"] == "not enough history"
        assert "No weight is recommended" in run_index._allocation(result, "")

    def test_the_index_table_renders(self):
        result = self._evaluate(_returns(120))
        page = run_index._allocation(result, "currency note")
        assert "no weight is recommended" in page and "currency note" in page


class TestEuroReturns:
    def test_a_dollar_price_is_divided_by_dollars_per_euro(self):
        days = pd.bdate_range("2022-01-03", periods=10)
        price = pd.Series(100.0, index=days)
        fx = pd.Series([1.0] * 5 + [1.25] * 5, index=days)  # the euro gains 25%
        got = allocation.weekly_eur_returns(
            {"X": ("USD", price)}, {"USD": fx}, pd.date_range("2022-01-07", periods=2,
                                                              freq="W-FRI"))
        assert got["X"].iloc[0] == pytest.approx(-0.2)

    def test_pence_scaling_cancels_in_returns(self):
        days = pd.bdate_range("2022-01-03", periods=10)
        price = pd.Series([200.0] * 5 + [220.0] * 5, index=days)
        got = allocation.weekly_eur_returns(
            {"X": ("GBp", price)}, {"GBp": pd.Series(90.0, index=days)},
            pd.date_range("2022-01-07", periods=2, freq="W-FRI"))
        assert got["X"].iloc[0] == pytest.approx(0.1)


class TestPeriodsKeyword:
    def test_the_default_is_unchanged_and_weekly_differs_only_in_scale(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(0.001, 0.01, 300), rng.normal(0.0, 0.01, 300)
        daily = stats.sharpe_difference_test(a, b)
        weekly = stats.sharpe_difference_test(a, b, 52)
        assert daily == stats.sharpe_difference_test(a, b, 252)
        assert weekly.difference == pytest.approx(daily.difference * math.sqrt(52 / 252))
        assert weekly.p_value == daily.p_value
        trials = np.array([0.1, 0.5, 0.9])
        assert stats.deflated_sharpe(a, trials) == stats.deflated_sharpe(a, trials, 252)
