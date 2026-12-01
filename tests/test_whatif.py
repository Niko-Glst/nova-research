"""What-if simulations: the arithmetic by hand, and kept apart from every report."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import whatif as cli
from common import run_mode
from config.settings import ROOT_DIR
from portfolio import whatif


def _daily(values, start="2026-01-05"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def _day(text):
    return pd.Timestamp(text)


class TestFlows:
    def test_units_by_hand(self):
        series = _daily([10, 10, 20, 20, 25])  # 5-9 January
        got = whatif.replay_flows([(_day("2026-01-05"), 100.0), (_day("2026-01-07"), 100.0)],
                                  series, _day("2026-01-09"))
        assert got == {"end_value": pytest.approx((10 + 5) * 25), "short": 0.0}

    def test_money_on_a_weekend_buys_at_the_next_close(self):
        series = _daily([10, 10, 10, 10, 10, 20, 40])
        got = whatif.replay_flows([(_day("2026-01-10"), 100.0)], series, _day("2026-01-13"))
        assert got["end_value"] == pytest.approx(5 * 40)

    def test_a_withdrawal_larger_than_the_value_is_reported_not_negative(self):
        series = _daily([10, 10, 5, 5, 5])
        got = whatif.replay_flows([(_day("2026-01-05"), 100.0), (_day("2026-01-07"), -80.0)],
                                  series, _day("2026-01-09"))
        assert got["end_value"] == 0.0 and got["short"] == pytest.approx(30.0)

    def test_money_before_the_series_stops(self):
        with pytest.raises(whatif.WhatIfError, match="starts later"):
            whatif.replay_flows([(_day("2025-01-01"), 1.0)], _daily([1, 1]), _day("2026-01-06"))

    def test_the_yearly_rate(self):
        flows = [(_day("2025-01-01"), 100.0)]
        got = whatif.money_weighted_return(flows, 110.0, _day("2026-01-01"))
        assert got == pytest.approx(0.10, abs=0.001)


class TestMix:
    def test_a_missing_holding_is_spread_over_the_rest_and_shown(self):
        returns = pd.DataFrame({"A": [0.1, 0.1], "B": [np.nan, 0.3]},
                               index=pd.date_range("2026-01-02", periods=2, freq="W-FRI"))
        mix, coverage = whatif.weekly_mix(returns, {"A": 0.5, "B": 0.5})
        assert mix.round(4).tolist() == [0.1, 0.2] and coverage.tolist() == [0.5, 1.0]

    def test_bought_and_held_by_hand(self):
        prices = pd.DataFrame({"A": [1.0, 2.0, 1.0], "B": [1.0, 1.0, 1.0]},
                              index=pd.date_range("2026-01-02", periods=3, freq="W-FRI"))
        got = whatif.bought_and_held(prices, {"A": 0.5, "B": 0.5}, _day("2026-01-02"),
                                     _day("2026-01-16"))
        # Worth 1, then 1.5, then 1 again.
        assert got["return"] == pytest.approx(0.0)
        assert got["worst_fall"] == pytest.approx(1 / 1.5 - 1)

    def test_no_price_at_the_start_is_not_available(self):
        prices = pd.DataFrame({"A": [np.nan, 1.0]},
                              index=pd.date_range("2026-01-02", periods=2, freq="W-FRI"))
        got = whatif.bought_and_held(prices, {"A": 1.0}, _day("2026-01-02"), _day("2026-01-09"))
        assert got == {"status": "niet beschikbaar", "missing": ["A"]}

    def test_a_proxy_joins_returns_not_prices(self):
        index = pd.date_range("2026-01-02", periods=3, freq="W-FRI")
        own = pd.Series([np.nan, 0.2, 0.3], index)
        got = whatif.splice(own, pd.Series([0.1, 0.9, 0.9], index), index[1])
        assert got.tolist() == [0.1, 0.2, 0.3]


class TestYearAhead:
    returns = pd.Series(np.random.default_rng(0).normal(0.003, 0.02, 150))

    def test_the_same_seed_gives_the_same_answer(self):
        assert whatif.year_ahead(self.returns, paths=500) == whatif.year_ahead(self.returns,
                                                                               paths=500)

    def test_the_replaced_mean_is_exact(self):
        shifted = whatif.shift_mean(self.returns, 0.001)
        assert np.log1p(shifted).mean() == pytest.approx(0.001)

    def test_too_few_weeks_stops(self):
        with pytest.raises(whatif.WhatIfError, match="104"):
            whatif.year_ahead(self.returns.head(50))


class TestKeptApart:
    def test_no_report_imports_it(self):
        code = ("import sys, pipeline, desk_note, portfolio.run, portfolio.desk_note, evals.run;"
                "print('portfolio.whatif' in sys.modules)")
        done = subprocess.run([sys.executable, "-c", code], cwd=ROOT_DIR, capture_output=True,
                              text=True, check=True, timeout=120)
        assert done.stdout.strip() == "False"

    def test_the_output_is_private(self):
        assert cli.OUTPUT_DIR.is_relative_to(ROOT_DIR / "data" / "book")
        assert "data/book/" in (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")

    def test_a_replay_writes_nothing(self, tmp_path):
        with run_mode.replaying(), pytest.raises(run_mode.ReplayWriteError):
            cli.write({}, tmp_path / "x")
        assert not (tmp_path / "x").exists()

    def test_the_page_warns_about_hindsight(self):
        one = {"percentiles": dict.fromkeys(whatif.PERCENTILES, 0.1), "chance_of_loss": 0.2,
               "chance_of_fall_20": 0.1}
        held = ({"status": "niet beschikbaar", "missing": ["A"]}, {})
        page = whatif.page({
            "end": "2026-11-27", "real": {"end_value": 10.0, "xirr": 0.1},
            "flows": {"Index": {"end_value": 9.0, "xirr": float("nan"), "short": 2.0}},
            "held": {5: held}, "ahead": {"x": one}, "sample_weeks": 150, "proxies": [],
            "coverage_min": 0.8})
        for words in ("achteraf kijken", "niet beschikbaar (A)", "opname groter", "80%",
                      "onbekend"):
            assert words in page, words


def test_collect_puts_the_inputs_together(monkeypatch, tmp_path):
    from datetime import date
    from types import SimpleNamespace

    days = pd.bdate_range("2016-11-01", "2026-11-27")
    prices = {"AAA.AS": pd.Series(10.0, days), "BBB": pd.Series(20.0, days),
              "IWDE.AS": pd.Series(5.0, days), "EURUSD=X": pd.Series(2.0, days)}
    book = SimpleNamespace(
        statement=tmp_path / "s.csv", as_of=date(2026, 11, 25), cash={"EUR": 5.0, "USD": 4.0},
        positions=[SimpleNamespace(symbol="AAA.AS", currency="EUR", quantity=3.0),
                   SimpleNamespace(symbol="BBB", currency="USD", quantity=1.0)])
    cash = pd.DataFrame({
        "day": pd.to_datetime(["2024-01-02", "2026-11-23", "2026-11-26"]),
        "currency": ["EUR", "USD", "EUR"], "amount": [40.0, 6.0, 1000.0],
        "external": [True, True, True]})
    monkeypatch.setattr(cli, "load_book", lambda: book)
    monkeypatch.setattr(cli, "read_statement", lambda path: (None, cash))
    monkeypatch.setattr(cli, "PROXY_PATH", tmp_path / "none.yaml")
    monkeypatch.setattr(cli, "LIMITS_PATH", tmp_path / "limits.yaml")
    (tmp_path / "limits.yaml").write_text("max_fall: 0.5\nmax_day_loss: 0.1\n", encoding="utf-8")
    for n, symbol in enumerate(("AAA.AS", "BBB")):
        moves = np.random.default_rng(n).normal(0, 0.005, len(days))
        level = pd.Series(np.cumprod(1 + moves), days)
        prices[symbol] = prices[symbol] * level / level[:"2026-11-25"].iloc[-1]
    result = cli.collect(history=lambda symbol, start: prices[symbol],
                         rate=lambda start: pd.Series(3.0, pd.bdate_range(start, periods=60)),
                         today=date(2026, 11, 29))
    # 3 x 10 + 20 / 2, plus cash 5 + 4 / 2
    assert result["real"]["end_value"] == pytest.approx(47.0)
    # The deposit after the book's date is not part of it: 40 + 6 / 2 went in.
    index = result["flows"]["Alles in de wereldindex"]
    assert index["end_value"] == pytest.approx(43.0)
    assert result["end"] == "2026-11-25" and result["sample_weeks"] > 104
    assert result["limits"]["day"]["end"] == "2026-11-25"
    assert set(result["risk"]["holdings"]) == {"AAA.AS", "BBB"}
    assert "Waar zit het risico" in whatif.page(result)


class TestRisk:
    def test_the_parts_of_the_risk_add_to_one(self):
        rng = np.random.default_rng(1)
        a = rng.normal(0, 0.02, 200)
        returns = pd.DataFrame({"A": a, "B": rng.normal(0, 0.01, 200), "C": -a})
        got = whatif.risk_shares(returns, {"A": 0.5, "B": 0.3, "C": 0.2})
        parts = got["holdings"]
        assert sum(p["risk_share"] for p in parts.values()) == pytest.approx(1.0)
        assert parts["C"]["risk_share"] < 0  # it moves against the rest
        assert got["correlations"].loc["A", "C"] == pytest.approx(-1.0)

    def test_days_over_the_limit_by_hand(self):
        levels = pd.DataFrame({"A": [100.0, 88.0, 99.0], "B": [100.0, 100.0, 100.0]},
                              index=pd.bdate_range("2026-01-05", periods=3))
        got = whatif.day_limits(whatif.daily_returns(levels), {"A": 0.5, "B": 0.5}, 0.05)
        assert got["days"] == 2 and got["breaches"] == 1
        assert got["worst_day"] == pytest.approx(-0.06)
        assert got["worst_fall"] == pytest.approx(-0.06)
        assert got["holdings"]["A"]["breaches"] == 1 and got["holdings"]["B"]["breaches"] == 0

    def test_a_closed_market_shows_the_move_the_next_day(self):
        levels = pd.DataFrame({"A": [10.0, np.nan, 11.0], "B": [1.0, 1.0, 1.0]},
                              index=pd.bdate_range("2026-01-05", periods=3))
        assert whatif.daily_returns(levels)["A"].tolist()[1:] == pytest.approx([0.0, 0.1])

    def test_a_day_only_the_proxy_traded_stays_in(self):
        first, monday, tuesday, wednesday = pd.bdate_range("2026-01-02", periods=4)
        own = pd.DataFrame({"A": [np.nan, 0.0, 0.01], "B": [np.nan, 0.0, 0.0]},
                           index=[first, monday, wednesday])
        proxy = pd.Series([np.nan, 0.0, -0.2, 0.0], index=[first, monday, tuesday, wednesday])
        days = own.index.union(proxy.index)
        daily = own.apply(whatif.on_days, days=days)
        daily["A"] = whatif.splice(daily["A"], whatif.on_days(proxy, days), wednesday)
        got = whatif.day_limits(daily, {"A": 0.5, "B": 0.5}, 0.05)
        assert got["days"] == 3 and got["breaches"] == 1
        assert got["worst_day_on"] == str(tuesday.date())
        assert pd.isna(daily.loc[first]).all()

    def test_the_odds_read_both_ways(self):
        returns = pd.Series(np.random.default_rng(2).normal(0.0, 0.05, 200))
        got = whatif.limit_odds(returns, 0.2, paths=2000)
        assert 0 < got["at_the_end"] <= got["on_the_way"] < 1

    @pytest.mark.parametrize("text", ["max_fall: 30", "max_fall: '0.3'", "other: 0.1",
                                      "- 0.1", "30"])
    def test_a_wrong_limit_stops(self, tmp_path, text):
        path = tmp_path / "limits.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(whatif.WhatIfError):
            cli.load_limits(path)

    def test_no_limits_file_is_no_limits(self, tmp_path):
        assert cli.load_limits(tmp_path / "none.yaml") == {}

    def test_an_old_book_is_refused(self, monkeypatch):
        from datetime import date
        from types import SimpleNamespace

        book = SimpleNamespace(statement="s", positions=[1], as_of=date(2026, 1, 1))
        monkeypatch.setattr(cli, "load_book", lambda: book)
        with pytest.raises(whatif.WhatIfError, match="newer statement"):
            cli.collect(today=date(2026, 11, 29))

    def test_the_limits_stay_private(self):
        assert cli.LIMITS_PATH.is_relative_to(ROOT_DIR / "data" / "book")
