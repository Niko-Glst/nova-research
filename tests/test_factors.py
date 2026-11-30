"""Stage 3d: the factor files, weekly compounding, the regression and its stage."""

from __future__ import annotations

import io
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from portfolio import factor_stage, factors, french, run_index
from portfolio.stage import StageError

HEADER = "This file was created for a test.\n\nMissing data are -99.99.\n\n"


def _zip(member, columns, rows, extra=()):
    text = HEADER + "," + ",".join(columns) + "\n" + "".join(
        f"{day},{','.join(str(v) for v in values)}\n" for day, values in rows) + "\n Copyright\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member, text)
        for name in extra:
            archive.writestr(name, "x")
    return buffer.getvalue()


class TestFiles:
    def test_percent_becomes_a_fraction_and_missing_nan(self):
        data = _zip("f.csv", ("WML",), [("20260105", [1.5]), ("20260106", [-99.99])])
        got = french.parse_zip(data, "f.csv", ("WML",))
        assert got["WML"].iloc[0] == pytest.approx(0.015) and np.isnan(got["WML"].iloc[1])

    @pytest.mark.parametrize("data, message", [
        (_zip("f.csv", ("OTHER",), [("20260105", [1])]), "columns"),
        (_zip("other.csv", ("WML",), [("20260105", [1])]), "expected only"),
        (_zip("f.csv", ("WML",), [("20260105", [1])], extra=("more.csv",)), "expected only"),
        (_zip("f.csv", ("WML",), []), "no daily rows"),
    ])
    def test_an_unexpected_file_stops(self, data, message):
        with pytest.raises(french.FrenchError, match=message):
            french.parse_zip(data, "f.csv", ("WML",))

    def test_only_allowlisted_files(self):
        with pytest.raises(french.FrenchError, match="allowlist"):
            french._download("Other.zip")


def _daily(start="2026-03-02", end="2026-04-17", value=0.01):
    index = pd.bdate_range(start, end)
    return pd.DataFrame(value, index=index, columns=[*french.FIVE, *french.MOMENTUM])


class TestWeeks:
    def test_a_good_friday_week_compounds_four_days(self):
        daily = _daily().drop(pd.Timestamp("2026-04-03"))
        weekly, dropped = factors.weekly_factors(
            daily, pd.date_range("2026-04-03", periods=2, freq="W-FRI"))
        assert weekly.loc["2026-04-03", "SMB"] == pytest.approx(1.01 ** 4 - 1)
        assert weekly.loc["2026-04-10", "SMB"] == pytest.approx(1.01 ** 5 - 1)
        assert dropped == 0

    def test_a_missing_value_drops_the_week_and_counts_it(self):
        daily = _daily()
        daily.loc["2026-03-18", "HML"] = np.nan
        weekly, dropped = factors.weekly_factors(
            daily, pd.date_range("2026-03-13", periods=3, freq="W-FRI"))
        assert dropped == 1 and pd.Timestamp("2026-03-20") not in weekly.index

    def test_a_day_missing_from_one_file_drops_its_week(self):
        daily = _daily()
        five = daily[list(french.FIVE)]
        momentum = daily[list(french.MOMENTUM)].drop(pd.Timestamp("2026-03-18"))
        joined = french.join(five, momentum.loc[:"2026-04-10"])
        assert joined.index[-1] == pd.Timestamp("2026-04-10")
        _, dropped = factors.weekly_factors(
            joined, pd.date_range("2026-03-13", periods=3, freq="W-FRI"))
        assert dropped == 1

    def test_the_window_ends_with_the_factor_data(self):
        weekly, _ = factors.weekly_factors(
            _daily(end="2026-03-25"), pd.date_range("2026-03-13", periods=4, freq="W-FRI"))
        assert weekly.index[-1] == pd.Timestamp("2026-03-20")


def _weekly_factors(weeks=120, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(0, 0.02, (weeks, 6)), columns=list(french.FACTORS),
                         index=pd.date_range("2023-01-06", periods=weeks, freq="W-FRI"))
    frame["RF"] = 0.0008
    return frame


class TestRegression:
    def test_known_betas_come_back(self):
        weekly = _weekly_factors()
        noise = np.random.default_rng(1).normal(0, 0.001, len(weekly))
        returns = weekly["RF"] + 0.002 + 1.2 * weekly["Mkt-RF"] - 0.5 * weekly["HML"] + noise
        got = factors.regress(returns, weekly)
        assert got["betas"]["Mkt-RF"]["value"] == pytest.approx(1.2, abs=0.02)
        assert got["betas"]["HML"]["value"] == pytest.approx(-0.5, abs=0.02)
        assert got["alpha"]["value"] == pytest.approx(0.002, abs=0.0005)
        assert got["alpha"]["p"] < 0.001 and got["adjusted_r_squared"] <= got["r_squared"]

    def test_short_history_is_a_result(self):
        weekly = _weekly_factors(40)
        assert factors.regress(weekly["Mkt-RF"], weekly)["status"] == "not enough history"

    def test_lag_zero_is_whites_estimator(self):
        rng = np.random.default_rng(2)
        x = np.column_stack([np.ones(50), rng.normal(size=50)])
        e = rng.normal(size=50)
        bread = np.linalg.inv(x.T @ x)
        white = bread @ (x.T @ np.diag(e**2) @ x) @ bread
        np.testing.assert_allclose(factors.newey_west(x, e, 0), white)

    def test_lag_one_by_hand(self):
        x = np.ones((3, 1))
        e = np.array([1.0, -1.0, 2.0])
        # sum e^2 = 6; one lag: sum e_t e_(t-1) = -3, weight 1/2, both sides: -3
        assert factors.newey_west(x, e, 1)[0, 0] == pytest.approx((6 - 3) / 9)

    def test_conversion_to_dollars(self):
        index = pd.date_range("2026-01-02", periods=3, freq="W-FRI")
        rate = pd.Series([1.0, 1.1, 1.1], index=index)
        got = factors.to_usd(pd.Series([0.0, 0.1], index=index[1:]), rate)
        assert got.round(6).tolist() == [0.1, 0.1]


def _series_of(symbol):
    index = pd.bdate_range("2020-01-01", "2026-04-17")
    return pd.DataFrame({"Close": np.linspace(1.0, 1.2, len(index))}, index=index)


class TestStage:
    def _run(self, currencies, series=_series_of, estimated=None, wrap=None):
        book = SimpleNamespace(positions=[
            SimpleNamespace(symbol=f"S{i}", currency=c, type="etf" if i else "stock")
            for i, c in enumerate(currencies)])
        fridays = pd.date_range("2025-01-03", "2026-04-10", freq="W-FRI")
        returns = pd.Series(np.random.default_rng(3).normal(0, 0.02, len(fridays)), fridays)

        def history(symbol, start):
            index = pd.bdate_range(start, "2026-04-17")
            walk = np.random.default_rng(int(symbol[1:])).normal(0, 0.01, len(index))
            closes = pd.Series(100 * np.cumprod(1 + walk), index=index)
            return closes if wrap is None else wrap(symbol, start, closes)

        def daily():
            index = pd.bdate_range("2019-01-01", "2026-03-31")
            values = np.random.default_rng(4).normal(0, 0.01, (len(index), 7))
            return (pd.DataFrame(values, index=index, columns=[*french.FIVE, *french.MOMENTUM]),
                    {"last_factor_date": "2026-03-31"})

        marks = pd.Series(dtype=float) if estimated is None else estimated(fridays)
        return factor_stage.run(book, returns, marks,
                                pd.Timestamp("2026-04-10"), history, daily, series)

    def test_a_dollar_listing_needs_no_exchange_rate(self):
        asked = []

        def series(symbol):
            asked.append(symbol)
            return _series_of(symbol)

        self._run(["USD"], series)
        assert asked == ["FRED:DEXUSEU"]  # only for the book itself

    def test_a_series_in_units_per_dollar_is_inverted(self):
        index = pd.bdate_range("2026-01-01", "2026-01-16")
        quoted = pd.DataFrame({"Close": 0.8}, index=index)  # francs per dollar
        fridays = pd.date_range("2026-01-09", periods=2, freq="W-FRI")
        rates = factor_stage.usd_rates("CHF", fridays, lambda symbol: quoted)
        assert rates.tolist() == [1.25, 1.25]

    def test_figures_window_and_family(self):
        result = self._run(["USD", "EUR", "SEK"])
        assert result["factors_through"] == "2026-03-27"
        assert result["book_weeks_after_factor_data"] == 2
        assert result["holdings"]["S2"]["status"].startswith("not computed")
        assert result["holdings_tested"] == 2
        assert result["bonferroni_alpha"] == pytest.approx(0.025)
        assert result["not_converted"] == ["S2"]
        assert "S0" in factor_stage.table(result)
        page = run_index._factors(result)
        assert "Bonferroni" in page and "not computed" in page

    def test_no_history_of_todays_mix_and_alphas_carry_an_error(self):
        result = self._run(["USD", "EUR"])
        assert "current_mix" not in result and "mix" not in factor_stage.table(result)
        assert result["book"]["alpha"]["standard_error_times_52"] > 0
        page = run_index._factors(result)
        assert "mix" not in page and "&plusmn;" in page and "(ETF)" in page
        assert "value - growth" in page and "sector or country" in page

    def test_weeks_resting_on_an_estimate_are_left_out_at_both_ends(self):
        def estimated(fridays):
            marks = pd.Series(0.0, index=fridays)
            marks.iloc[10] = 1.0
            return marks

        result = self._run(["USD"], estimated=estimated)
        assert result["book"]["weeks"] - result["book_without_estimates"]["weeks"] == 2
        assert result["book_without_estimates"]["below_minimum"] is False

    @pytest.mark.parametrize("failure", ["raises", "request", "empty"])
    def test_one_holding_without_history_does_not_cost_the_others(self, failure):
        def broken(symbol, start, fine):
            if symbol != "S1":
                return fine
            if failure == "request":
                raise ConnectionError("S1: request failed")
            if failure == "raises":
                raise StageError("S1: no dividend-adjusted prices")
            return fine.iloc[:0]

        result = self._run(["USD", "USD", "USD"], wrap=broken)
        assert result["status"] == "ok" and result["book"]["status"] == "ok"
        assert result["holdings"]["S1"]["status"].startswith("not computed: S1:")
        assert result["holdings_tested"] == 2
        assert result["bonferroni_alpha"] == pytest.approx(0.025)
        assert "not computed" in factor_stage.table(result)

    def test_a_real_fault_in_one_holding_is_not_swallowed(self):
        def broken(symbol, start, fine):
            raise KeyError(symbol)

        with pytest.raises(KeyError):
            self._run(["USD"], wrap=broken)

    def test_a_failing_exchange_rate_fails_the_whole_decomposition(self):
        def series(symbol):
            raise ValueError("no rates")

        with pytest.raises(ValueError, match="no rates"):
            self._run(["EUR"], series)

    def test_a_failure_is_shown(self):
        assert "not computed: x" in run_index._factors({"status": "not computed: x"})
