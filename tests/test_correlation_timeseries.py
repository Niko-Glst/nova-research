"""Rolling statistics and time-series tests (correlations/timeseries.py)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from correlations import timeseries as ts


def _pair(rng, n, rho_first, rho_second=None, drifting_vol=False):
    rho_second = rho_first if rho_second is None else rho_second
    z = rng.standard_normal((n, 2))
    rho = np.r_[np.full(n // 2, rho_first), np.full(n - n // 2, rho_second)]
    x = z[:, 0]
    y = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
    if drifting_vol:
        scale = np.exp(np.cumsum(rng.normal(0, 0.05, n)))
        x, y = x * scale, y * scale
    return x, y


def _devol(x, y):
    frame = pd.concat([ts.devolatilise(pd.Series(x)), ts.devolatilise(pd.Series(y))], axis=1).dropna()
    return frame[0].to_numpy(), frame[1].to_numpy()


class TestDistributions:
    @pytest.mark.parametrize("q, p", [(1.358, 0.05), (1.628, 0.01), (1.224, 0.10)])
    def test_kolmogorov_critical_values(self, q, p):
        assert ts.kolmogorov_sf(q) == pytest.approx(p, abs=1e-3)

    def test_kolmogorov_matches_scipy(self):
        special = pytest.importorskip("scipy.special")
        for q in (0.3, 0.8, 1.1, 1.5, 2.2):
            assert ts.kolmogorov_sf(q) == pytest.approx(float(special.kolmogorov(q)), abs=1e-9)

    def test_chi2_tail_matches_scipy(self):
        stats = pytest.importorskip("scipy.stats")
        for x in (0.5, 4.0, 18.3, 40.0):
            assert ts.chi2_sf_even(x, 10) == pytest.approx(float(stats.chi2.sf(x, 10)), rel=1e-9)

    def test_chi2_needs_even_dof(self):
        with pytest.raises(ValueError):
            ts.chi2_sf_even(3.0, 3)


class TestFluctuationTest:
    def test_size_under_constant_correlation(self):
        rng = np.random.default_rng(3)
        rejections = sum(ts.fluctuation_test(*_pair(rng, 1200, 0.5)).p_value < 0.05
                         for _ in range(150))
        assert rejections / 150 < 0.10

    def test_detects_a_break_near_where_it_happened(self):
        rng = np.random.default_rng(4)
        results = [ts.fluctuation_test(*_pair(rng, 1200, 0.1, 0.6)) for _ in range(30)]
        assert np.mean([r.p_value < 0.05 for r in results]) > 0.9
        assert abs(np.median([r.location for r in results]) - 600) < 150

    def test_devolatilising_removes_false_alarms_from_changing_volatility(self):
        rng = np.random.default_rng(5)
        raw, adjusted = 0, 0
        for _ in range(100):
            x, y = _pair(rng, 1500, 0.5, drifting_vol=True)
            raw += ts.fluctuation_test(x, y).p_value < 0.05
            adjusted += ts.fluctuation_test(*_devol(x, y)).p_value < 0.05
        assert adjusted < raw
        assert adjusted / 100 < 0.10

    def test_too_short_is_not_tested(self):
        rng = np.random.default_rng(6)
        assert ts.fluctuation_test(*_pair(rng, 100, 0.5)) is None


class TestSeriesChecks:
    def test_adf_separates_random_walks_from_noise(self):
        # At 5% about one random walk in twenty is wrongly called stationary,
        # so the test checks the rate, not a single draw.
        rng = np.random.default_rng(7)
        walks = [ts.adf_test(np.cumsum(rng.normal(size=1000))).stationary for _ in range(120)]
        noise = [ts.adf_test(rng.normal(size=1000)).stationary for _ in range(20)]
        assert np.mean(walks) < 0.10
        assert all(noise)

    def test_adf_critical_value_for_a_long_sample(self):
        result = ts.adf_test(np.random.default_rng(8).normal(size=5000))
        assert result.critical["5%"] == pytest.approx(-2.862, abs=0.002)

    def test_ljung_box(self):
        rng = np.random.default_rng(9)
        noise = rng.normal(size=3000)
        ar = np.zeros(3000)
        for t in range(1, 3000):
            ar[t] = 0.5 * ar[t - 1] + rng.normal()
        assert ts.ljung_box(noise)[1] > 0.01
        assert ts.ljung_box(ar)[1] < 1e-6

    def test_effective_ratio(self):
        rng = np.random.default_rng(10)
        assert ts.effective_ratio(rng.normal(size=4000), rng.normal(size=4000)) == pytest.approx(
            1.0, abs=0.02)

        def ar1():
            out = np.zeros(6000)
            for t in range(1, 6000):
                out[t] = 0.5 * out[t - 1] + rng.normal()
            return out

        # Bartlett: 1 / (1 + 2 sum 0.25^k) = (1 - 0.25) / (1 + 0.25) = 0.6
        assert ts.effective_ratio(ar1(), ar1()) == pytest.approx(0.6, abs=0.06)

    def test_band_contains_the_estimate_and_narrows_with_more_data(self):
        lo_small, hi_small = ts.fisher_band(np.array([0.4]), 60)
        lo_big, hi_big = ts.fisher_band(np.array([0.4]), 600)
        assert lo_small[0] < 0.4 < hi_small[0]
        assert hi_big[0] - lo_big[0] < hi_small[0] - lo_small[0]


def _frame(n=1600, seed=11, shift=False):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2019-01-01", periods=n)
    market = rng.normal(0, 0.01, n)
    loading = np.where(np.arange(n) < n - 189, 0.9, -0.2) if shift else np.full(n, 0.9)
    a = loading * market + rng.normal(0, 0.006, n)
    b = 0.3 * market + rng.normal(0, 0.01, n)
    returns = pd.DataFrame({"A": a, "B": b}, index=index)
    closes = np.exp(returns.cumsum()) * 100
    return returns, pd.Series(market, index=index, name="MKT"), {c: closes[c] for c in closes}


class TestAnalyzeTimeseries:
    def test_paths_tests_and_checks(self):
        returns, market, closes = _frame()
        out = ts.analyze_timeseries(returns, market, "MKT", closes=closes)
        assert out.windows == ts.WINDOWS
        assert {(p.asset_a, p.asset_b) for p in out.versus_market} == {("A", "MKT"), ("B", "MKT")}
        assert out.path("A", "B", 189) is not None and out.all_pairs_kept
        p = out.path("A", "MKT", 189)
        assert (p.lower <= p.path + 1e-12).all() and (p.path <= p.upper + 1e-12).all()
        assert len(out.constancy) == 3 and len(out.recent) == 3
        assert {c.symbol for c in out.checks} == {"A", "B"}
        assert all(c.return_stationary for c in out.checks)   # prices: see the rate test above
        asset = out.asset("A")
        assert asset.full_beta == pytest.approx(0.9, abs=0.1)
        assert set(asset.latest_volatility) == set(ts.WINDOWS)

    def test_a_recent_shift_is_flagged(self):
        returns, market, closes = _frame(shift=True)
        out = ts.analyze_timeseries(returns, market, "MKT", closes=closes)
        shift = out.recent_of("A", "MKT")
        assert shift.rejected and shift.recent < 0 < shift.earlier
        assert out.constancy_of("A", "MKT").rejected
        assert not out.recent_of("B", "MKT").rejected

    def test_market_inside_the_universe_is_not_duplicated(self):
        returns, market, closes = _frame()
        returns["MKT"] = market
        out = ts.analyze_timeseries(returns, returns["MKT"], "MKT", closes=closes)
        assert len(out.constancy) == 3                 # A-B, A-MKT, B-MKT once each
        assert out.asset("MKT").full_beta != out.asset("MKT").full_beta  # nan: no beta to itself

    def test_large_universe_keeps_only_flagged_pair_paths(self):
        rng = np.random.default_rng(12)
        index = pd.bdate_range("2019-01-01", periods=900)
        returns = pd.DataFrame(rng.normal(0, 0.01, (900, 10)), index=index,
                               columns=[f"S{i}" for i in range(10)])
        out = ts.analyze_timeseries(returns, None, "MKT", windows=(63, 189))
        assert not out.all_pairs_kept
        assert len(out.constancy) == 45
        assert len({(p.asset_a, p.asset_b) for p in out.pairs}) <= ts.MAX_FLAGGED_PATHS
        assert out.versus_market == ()

    def test_short_history_drops_long_windows(self):
        returns, market, closes = _frame(n=700)
        out = ts.analyze_timeseries(returns, market, "MKT", closes=closes)
        assert 1260 not in out.windows and 189 in out.windows
        assert any("longer than" in n for n in out.notes)


def test_line_chart_renders_band_markers_and_log_scale():
    from correlations import charts

    index = pd.bdate_range("2020-01-01", periods=300)
    s = pd.Series(np.linspace(10, 1000, 300), index=index)
    svg = charts.line_chart(pd.DataFrame({"p": s}), "Price", log=True, fmt="{:,.0f}",
                            markers=s.iloc[[10, 200]],
                            band=(s * 0.9, s * 1.1), reference=(500.0, "ref"))
    assert svg.startswith("<svg") and "c-band" in svg and svg.count("c-mark") == 2
    assert "ref" in svg and math.isfinite(len(svg))
    assert charts.line_chart(pd.DataFrame({"p": pd.Series(dtype=float)}), "empty") == ""
