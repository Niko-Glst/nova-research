"""Correlation and risk over time, and tests of whether they really changed.

A full-sample correlation is one number for periods that can look nothing alike,
and it tells you about the past, not about the period the weights will be held.
This module keeps the whole path and asks, with tests built for time series,
whether a change is real or what noise alone would produce.

- **From raw data to feature.** `DataPipeline` keeps every stage the analysis
  passes through: closes as loaded in the listing currency, the FX series with
  the bad quotes that were removed, and the closes in the base currency. The
  report plots each stage, so the data can be checked by eye before anything
  is estimated from it.
- **Why returns, not prices.** The augmented Dickey-Fuller test on log prices
  and on log returns (constant, Schwert lag rule, MacKinnon 2010 critical
  values). Prices wander without a fixed mean, so a correlation of price levels
  is mostly two trends; returns have a stable mean. Ljung-Box on returns and on
  squared returns shows that the size of moves clusters in time, which is why
  a single full-sample volatility or correlation hides most of what happens.
- **Rolling statistics** on windows of 3, 6 and 9 months (the competition's
  length or shorter) and of 1, 3 and 5 years for comparison: each asset's
  correlation with the market and its beta and volatility, and, for small
  universes, every pair's correlation.
- **A band around each rolling correlation**: Fisher's z, with the effective
  number of observations of Bartlett (1946), n_eff = n / (1 + 2 sum_k
  rho_x(k) rho_y(k)), because autocorrelated returns carry less information
  than their count suggests. The band is pointwise: over a long path some days
  fall outside it by chance alone.
- **Constant correlation over the whole sample:** the fluctuation test of
  Wied, Kramer and Dehling (2012). It compares the correlation of the first j
  observations with the full-sample one for every j, scaled by a
  heteroskedasticity and autocorrelation consistent (HAC, Newey-West) variance;
  under a constant correlation the largest scaled gap follows the supremum of a
  Brownian bridge (Kolmogorov distribution). The test assumes constant
  variances, and volatility clusters, so it runs on returns divided by their
  EWMA volatility of the previous day.
- **The recent window against everything before it:** two disjoint samples,
  Fisher z difference with Bartlett's effective sample sizes.

Both tests are run on every pair, so their p-values are corrected with
Benjamini-Hochberg: with 50 pairs, two or three would be "significant" at 5%
by chance alone.

Research output only -- nothing here places an order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from correlations.stats import SIGNIFICANCE_LEVEL, benjamini_hochberg

TRADING_DAYS = 252
# 3, 6 and 9 months: within the competition's 9-month length (owner 2026-11-10).
PRIMARY_WINDOWS = (63, 126, 189)
# 1, 3 and 5 years, shown next to them for comparison (owner 2026-11-13).
COMPARISON_WINDOWS = (252, 756, 1260)
WINDOWS = PRIMARY_WINDOWS + COMPARISON_WINDOWS
WINDOW_LABELS = MappingProxyType({63: "3 months", 126: "6 months", 189: "9 months",
                                  252: "1 year", 756: "3 years", 1260: "5 years"})
# The window drawn with its band, and the longer one drawn next to it.
CHART_WINDOW = 189
CHART_COMPARISON = 756
RECENT_WINDOW = 189          # "the last 9 months" in the recent-vs-before test
BAND_Z = 1.959964            # two-sided 95%
ACF_LAGS = 10                # lags in Bartlett's effective sample size
LJUNG_BOX_LAGS = 10          # even, so the chi-squared tail has a closed form
WIED_BURN_IN = 20            # the first j correlations are too noisy to compare
EWMA_LAMBDA = 0.94           # RiskMetrics daily decay for devolatilising
MIN_TEST_OBSERVATIONS = 2 * RECENT_WINDOW
# Every pair's path is kept up to this many assets (28 pairs); above it only the
# pairs the tests flag, at most MAX_FLAGGED_PATHS of them.
MAX_ALL_PAIRS_ASSETS = 8
MAX_FLAGGED_PATHS = 9

# MacKinnon (2010), Table 1, constant and no trend: c(T) = b0 + b1 / T + b2 / T^2.
ADF_CRITICAL = MappingProxyType({
    "1%": (-3.43035, -6.5393, -16.786),
    "5%": (-2.86154, -2.8903, -4.234),
    "10%": (-2.56677, -1.5384, -2.809),
})


# --------------------------------------------------------------------------
# Data pipeline (filled by analysis.run_analysis)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DataPipeline:
    """Every stage of the price data, from what was loaded to what is analysed."""

    base: str
    currencies: Mapping[str, str]                                   # listing currency
    local: Mapping[str, pd.Series] = field(repr=False)              # closes as loaded
    converted: Mapping[str, pd.Series] = field(repr=False)          # in the base currency
    fx: Mapping[str, pd.Series] = field(repr=False)                 # units per EUR, cleaned
    fx_removed: Mapping[str, tuple[pd.Timestamp, ...]] = field(
        default_factory=lambda: MappingProxyType({}))
    fx_labels: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------


def autocorrelations(x: np.ndarray, lags: int) -> np.ndarray:
    """Sample autocorrelations at lags 1..lags (zeros for a constant series)."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = float(x @ x)
    if denom <= 0 or len(x) <= lags:
        return np.zeros(lags)
    return np.array([float(x[k:] @ x[:-k]) / denom for k in range(1, lags + 1)])


def effective_ratio(x: np.ndarray, y: np.ndarray, lags: int = ACF_LAGS) -> float:
    """n_eff / n for the correlation of two autocorrelated series (Bartlett 1946).

    Capped at 1: a negative sum would claim more information than the count,
    and the band should never be narrower than the plain one.
    """
    s = 1.0 + 2.0 * float(np.sum(autocorrelations(x, lags) * autocorrelations(y, lags)))
    return float(min(1.0, 1.0 / s)) if s > 0 else 1.0


def fisher_band(r: pd.Series | np.ndarray, n_effective: float, z: float = BAND_Z):
    """Pointwise band around correlations measured on n_effective observations."""
    se = 1.0 / math.sqrt(max(n_effective - 3.0, 1.0))
    zr = np.arctanh(np.clip(r, -0.999999, 0.999999))
    return np.tanh(zr - z * se), np.tanh(zr + z * se)


def kolmogorov_sf(q: float) -> float:
    """P(sup |Brownian bridge| > q) = 2 sum_k (-1)^(k-1) exp(-2 k^2 q^2)."""
    if not math.isfinite(q):
        return float("nan")
    if q < 0.2:
        return 1.0
    k = np.arange(1, 201)
    value = 2.0 * float(np.sum((-1.0) ** (k - 1) * np.exp(-2.0 * k * k * q * q)))
    return min(1.0, max(0.0, value))


def chi2_sf_even(x: float, dof: int) -> float:
    """Upper tail of a chi-squared with an even number of degrees of freedom.

    Closed form P(X > x) = exp(-x/2) sum_{i < dof/2} (x/2)^i / i!, so it needs
    no scipy (an optional dependency here).
    """
    if dof % 2 or dof <= 0:
        raise ValueError(f"dof must be a positive even number, got {dof}.")
    if x <= 0:
        return 1.0
    half = x / 2.0
    term, total = 1.0, 1.0
    for i in range(1, dof // 2):
        term *= half / i
        total += term
    return float(min(1.0, math.exp(-half) * total))


def normal_two_sided_p(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0))) if math.isfinite(z) else float("nan")


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def devolatilise(returns: pd.Series, lam: float = EWMA_LAMBDA) -> pd.Series:
    """Returns divided by their EWMA volatility up to the previous day.

    Only past information is used, so the series is what a forecaster could
    have computed at the time. The first 20 days, before the estimate settles,
    are dropped.
    """
    var = (returns ** 2).ewm(alpha=1 - lam, adjust=False).mean().shift(1)
    out = returns / np.sqrt(var)
    return out.iloc[20:].replace([np.inf, -np.inf], np.nan)


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


def long_run_covariance(u: np.ndarray, bandwidth: int) -> np.ndarray:
    """Newey-West (Bartlett kernel) long-run covariance of the rows of u."""
    u = np.asarray(u, dtype=float)
    u = u - u.mean(axis=0)
    n = len(u)
    omega = u.T @ u / n
    for k in range(1, bandwidth + 1):
        weight = 1.0 - k / (bandwidth + 1.0)
        gamma = u[k:].T @ u[:-k] / n
        omega += weight * (gamma + gamma.T)
    return omega


@dataclass(frozen=True)
class FluctuationResult:
    statistic: float
    p_value: float
    location: int          # index of the largest scaled gap
    n: int


def fluctuation_test(x: np.ndarray, y: np.ndarray) -> FluctuationResult | None:
    """Wied, Kramer & Dehling (2012) test of a constant Pearson correlation.

    Q = max_j (j / sqrt(T)) |rho_j - rho_T| / sigma, where rho_j is the
    correlation of the first j observations and sigma^2 the long-run variance
    of sqrt(T)(rho_T - rho), from the delta method on the moments
    (x^2, y^2, x, y, xy) with a Newey-West covariance (bandwidth T^(1/4)).
    Under the null Q tends to sup |B(z)|, B a Brownian bridge.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    t = len(x)
    if t < MIN_TEST_OBSERVATIONS:
        return None
    m = np.column_stack([x * x, y * y, x, y, x * y])
    ex2, ey2, ex, ey, exy = m.mean(axis=0)
    sx2, sy2 = ex2 - ex * ex, ey2 - ey * ey
    if sx2 <= 0 or sy2 <= 0:
        return None
    s = math.sqrt(sx2 * sy2)
    rho = (exy - ex * ey) / s
    grad = np.array([-rho / (2 * sx2), -rho / (2 * sy2),
                     -ey / s + rho * ex / sx2, -ex / s + rho * ey / sy2, 1.0 / s])
    variance = float(grad @ long_run_covariance(m, int(t ** 0.25)) @ grad)
    if not variance > 0:
        return None
    j = np.arange(1, t + 1)
    cm = np.cumsum(m, axis=0) / j[:, None]
    vx, vy = cm[:, 0] - cm[:, 2] ** 2, cm[:, 1] - cm[:, 3] ** 2
    cxy = cm[:, 4] - cm[:, 2] * cm[:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        rj = cxy / np.sqrt(vx * vy)
    gap = j / math.sqrt(t) * np.abs(rj - rho)
    gap[:WIED_BURN_IN] = 0.0
    gap = np.nan_to_num(gap, nan=0.0)
    k = int(np.argmax(gap))
    statistic = float(gap[k] / math.sqrt(variance))
    return FluctuationResult(statistic, kolmogorov_sf(statistic), k, t)


@dataclass(frozen=True)
class AdfResult:
    statistic: float
    lags: int
    n: int
    critical: Mapping[str, float]

    @property
    def stationary(self) -> bool:
        """Unit root rejected at 5%: the series has a stable mean."""
        return bool(self.statistic < self.critical["5%"])


def adf_test(series: Sequence[float], lags: int | None = None) -> AdfResult | None:
    """Augmented Dickey-Fuller with a constant: dy_t = a + g y_{t-1} + sum d_i dy_{t-i} + e.

    Lags by Schwert's rule 12 (T/100)^(1/4); the statistic is the t-ratio of g.
    Critical values from MacKinnon (2010) for this sample size.
    """
    y = np.asarray(series, dtype=float)
    y = y[np.isfinite(y)]
    t = len(y)
    if t < 50:
        return None
    p = int(12 * (t / 100) ** 0.25) if lags is None else int(lags)
    dy = np.diff(y)
    target = dy[p:]
    columns = [np.ones(len(target)), y[p:-1]]
    columns += [dy[p - i:-i] for i in range(1, p + 1)]
    x = np.column_stack(columns)
    beta, *_ = np.linalg.lstsq(x, target, rcond=None)
    resid = target - x @ beta
    n, k = x.shape
    s2 = float(resid @ resid) / (n - k)
    xtx_inv = np.linalg.pinv(x.T @ x)
    se = math.sqrt(s2 * xtx_inv[1, 1])
    statistic = float(beta[1] / se) if se > 0 else float("nan")
    critical = {lvl: b0 + b1 / n + b2 / n ** 2 for lvl, (b0, b1, b2) in ADF_CRITICAL.items()}
    return AdfResult(statistic, p, n, MappingProxyType(critical))


def ljung_box(x: Sequence[float], lags: int = LJUNG_BOX_LAGS) -> tuple[float, float]:
    """Ljung-Box Q over `lags` autocorrelations and its p-value (chi-squared, lags dof)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    t = len(x)
    if t <= lags + 1:
        return float("nan"), float("nan")
    rho = autocorrelations(x, lags)
    q = float(t * (t + 2) * np.sum(rho ** 2 / (t - np.arange(1, lags + 1))))
    return q, chi2_sf_even(q, lags)


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RollingPath:
    """One pair's rolling correlation at one window, with its pointwise band."""

    asset_a: str
    asset_b: str
    window: int
    full_sample: float
    latest: float
    minimum: float
    maximum: float
    effective_ratio: float
    share_outside: float        # days on which the band excludes the full-sample value
    path: pd.Series = field(repr=False)
    lower: pd.Series = field(repr=False)
    upper: pd.Series = field(repr=False)


@dataclass(frozen=True)
class AssetRolling:
    """Rolling volatility (annualised) and beta to the market for one asset."""

    symbol: str
    full_volatility: float
    full_beta: float
    latest_volatility: Mapping[int, float]
    latest_beta: Mapping[int, float]
    volatility: pd.DataFrame = field(repr=False)     # columns: windows
    beta: pd.DataFrame = field(repr=False)


@dataclass(frozen=True)
class ConstancyTest:
    asset_a: str
    asset_b: str
    statistic: float
    p_value: float
    p_adjusted: float
    rejected: bool
    largest_gap: pd.Timestamp | None
    n: int


@dataclass(frozen=True)
class RecentShift:
    asset_a: str
    asset_b: str
    window: int
    recent: float
    earlier: float
    z: float
    p_value: float
    p_adjusted: float
    rejected: bool
    effective_ratio: float


@dataclass(frozen=True)
class SeriesCheck:
    """Why the analysis uses returns: stationarity and volatility clustering."""

    symbol: str
    adf_price: float
    adf_return: float
    critical_5: float
    price_stationary: bool
    return_stationary: bool
    lags: int
    ljung_box_returns_p: float
    ljung_box_squared_p: float

    @property
    def volatility_clusters(self) -> bool:
        return bool(self.ljung_box_squared_p < SIGNIFICANCE_LEVEL)


@dataclass(frozen=True)
class TimeSeriesAnalysis:
    market: str
    windows: tuple[int, ...]
    assets: tuple[AssetRolling, ...]
    versus_market: tuple[RollingPath, ...]
    pairs: tuple[RollingPath, ...]
    constancy: tuple[ConstancyTest, ...]
    recent: tuple[RecentShift, ...]
    checks: tuple[SeriesCheck, ...]
    all_pairs_kept: bool
    notes: tuple[str, ...] = ()

    def path(self, a: str, b: str, window: int) -> RollingPath | None:
        for p in self.versus_market + self.pairs:
            if p.window == window and {p.asset_a, p.asset_b} == {a, b}:
                return p
        return None

    def asset(self, symbol: str) -> AssetRolling | None:
        return next((a for a in self.assets if a.symbol == symbol), None)

    def constancy_of(self, a: str, b: str) -> ConstancyTest | None:
        return next((c for c in self.constancy if {c.asset_a, c.asset_b} == {a, b}), None)

    def recent_of(self, a: str, b: str) -> RecentShift | None:
        return next((c for c in self.recent if {c.asset_a, c.asset_b} == {a, b}), None)


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


def rolling_path(a: pd.Series, b: pd.Series, window: int, ratio: float | None = None,
                 names: tuple[str, str] | None = None) -> RollingPath | None:
    frame = pd.concat([a, b], axis=1, sort=True).dropna()
    if len(frame) < window + 1:
        return None
    x, y = frame.iloc[:, 0], frame.iloc[:, 1]
    path = x.rolling(window, min_periods=window).corr(y).dropna()
    if path.empty:
        return None
    ratio = effective_ratio(x.to_numpy(), y.to_numpy()) if ratio is None else ratio
    lower, upper = fisher_band(path.to_numpy(), window * ratio)
    full = _corr(x.to_numpy(), y.to_numpy())
    outside = float(np.mean((lower > full) | (upper < full))) if math.isfinite(full) else float("nan")
    name_a, name_b = names or (str(a.name), str(b.name))
    return RollingPath(name_a, name_b, window, full, float(path.iloc[-1]), float(path.min()),
                       float(path.max()), ratio, outside, path,
                       pd.Series(lower, index=path.index), pd.Series(upper, index=path.index))


def series_check(symbol: str, close: pd.Series, returns: pd.Series) -> SeriesCheck | None:
    price = adf_test(np.log(close.dropna().to_numpy()))
    ret = adf_test(returns.dropna().to_numpy())
    if price is None or ret is None:
        return None
    _, p_ret = ljung_box(returns.to_numpy())
    _, p_sq = ljung_box(returns.to_numpy() ** 2)
    return SeriesCheck(symbol, price.statistic, ret.statistic, ret.critical["5%"],
                       price.stationary, ret.stationary, ret.lags, p_ret, p_sq)


def _asset_rolling(symbol: str, r: pd.Series, market: pd.Series | None,
                   windows: Sequence[int]) -> AssetRolling:
    vol = pd.DataFrame({w: r.rolling(w, min_periods=w).std() * math.sqrt(TRADING_DAYS)
                        for w in windows})
    beta = pd.DataFrame(index=r.index)
    full_beta = float("nan")
    if market is not None:
        frame = pd.concat([r, market], axis=1, sort=True).dropna()
        x, m = frame.iloc[:, 0], frame.iloc[:, 1]
        beta = pd.DataFrame({w: x.rolling(w, min_periods=w).cov(m) / m.rolling(w, min_periods=w).var()
                             for w in windows})
        full_beta = float(np.cov(x, m)[0, 1] / np.var(m, ddof=1)) if m.var() > 0 else float("nan")

    def last(frame: pd.DataFrame) -> dict[int, float]:
        return {w: float(frame[w].dropna().iloc[-1]) for w in frame.columns
                if not frame[w].dropna().empty}

    return AssetRolling(symbol, float(r.std() * math.sqrt(TRADING_DAYS)), full_beta,
                        MappingProxyType(last(vol)), MappingProxyType(last(beta)), vol, beta)


def analyze_timeseries(
    returns: pd.DataFrame,
    market: pd.Series | None,
    market_name: str,
    closes: Mapping[str, pd.Series] | None = None,
    windows: Sequence[int] = WINDOWS,
    recent_window: int = RECENT_WINDOW,
) -> TimeSeriesAnalysis:
    """Rolling statistics and time-series tests on aligned daily log returns.

    `market` is the market factor over the same intervals (None skips beta and
    the market pairs). `closes` are the prices the returns were computed from,
    for the stationarity check.
    """
    notes: list[str] = []
    symbols = list(returns.columns)
    windows = tuple(w for w in windows if w < len(returns))
    if len(windows) < len(tuple(WINDOWS)):
        notes.append(f"Windows longer than the {len(returns):,} days of data were left out.")
    market_series = None
    if market is not None and market.notna().sum() > max(windows, default=0):
        market_series = market.rename(market_name)
    market_in_universe = market_name in symbols

    assets = tuple(_asset_rolling(s, returns[s].dropna(), None if s == market_name else market_series,
                                  windows) for s in symbols)

    # Pairs to test: every asset pair, plus each asset against the market when
    # the market is not itself one of the assets.
    series: dict[str, pd.Series] = {s: returns[s] for s in symbols}
    pairs = list(combinations(symbols, 2))
    market_pairs: list[tuple[str, str]] = []
    if market_series is not None:
        if market_in_universe:
            market_pairs = [(s, market_name) for s in symbols if s != market_name]
        else:
            series[market_name] = market_series
            market_pairs = [(s, market_name) for s in symbols]
            pairs += market_pairs

    ratios: dict[tuple[str, str], float] = {}
    tests_raw: list[tuple[str, str, FluctuationResult | None, pd.DatetimeIndex]] = []
    recent_raw: list[tuple[str, str, float, float, float, float]] = []
    for a, b in pairs:
        frame = pd.concat([series[a], series[b]], axis=1, sort=True).dropna()
        x, y = frame.iloc[:, 0].to_numpy(), frame.iloc[:, 1].to_numpy()
        ratio = effective_ratio(x, y)
        ratios[(a, b)] = ratio
        dv = pd.concat([devolatilise(frame.iloc[:, 0]), devolatilise(frame.iloc[:, 1])],
                       axis=1).dropna()
        tests_raw.append((a, b, fluctuation_test(dv.iloc[:, 0].to_numpy(), dv.iloc[:, 1].to_numpy()),
                          dv.index))
        if len(frame) >= recent_window + MIN_TEST_OBSERVATIONS:
            r1 = _corr(x[-recent_window:], y[-recent_window:])
            r0 = _corr(x[:-recent_window], y[:-recent_window])
            n1, n0 = recent_window * ratio, (len(x) - recent_window) * ratio
            z = ((math.atanh(max(min(r1, 0.999999), -0.999999))
                  - math.atanh(max(min(r0, 0.999999), -0.999999)))
                 / math.sqrt(1 / max(n1 - 3, 1) + 1 / max(n0 - 3, 1)))
            recent_raw.append((a, b, r1, r0, z, ratio))

    p_const = [t.p_value if t else float("nan") for _, _, t, _ in tests_raw]
    adj_c, rej_c = benjamini_hochberg(p_const)
    constancy = tuple(
        ConstancyTest(a, b, t.statistic if t else float("nan"), t.p_value if t else float("nan"),
                      float(adj_c[i]), bool(rej_c[i]),
                      idx[t.location] if t is not None else None, t.n if t else 0)
        for i, (a, b, t, idx) in enumerate(tests_raw)
    )
    p_recent = [normal_two_sided_p(z) for *_, z, _ in recent_raw]
    adj_r, rej_r = benjamini_hochberg(p_recent)
    recent = tuple(RecentShift(a, b, recent_window, r1, r0, z, p_recent[i], float(adj_r[i]),
                               bool(rej_r[i]), ratio)
                   for i, (a, b, r1, r0, z, ratio) in enumerate(recent_raw))

    # Paths: every asset against the market; every pair for small universes,
    # otherwise only the pairs the tests flag.
    versus = tuple(p for (a, b) in market_pairs for w in windows
                   if (p := rolling_path(series[a], series[b], w, ratios.get((a, b)),
                                         (a, b))) is not None)
    asset_pairs = [pr for pr in combinations(symbols, 2) if pr not in market_pairs
                   and pr[::-1] not in market_pairs]
    all_kept = len(symbols) <= MAX_ALL_PAIRS_ASSETS
    if not all_kept:
        flagged = {(c.asset_a, c.asset_b): c.p_adjusted for c in constancy if c.rejected}
        for r in recent:
            if r.rejected:
                key = (r.asset_a, r.asset_b)
                flagged[key] = min(flagged.get(key, 1.0), r.p_adjusted)
        asset_pairs = sorted((pr for pr in asset_pairs if pr in flagged),
                             key=lambda pr: flagged[pr])[:MAX_FLAGGED_PATHS]
        notes.append(f"{len(symbols)} assets: rolling paths kept for the pairs the tests flag "
                     f"(at most {MAX_FLAGGED_PATHS}); every pair is still tested.")
    pair_paths = tuple(p for (a, b) in asset_pairs for w in windows
                       if (p := rolling_path(series[a], series[b], w, ratios.get((a, b)),
                                             (a, b))) is not None)

    checks = tuple(c for s in symbols if closes is not None and s in closes
                   if (c := series_check(s, closes[s], returns[s])) is not None)
    return TimeSeriesAnalysis(market_name, windows, assets, versus, pair_paths, constancy, recent,
                              checks, all_kept, tuple(notes))
