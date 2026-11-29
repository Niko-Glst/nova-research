"""Factor decomposition of weekly USD returns (docs/PIPELINE.md, section 3d).

Pure functions: OLS of the return above French's risk-free rate on the six
developed-market factors, with Newey-West standard errors and Student-t
p-values.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backtests.regression import _student_t_sf
from portfolio.french import FACTORS

MIN_WEEKS = 52
# Fewer than this and six factors cannot be told apart at all.
FLOOR_WEEKS = 20


def weekly_factors(daily: pd.DataFrame, fridays: pd.DatetimeIndex) -> tuple[pd.DataFrame, int]:
    """Daily factors compounded over the days after the previous Friday up to and
    including this one. Only weeks the files cover completely; a week with a
    missing value is dropped and counted."""
    out, dropped = {}, 0
    for friday in fridays:
        if daily.empty or friday > daily.index[-1]:
            continue
        week = daily[(daily.index > friday - pd.Timedelta(days=7)) & (daily.index <= friday)]
        if week.empty or friday - pd.Timedelta(days=7) < daily.index[0]:
            continue
        if week.isna().any().any():
            dropped += 1
            continue
        out[friday] = (1 + week).prod() - 1
    return pd.DataFrame.from_dict(out, orient="index", columns=daily.columns), dropped


def newey_west(x: np.ndarray, residuals: np.ndarray, lag: int) -> np.ndarray:
    """Covariance of the OLS coefficients; lag 0 is White's HC0."""
    scores = x * residuals[:, None]
    middle = scores.T @ scores
    for k in range(1, lag + 1):
        gamma = scores[k:].T @ scores[:-k]
        middle += (1 - k / (lag + 1)) * (gamma + gamma.T)
    bread = np.linalg.inv(x.T @ x)
    return bread @ middle @ bread


def regress(returns: pd.Series, factors: pd.DataFrame, min_weeks: int = MIN_WEEKS) -> dict:
    """`returns` are weekly USD returns; `factors` the weekly factors with RF."""
    frame = pd.concat([returns.rename("r"), factors], axis=1, join="inner").dropna()
    n = len(frame)
    if n < max(min_weeks, FLOOR_WEEKS):
        return {"status": "not enough history", "weeks": n}
    y = (frame["r"] - frame["RF"]).to_numpy()
    x = np.column_stack([np.ones(n), frame[list(FACTORS)].to_numpy()])
    k = x.shape[1]
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residuals = y - x @ beta
    lag = int(4 * (n / 100) ** (2 / 9))
    errors = np.sqrt(np.diag(newey_west(x, residuals, lag)))
    total = float(((y - y.mean()) ** 2).sum())
    r_squared = 1 - float((residuals**2).sum()) / total if total > 0 else float("nan")

    def row(i):
        t = float(beta[i] / errors[i]) if errors[i] > 0 else float("nan")
        p = _student_t_sf(abs(t), n - k) if math.isfinite(t) else float("nan")
        return {"value": float(beta[i]), "standard_error": float(errors[i]), "t": t,
                "p": float(p)}

    return {"status": "ok", "weeks": n, "start": str(frame.index[0].date()),
            "end": str(frame.index[-1].date()), "lag": lag,
            "alpha": {**row(0), "times_52": float(beta[0] * 52),
                      "standard_error_times_52": float(errors[0] * 52)},
            "below_minimum": n < MIN_WEEKS,
            "betas": {name: row(i + 1) for i, name in enumerate(FACTORS)},
            "r_squared": r_squared,
            "adjusted_r_squared": 1 - (1 - r_squared) * (n - 1) / (n - k)}


def to_usd(returns_in_currency: pd.Series, usd_per_unit: pd.Series) -> pd.Series:
    """`usd_per_unit` on the same Fridays, including the one before the first return."""
    move = usd_per_unit / usd_per_unit.shift(1)
    return ((1 + returns_in_currency) * move.reindex(returns_in_currency.index) - 1).dropna()
