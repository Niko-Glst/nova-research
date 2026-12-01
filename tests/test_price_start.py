"""Symbols whose prices only count from a given day (config `price_start`)."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from agents import flow_analyst, ta_analyst
from backtests import market_data
from common import price_start
from correlations import data

NOW = datetime(2027, 3, 1, 12, tzinfo=timezone.utc)


def _frame(after: int, before: int = 100) -> pd.DataFrame:
    """`before` sessions of the earlier company, then `after` from 2026-11-05 on."""
    old = pd.bdate_range(end="2026-11-04", periods=before)
    new = pd.bdate_range("2026-11-05", periods=after)
    index = old.append(new).tz_localize("America/New_York")
    close = np.linspace(10, 20, len(index))
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close,
                         "Volume": 1000.0}, index=index)


@pytest.fixture(autouse=True)
def _clock(monkeypatch):
    monkeypatch.setattr(price_start.clock, "now", lambda tz=None: NOW)


def test_the_earlier_company_is_dropped_and_others_are_untouched():
    frame = _frame(5)
    assert price_start.trim("aglt", frame).index[0].date().isoformat() == "2026-11-05"
    assert len(price_start.trim("AGLT", frame)) == 5
    assert price_start.usable("MP", frame) is frame
    assert price_start.warning("MP") == ""


def test_nothing_is_measured_before_the_sixtieth_session():
    with pytest.raises(price_start.InsufficientHistory,
                       match="59 of 60 sessions since 2026-11-05"):
        price_start.usable("AGLT", _frame(59))
    assert len(price_start.usable("AGLT", _frame(60))) == 60


def test_a_session_still_running_does_not_count(monkeypatch):
    frame = _frame(60)
    during = frame.index[-1] + pd.Timedelta(hours=11)  # New York, before the close
    monkeypatch.setattr(price_start.clock, "now", lambda tz=None: during.to_pydatetime())
    with pytest.raises(price_start.InsufficientHistory, match="59 of 60"):
        price_start.usable("AGLT", frame)


def test_the_technical_read_refuses(monkeypatch):
    monkeypatch.setattr(ta_analyst, "fetch_price_history", lambda *a, **k: _frame(16))
    with pytest.raises(price_start.InsufficientHistory):
        ta_analyst.analyze("AGLT")


@pytest.mark.parametrize("age_hours", [1, 500])  # a fresh cache, and a failed refetch
def test_a_cached_copy_from_before_is_trimmed_too(tmp_path, age_hours):
    frame = _frame(5)
    close = pd.Series(frame["Close"].to_numpy(), index=frame.index.tz_localize(None))
    close.to_frame("close").to_csv(tmp_path / f"{data._cache_stem('AGLT')}.csv",
                                   index_label="date")
    fetched = NOW - pd.Timedelta(hours=age_hours)
    (tmp_path / f"{data._cache_stem('AGLT')}.meta.json").write_text(
        f'{{"fetched_at": "{fetched.isoformat()}"}}')

    def broken(*args):
        raise OSError("offline")

    with pytest.raises(price_start.InsufficientHistory):
        data.load_prices("AGLT", cache_dir=tmp_path, fetcher=broken, now=NOW)


def test_the_ohlcv_loader_trims_but_does_not_refuse(tmp_path):
    got = market_data.load_ohlcv("AGLT", cache_dir=tmp_path, fetcher=lambda *a: _frame(5),
                                 now=NOW)
    assert len(got) == 5
    again = market_data.load_ohlcv("AGLT", cache_dir=tmp_path, now=NOW)
    assert len(again) == 5


@pytest.mark.parametrize("sessions, votes", [(16, False), (60, True)])
def test_share_count_and_stock_volatility_wait_for_sixty_sessions(monkeypatch, sessions,
                                                                  votes):
    class Ticker:
        info = {}

        def __init__(self, symbol):
            pass

    def component(name, score):
        return flow_analyst.FlowComponent(name, name, score, "read")

    monkeypatch.setattr(flow_analyst.yf, "Ticker", Ticker)
    monkeypatch.setattr(flow_analyst, "_wait", lambda: None)
    monkeypatch.setattr(flow_analyst, "_prices", lambda s: _frame(sessions))
    monkeypatch.setattr(flow_analyst, "_chains", lambda *a: [object()] if not votes else [])
    monkeypatch.setattr(flow_analyst, "_issuance",
                        lambda *a: (component("issuance", 1.0), ()))
    monkeypatch.setattr(flow_analyst, "market_component",
                        lambda close: component("systematic_market", -1.0))
    monkeypatch.setattr(flow_analyst, "stock_volatility_component",
                        lambda *a: component("systematic_stock", 1.0))
    got = flow_analyst.analyze("AGLT")
    assert got.component("systematic_market").score == -1.0
    for name in ("issuance", "systematic_stock"):
        assert (got.component(name).score is not None) is votes
    if not votes:
        message = "insufficient history: 16 of 60 sessions since 2026-11-05"
        assert message in got.component("issuance").reason
        assert message in got.component("systematic_stock").reason
        assert message in got.options_note and "unavailable" not in got.options_note
        assert got.signal == "unknown"  # the market part alone takes no stance
