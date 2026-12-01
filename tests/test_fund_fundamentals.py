"""A fund is judged on the shares in it, against world funds; no figures is unknown."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from agents import fa_analyst, fund_fundamentals, rescore, signal_snapshots
from common import replay

REF = {name: {"trailing_pe": 0.05, "price_to_book": 0.25, "price_to_sales": 0.4}
       for name in ("W1", "W2", "W3")}


def _own(pe=0.05, pb=0.25, ps=0.4):
    return {"trailing_pe": pe, "price_to_book": pb, "price_to_sales": ps}


class _Funds:
    """Stands in for yfinance's Ticker(symbol).funds_data."""

    def __init__(self, symbol, values=(0.1, 0.5, 0.8, 0.2)):
        rows = list(fund_fundamentals.ROWS.values())
        self.funds_data = SimpleNamespace(
            equity_holdings=pd.DataFrame({symbol: values, "Category Average": [9.0] * 4},
                                         index=rows),
            top_holdings=pd.DataFrame({"Name": ["One Co"], "Holding Percent": [0.07]},
                                      index=pd.Index(["ONE"], name="Symbol")),
            sector_weightings={"technology": 0.3, "energy": 0.7, "utilities": 0.0})


class TestCompare:
    def test_a_higher_earnings_yield_is_cheaper(self):
        got = fund_fundamentals.compare(_own(0.10, 0.5, 0.8), REF)
        assert got.verdict == "cheap" and got.index_reference
        assert got.relative["trailing_pe"] == pytest.approx(0.5)
        assert got.symbol_metrics["trailing_pe"] == pytest.approx(10.0)
        assert got.peer_medians["trailing_pe"] == pytest.approx(20.0)

    @pytest.mark.parametrize("own, verdict", [(_own(), "in-line"), (_own(0.02, 0.1, 0.4),
                                                                    "expensive")])
    def test_the_other_verdicts(self, own, verdict):
        assert fund_fundamentals.compare(own, REF).verdict == verdict

    def test_too_few_references_is_unknown(self):
        two = {name: REF[name] for name in ("W1", "W2")}
        assert fund_fundamentals.compare(_own(0.10), two).verdict == "unknown"

    def test_the_median_is_of_the_multiples(self):
        four = {f"W{i}": {"trailing_pe": 1.0 / pe} for i, pe in enumerate((10, 20, 30, 40))}
        assert fund_fundamentals.compare(_own(), four).peer_medians["trailing_pe"] == \
            pytest.approx(25.0)

    def test_no_figures_of_its_own_is_unknown(self):
        assert fund_fundamentals.compare({}, REF).verdict == "unknown"


class TestYields:
    def test_only_the_funds_own_column_and_plausible_values(self, monkeypatch):
        values = (0.1, 0.0, float("nan"), 1000.0)  # P/B zero, P/S absent, P/CF 0.001
        monkeypatch.setattr(fund_fundamentals.yf, "Ticker", lambda s: _Funds(s, values))
        assert fund_fundamentals.yields("AAA.AS") == {"trailing_pe": 0.1}
        monkeypatch.setattr(fund_fundamentals.yf, "Ticker", lambda s: _Funds("OTHER"))
        assert fund_fundamentals.yields("AAA.AS") == {}

    def test_a_fund_is_not_its_own_reference(self, monkeypatch):
        monkeypatch.setattr(fund_fundamentals.yf, "Ticker", _Funds)
        got = fund_fundamentals.read("XDWD.DE")
        assert "XDWD.DE" not in got.comparison.peers_used
        assert len(got.comparison.peers_used) == 3
        assert got.profile.sectors == (("energy", 0.7), ("technology", 0.3))
        assert got.profile.top_holdings == (("ONE", "One Co", 0.07),)


class TestRead:
    def _info(self, monkeypatch, **info):
        monkeypatch.setattr(fa_analyst, "fetch_fundamentals",
                            lambda s: fa_analyst.extract_fundamentals(info, s))

    def test_a_fund_uses_the_look_through_and_counts_for_the_track_record(self, monkeypatch):
        self._info(monkeypatch, quoteType="ETF", trailingPE=3.0, symbol="AAA.AS")
        monkeypatch.setattr(fund_fundamentals.yf, "Ticker",
                            lambda s: _Funds(s) if s == "AAA.AS"
                            else _Funds(s, (0.05, 0.25, 0.4, 0.1)))
        monkeypatch.setattr(fa_analyst, "compare_to_peers",
                            lambda *a: pytest.fail("a fund has no niche"))
        got = fa_analyst.analyze("AAA.AS")
        assert got.signal == "undervalued" and got.quote_type == "ETF"
        assert got.metrics["trailing_pe"] == pytest.approx(10.0)  # not the info's 3.0
        assert signal_snapshots.has_peer_read(SimpleNamespace(fundamental=got))

    def test_no_figures_at_all_is_unknown_not_fair(self):
        assert fa_analyst._classify({"market_cap": 1.0}, None)[0] == "unknown"
        assert fa_analyst._classify({"trailing_eps": 1.0}, None)[0] == "fair"


class TestRescore:
    def _row(self, **over):
        row = {c: "" for c in signal_snapshots.COLUMNS}
        row.update(model_version="5.0.0", fundamental_signal="fair",
                   technical_signal="bullish", **over)
        return row

    def test_an_old_fair_without_figures_is_left_out(self):
        empty = rescore.rescore_row(self._row())
        full = rescore.rescore_row(self._row(trailing_pe="20"))
        # The same row with figures keeps its stance, so one more leg reports.
        assert empty.score > full.score > 0  # a "fair" zero no longer dilutes it


def test_fund_data_records_and_replays(tmp_path, monkeypatch):
    import yfinance as yf

    monkeypatch.setattr(yf, "Ticker", _Funds)
    with replay.record(tmp_path, {"kind": "test"}):
        recorded = fund_fundamentals.read("XDWD.DE")
    monkeypatch.setattr(yf, "Ticker", lambda s: pytest.fail("the network in a replay"))
    with replay.replay(tmp_path):
        again = fund_fundamentals.read("XDWD.DE")
    assert again == recorded


def test_an_unreadable_share_is_left_out(monkeypatch):
    table = pd.DataFrame({"Name": ["a", "b"], "Holding Percent": ["n/a", 0.1]}, index=["X", "Y"])
    parts = {"top_holdings": table,
             "sector_weightings": {"tech": 0.5, "other": float("nan"), "bad": "-"}}
    monkeypatch.setattr(fund_fundamentals, "_part", lambda symbol, name: parts[name])
    profile = fund_fundamentals._profile("F", {}, {})
    assert profile.top_holdings == (("Y", "b", 0.1),)
    assert profile.sectors == (("tech", 0.5),)


def test_a_skipped_look_through_says_so(monkeypatch):
    monkeypatch.setattr(fa_analyst, "fetch_fundamentals", lambda s: {"_quote_type": "ETF"})
    read = fa_analyst.analyze("F", include_peers=False)
    assert read.signal == "unknown"
    assert "comparison skipped" in " ".join(read.reasons)
