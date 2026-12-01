"""The macro leg (model 7.0.0): the owner's rules, region, cache, storage and replay."""

from __future__ import annotations

import threading
from datetime import date, datetime, timezone

import pandas as pd
import pytest

import capture
from agents import macro, rescore, research_report, signal_snapshots, snapshot_store
from common import run_mode

TODAY = date(2026, 11, 30)
NOW = datetime(2026, 11, 30, 22, tzinfo=timezone.utc)
HICP = "HICP/M.U2.N.000000.4D0.ANR"


RATE = macro.load_scoring_config()["macro"]["policy_rate"]["series"]


@pytest.fixture(autouse=True)
def _empty_cache():
    macro._cache.clear()
    yield
    macro._cache.clear()


def _figure(series, value, **extra):
    return {"label": series, "series": series, "value": value, "date": "2026-11-27",
            "note": "", **extra}


def _backdrop(curve=0.5, spread=3.0, rate=4.0, prior=4.5, us=2.0, euro=3.5):
    return [_figure("T10Y2Y", curve), _figure("BAMLH0A0HYM2", spread),
            _figure(RATE, rate, prior_value=prior, prior_date="2026-05-27"),
            _figure("CPIAUCSL", us), _figure(HICP, euro)]


@pytest.mark.parametrize("inputs, rule, score", [
    ({"curve": 0.0}, "curve", 0), ({"curve": -0.01}, "curve", -1),
    ({"hy_spread": 5.0}, "high_yield", 0), ({"hy_spread": 5.01}, "high_yield", -1),
    ({"hy_spread": 3.5}, "high_yield", 0), ({"hy_spread": 3.49}, "high_yield", 1),
    ({"policy_rate": 4.25, "policy_rate_prior": 4.0}, "policy_rate", -1),
    ({"policy_rate": 3.75, "policy_rate_prior": 4.0}, "policy_rate", 1),
    ({"policy_rate": 4.05, "policy_rate_prior": 4.0}, "policy_rate", -1),
    ({"policy_rate": 3.95, "policy_rate_prior": 4.0}, "policy_rate", 1),
    ({"policy_rate": 4.0, "policy_rate_prior": 4.0}, "policy_rate", 0),
    ({"inflation": 3.0}, "inflation", 0), ({"inflation": 3.01}, "inflation", -1),
])
def test_each_rule_at_its_threshold(inputs, rule, score):
    assert macro.evaluate(inputs)[1] == {rule: score}


def test_the_mean_decides():
    flat = {"curve": 1.0, "hy_spread": 4.0, "policy_rate": 4.0, "policy_rate_prior": 4.0,
            "inflation": 2.0}
    assert macro.evaluate(flat)[0] == "neutral"
    assert macro.evaluate({**flat, "hy_spread": 3.0})[0] == "favourable"  # exactly +0.25
    assert macro.evaluate({**flat, "curve": -1.0})[0] == "unfavourable"  # exactly -0.25
    three = {"curve": 1.0, "hy_spread": 3.0, "inflation": 2.0}
    assert macro.evaluate(three)[0] == "favourable"  # 1/3
    assert macro.evaluate({}) == ("unknown", {})
    assert macro.evaluate({"policy_rate": 4.0})[0] == "unknown"  # nothing to compare with


def test_only_inflation_follows_the_listing():
    figures = _backdrop(us=2.0, euro=3.5)
    for symbol, area, value in (("BESI.AS", "euro", 3.5), ("SAP.DE", "euro", 3.5),
                                ("TW.L", "us", 2.0), ("AGLT", "us", 2.0)):
        got = macro.analyze(symbol, figures)
        assert (got.region, got.inputs["inflation"]) == (area, value)
        assert got.inputs["curve"] == 0.5


def test_an_unknown_figure_is_left_out_not_zero():
    got = macro.analyze("AGLT", macro.unavailable("not on tape"))
    assert got.signal == "unknown" and got.rules == {} and got.inputs == {}


def test_the_prior_rate_is_the_last_one_six_months_back(monkeypatch):
    spec = {"label": "Rate", "series": RATE, "source": "fred", "max_age_days": 10,
            "prior_months": 6}
    days = pd.to_datetime(["2026-05-22", "2026-05-28", "2026-11-27"])  # none on 05-27
    monkeypatch.setattr(macro, "_fetch", lambda *a: pd.Series([5.0, 4.5, 4.0], index=days))
    got = macro.figure(spec, TODAY)
    assert (got["prior_value"], got["prior_date"]) == (5.0, "2026-05-22")
    monkeypatch.setattr(macro, "_fetch", lambda *a: pd.Series([4.5, 4.0], index=days[1:]))
    assert "prior_value" not in macro.figure(spec, TODAY)


def _counted(monkeypatch, note=""):
    calls = []

    def figure(spec, today):
        calls.append(today)
        return {**macro._unknown(spec, note), "value": 1.0}

    monkeypatch.setattr(macro, "figure", figure)
    return calls, len(macro.load_pipeline_config()["macro"])


@pytest.mark.parametrize("note, lifetime", [("", macro.CACHE_SECONDS),
                                            ("not fetched (X)", macro.FAILED_CACHE_SECONDS)])
def test_a_read_is_kept_for_a_while(monkeypatch, note, lifetime):
    calls, size = _counted(monkeypatch, note)
    clock = [0.0]
    monkeypatch.setattr(macro.time, "monotonic", lambda: clock[0])
    macro.read(TODAY)
    clock[0] = lifetime - 1
    macro.read(TODAY)
    assert len(calls) == size
    clock[0] = lifetime
    macro.read(TODAY)
    assert len(calls) == 2 * size
    macro.read(date(2026, 12, 1))
    assert len(calls) == 3 * size


@pytest.mark.parametrize("mode", [run_mode.recording, run_mode.replaying])
def test_a_capture_never_uses_the_cache(monkeypatch, mode):
    calls, size = _counted(monkeypatch)
    macro.read(TODAY)
    with mode():
        macro.read(TODAY)
        macro.read(TODAY)
    assert len(calls) == 3 * size


def test_requests_at_once_fetch_once(monkeypatch):
    calls, size = _counted(monkeypatch)
    threads = [threading.Thread(target=macro.read, args=(TODAY,)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == size


def test_only_an_old_tape_is_given_unknown_figures():
    old = capture.replay_arguments({"arguments": {"period": "1y"}})
    assert all(f["value"] is None and f["note"] == "not on tape" for f in old["macro_figures"])
    new = capture.replay_arguments({"arguments": {"period": "1y"}, "tape_has_macro": True})
    assert new == {"period": "1y"}


@pytest.fixture
def _quiet_analysts(monkeypatch):
    """Every other leg fails to unknown except a bearish technical read."""
    from agents import ta_analyst

    def down(*args, **kwargs):
        raise ConnectionError("no network in tests")

    r = research_report
    for module in (r.fa_analyst, r.sentiment_analyst, r.insider_analyst, r.flow_analyst,
                   r.breadth_analyst, r.implied_move, r.risk_read):
        monkeypatch.setattr(module, "analyze", down)
    monkeypatch.setattr(r.track_record, "for_symbol", lambda *a, **k: [])
    monkeypatch.setattr(ta_analyst, "analyze", lambda *a, **k: ta_analyst.TechnicalRead(
        symbol="TEST", indicators={"close": 1.0}, signal="bearish", notes=""))


def test_the_leg_moves_the_score_by_its_weight(_quiet_analysts):
    without = research_report.analyze("TEST", macro_figures=macro.unavailable("down"))
    assert without.score == -1.0 and without.macro_read.signal == "unknown"
    good = research_report.analyze("TEST", macro_figures=_backdrop(us=2.0))
    assert good.macro_read.signal == "favourable"
    assert good.score == pytest.approx((-0.8 + 0.4) / (0.8 + 0.4))
    assert good.confidence == pytest.approx(without.confidence + 0.4 / 4.1)
    assert any("macro backdrop" in line for line in good.thesis.breaks_if)
    assert research_report._stance_value("unfavourable") == -1.0


def test_stored_inputs_rescore_to_the_same_score(_quiet_analysts, tmp_path):
    report = research_report.analyze("TEST.AS", macro_figures=_backdrop(euro=3.5))
    row = signal_snapshots.snapshot_row(report, NOW)
    columns = signal_snapshots.COLUMNS
    assert columns[-12] == "macro_signal" and columns[-1] == "macro_inflation_region"
    assert row["macro_signal"] == report.macro_read.signal
    assert row["macro_inflation_region"] == "euro"
    assert float(row["macro_policy_rate_prior"]) == 4.5
    assert row["macro_policy_rate_prior_date"] == "2026-05-27"
    long = snapshot_store.wide_to_long([row], "test", lambda r: r["model_version"])
    back = snapshot_store.long_to_wide(long)[0]
    assert {k: v for k, v in back.items() if k.startswith("macro_")} == \
        {k: v for k, v in row.items() if k.startswith("macro_")}
    result = rescore.rescore_row(back)
    assert result.unreported_legs == ()
    assert result.score == pytest.approx(report.score)


def test_a_7_x_row_is_rescored_without_the_policy_rate_rule(_quiet_analysts):
    report = research_report.analyze("TEST.AS", macro_figures=_backdrop(euro=3.5))
    row = signal_snapshots.snapshot_row(report, NOW)
    # An effective rate that drifted by 0.07: no decision, and not this rule's series.
    row.update(model_version="7.0.0", macro_policy_rate="3.88", macro_policy_rate_prior="3.81")
    without = {**row, "macro_policy_rate": "", "macro_policy_rate_prior": ""}
    assert rescore.rescore_row(row).score == pytest.approx(
        rescore.rescore_row({**without, "model_version": "8.0.0"}).score)
    assert rescore.rescore_row(row).score != pytest.approx(
        rescore.rescore_row({**row, "model_version": "8.0.0"}).score)


def test_an_older_row_is_rescored_without_macro(_quiet_analysts):
    report = research_report.analyze("TEST", macro_figures=_backdrop())
    row = {**signal_snapshots.snapshot_row(report, NOW), "model_version": "6.0.0"}
    result = rescore.rescore_row(row)
    assert result.rescored and result.unreported_legs == ("macro",)
    assert result.score == pytest.approx(-1.0)
