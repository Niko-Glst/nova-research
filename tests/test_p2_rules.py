"""The rules the owner set after the P1b evals (model 5.0.0)."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from agents import fa_analyst as fa
from agents import html_report
from agents import insider_analyst as ia
from agents import ta_analyst as ta
from common.company_name import plain_company_name, same_company

CUTOFF = datetime(2026, 1, 1, tzinfo=timezone.utc)


def parsed(insider, text, company="TAYLOR WIMPEY PLC ORD 1P"):
    frame = pd.DataFrame([{"Insider": insider, "Text": text, "Value": 100.0, "Shares": 1,
                           "Position": "", "Start Date": pd.Timestamp("2026-11-13")}])
    return ia._parse_rows(frame, CUTOFF, company)[0].category


@pytest.mark.parametrize("insider, text, expected", [
    ("Taylor Wimpey PLC", "Buy Back at price 1.03 per share.", ia.COMPANY),
    ("Taylor Wimpey plc", "Bought at price 1.03 per share.", ia.COMPANY),
    ("Taylor Wimpey PLC", "", ia.OTHER),
    ("Daly (Jennifer)", "Bought at price 1.03 per share.", ia.BUY),
    ("Wimpey (Taylor)", "Bought at price 1.03 per share.", ia.BUY),
])
def test_only_the_companys_own_trades_leave_the_insider_count(insider, text, expected):
    assert parsed(insider, text) == expected


def test_without_a_company_name_an_ordinary_buy_still_counts():
    assert parsed("Daly (Jennifer)", "Bought at price 1.03 per share.", company="") == ia.BUY
    assert not same_company("", "")


@pytest.mark.parametrize("raw, plain", [
    ("TAYLOR WIMPEY PLC ORD 1P", "TAYLOR WIMPEY"),
    ("BARRATT REDROW PLC ORD 10P", "BARRATT REDROW"),
    ("Example plc Ordinary Shares", "Example"),
    ("Fort Ord Company", "Fort Ord"),
])
def test_the_share_class_leaves_the_search_name(raw, plain):
    assert plain_company_name(raw) == plain


def compare(monkeypatch, own, others):
    monkeypatch.setattr(fa, "fetch_fundamentals", lambda peer: others[peer])
    monkeypatch.setattr(fa, "_resolve_peers", lambda *a: (list(others), "Niche", False))
    monkeypatch.setattr(fa, "load_custom_peers", dict)
    return fa.compare_to_peers("ME", own)


def test_a_median_of_two_peers_is_shown_but_not_judged(monkeypatch):
    others = {"A": {"forward_pe": 10.0}, "B": {"forward_pe": 10.0}, "C": {}}
    result = compare(monkeypatch, {"forward_pe": 100.0}, others)
    assert result.count("forward_pe") == 2
    assert result.relative["forward_pe"] == pytest.approx(10.0)
    assert result.judged("forward_pe") is None
    assert result.verdict == "unknown"
    assert "(2 peers, not judged)" in fa.peer_row(result, "forward_pe", 100.0, 10.0)


def test_three_peers_are_enough(monkeypatch):
    others = {name: {"forward_pe": 10.0} for name in "ABC"}
    result = compare(monkeypatch, {"forward_pe": 100.0}, others)
    assert result.judged("forward_pe") == pytest.approx(10.0)
    assert result.verdict == "expensive"


@pytest.mark.parametrize("own, median_value", [(-0.08, -3.5), (-0.08, 0.1), (0.1, -3.5)])
def test_no_ratio_unless_both_values_are_positive(monkeypatch, own, median_value):
    others = {name: {"profit_margin": median_value} for name in "ABC"}
    result = compare(monkeypatch, {"profit_margin": own}, others)
    assert "profit_margin" not in result.relative
    row = fa.peer_row(result, "profit_margin", own, median_value)
    assert f"{own:.1%}" in row and f"{median_value:.1%}" in row and "x " not in row


def bars(last_day):
    index = pd.date_range(end=last_day, periods=30, freq="B", tz="America/New_York")
    volume = [1000.0] * 29 + [250.0]
    return pd.DataFrame({"Close": 10.0, "High": 11.0, "Low": 9.0, "Volume": volume}, index=index)


@pytest.mark.parametrize("now, still_open", [
    (datetime(2026, 11, 25, 15, 54, tzinfo=timezone.utc), True),   # 10:54 New York
    (datetime(2026, 11, 25, 21, 30, tzinfo=timezone.utc), False),  # after the close
    (datetime(2026, 11, 28, 15, 54, tzinfo=timezone.utc), False),  # a later day
])
def test_todays_bar_is_unfinished_until_the_close(now, still_open):
    assert ta.session_still_open(bars("2026-11-25"), now) is still_open


def test_an_open_session_reads_volume_from_the_last_full_day():
    history = bars("2026-11-25")
    indicators = ta.compute_indicators(history)
    assert indicators["volume"] == 250.0
    note = ta.last_full_volume(history, indicators)
    assert indicators["volume"] == 1000.0 and indicators["volume_ratio"] == pytest.approx(1.0)
    assert "session is still open" in note and "2026-11-24" in note


@pytest.mark.parametrize("count, judged", [(2, False), (3, True)])
def test_the_report_colours_a_ratio_only_with_enough_peers(monkeypatch, count, judged):
    others = {name: {"forward_pe": 10.0} for name in "ABC"[:count]}
    result = compare(monkeypatch, {"forward_pe": 100.0}, others)
    assert ("not judged" in fa.peer_row(result, "forward_pe", 100.0, 10.0)) is not judged
    report = SimpleNamespace(fundamental=SimpleNamespace(peer_comparison=result))
    chart = html_report._peer_chart_svg(html_report._peer_bars(report))
    assert ("bar unjudged" in chart) is not judged
    assert ("bar bad" in chart) is judged
