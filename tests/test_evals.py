"""The eval checks, loader and runner (docs/PIPELINE.md section 4)."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from common import codec, replay
from evals import checks, loader, run


def report(signal="unknown", ratio=None, peers=2, buys=1):
    comparison = NS(peer_values={"forward_pe": {f"P{i}": 1.0 for i in range(peers)}})
    return NS(insider=NS(signal=signal, buy_count=buys),
              technical=NS(indicators={"volume_ratio": ratio}),
              fundamental=NS(peer_comparison=comparison))


@pytest.mark.parametrize("name, params, good, bad", [
    ("numbers_match", {"values": {"insider.buy_count": 1}},
     (report(buys=1), ""), (report(buys=3), "")),
    ("missing_is_unknown", {"missing": ["insider"]},
     (report(), "Open-market trades: unknown"),
     (report(), "  Open-market buys:    0   $0.00")),
    ("missing_is_unknown", {"missing": ["volume"]},
     (report(ratio=float("nan")), "volume: unknown"),
     (report(ratio=0.26), "the move lacks conviction")),
    ("peer_count", {},
     (report(), "Trades at 12x the peer median forward P/E (2 peers)."),
     (report(), "Trades at 12x the peer median forward P/E.")),
    ("verdict_change", {},
     (report(), "  BREAKS IF:\n    - revenue shrinks"), (report(), "  BREAKS IF:\n")),
])
def test_each_check_passes_a_good_report_and_fails_a_bad_one(name, params, good, bad):
    assert checks.CHECKS[name](*good, params)[0] == checks.PASS
    assert checks.CHECKS[name](*bad, params)[0] == checks.FAIL


@pytest.mark.parametrize("name, text", [
    ("numbers_match", ""), ("missing_is_unknown", ""), ("peer_count", "no comparison here"),
])
def test_what_code_cannot_judge_is_not_graded(name, text):
    assert checks.CHECKS[name](report(), text, {})[0] == checks.NOT_GRADED


def write_case(directory, **changes):
    data = {"title": "t", "origin": "captured", "source": "s", "base": "X",
            "criteria": {"verdict_change": {"expected": "PASS"}}} | changes
    directory.mkdir(parents=True)
    (directory / "case.yaml").write_text(json.dumps(data), encoding="utf-8")
    return directory


@pytest.mark.parametrize("changes", [
    {"origin": "memory"}, {"source": ""},
    {"criteria": {"nice_layout": {"expected": "PASS"}}},
    {"criteria": {"verdict_change": {}}},
])
def test_the_loader_refuses_an_incomplete_case(tmp_path, changes):
    with pytest.raises(loader.CaseError):
        loader.load_case(write_case(tmp_path / "c", **changes))


def test_every_committed_case_loads():
    assert loader.load_cases()


def test_a_case_without_its_capture_is_skipped_not_passed(tmp_path):
    case = loader.load_case(write_case(tmp_path / "c"))
    assert [r["grade"] for r in run.grade_case(case, tmp_path)] == [run.SKIPPED]


def test_a_missing_leg_cannot_hide_zeros_in_the_text():
    gone = NS(insider=None)
    text = "  Open-market buys:    0   $0.00"
    grade, _ = checks.missing_is_unknown(gone, text, {"missing": ["insider"]})
    assert grade == checks.FAIL


@pytest.mark.parametrize("leg, section", [("insider", "insider"), ("volume", "technical")])
def test_an_absent_section_is_not_graded(leg, section):
    gone = NS(**{section: None})
    assert checks.missing_is_unknown(gone, "", {"missing": [leg]})[0] == checks.NOT_GRADED


def test_a_renamed_indicator_is_an_error_not_a_pass():
    renamed = NS(technical=NS(indicators={}))
    with pytest.raises(KeyError):
        checks.missing_is_unknown(renamed, "", {"missing": ["volume"]})


@pytest.mark.parametrize("grades, code", [
    (["PASS", "FAIL"], 0), (["PASS", "ERROR"], 1), (["SKIPPED"], 1),
])
def test_a_run_that_graded_nothing_or_errored_fails(grades, code):
    rows = [{"case": "c", "criterion": "verdict_change", "grade": g, "expected": "PASS",
             "reason": ""} for g in grades]
    assert run.exit_code(rows) == code
    assert f"{grades.count('SKIPPED')} SKIPPED" in run.results_page(rows, "abc", "now")


def test_a_misspelled_value_path_is_an_error_not_a_fail():
    with pytest.raises(AttributeError):
        checks.numbers_match(report(), "", {"values": {"insider.typo": 1}})


def test_a_net_flow_of_cents_is_not_read_as_zero():
    read = report()
    assert checks.missing_is_unknown(read, "Net flow:  $0.50", {"missing": ["insider"]})[0]         == checks.PASS


def test_a_reconstructed_case_must_change_something(tmp_path):
    with pytest.raises(loader.CaseError, match="changes nothing"):
        loader.load_case(write_case(tmp_path / "c", origin="reconstructed"))


def tape_with(parts, value):
    key = json.dumps(codec.encode(parts), sort_keys=True)
    return {key: [{"ok": codec.encode(value)}]}


def test_an_override_rewrites_only_the_named_answer():
    tape = tape_with(["yfinance", "MP", "info"], {"a": 1})
    tape |= tape_with(["yfinance", "ALB", "info"], {"a": 1})
    changed = replay.apply_overrides(tape, [(["yfinance", "MP", "info"], lambda v: {"a": 2})])
    assert sorted(codec.decode(e[0]["ok"])["a"] for e in changed.values()) == [1, 2]
    assert all(codec.decode(e[0]["ok"])["a"] == 1 for e in tape.values())


def test_an_override_that_matches_nothing_raises():
    with pytest.raises(replay.ReplayMiss, match="matches no recorded answer"):
        replay.apply_overrides({}, [(["yfinance", "MP", "info"], lambda v: v)])


@pytest.mark.parametrize("volume, text, grade", [
    (900, "Today's session is still open", checks.PASS),
    (250, "Today's session is still open", checks.FAIL),   # still the unfinished bar
    (800, "Today's session is still open", checks.FAIL),   # some other day
    (900, "", checks.FAIL),                                # not said
])
def test_the_last_full_day_passes_only_when_used_and_said(volume, text, grade):
    read = NS(technical=NS(indicators={"volume": volume, "volume_ratio": 1.0}))
    params = {"missing": ["volume"], "full_day_volume": 900}
    assert checks.missing_is_unknown(read, text, params)[0] == grade
