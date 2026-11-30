"""The desk note: percentages only, noise called noise, conclusion last, no stale PDF."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from portfolio import desk_note, note_data
from portfolio.note_data import NoteError

# Numbers that appear nowhere else: none may reach the note.
TOTAL, CASH, VALUE, QUANTITY, WEEK_VALUE = 98765.43, 4321.0, 94444.43, 7777.0, 55555.0


def _window(weeks, start, end):
    return {"weeks": weeks, "requested": weeks, "start": start, "end": end, "m2": 0.05,
            "book_return": 0.06, "benchmark_return": 0.05, "risk_free_return": 0.02,
            "book_volatility": 0.02, "benchmark_volatility": 0.018, "estimated_weeks": 3,
            "max_estimated_share": 0.01}


def _beta(value):
    return {"value": value, "standard_error": 0.1, "t": 1.0, "p": 0.3}


def _fit(value_beta=0.0, weeks=95):
    return {"status": "ok", "weeks": weeks, "start": "2025-01-03", "end": "2026-09-25",
            "alpha": {"times_52": 0.01, "standard_error_times_52": 0.06, "p": 0.8},
            "below_minimum": weeks < 52, "adjusted_r_squared": 0.7,
            "betas": {name: _beta(value_beta if name == "HML" else 0.1)
                      for name in desk_note.FACTOR_NAMES}}


def _manifest(**changes):
    rule = {"annual_return": 0.2, "volatility": 0.2, "sharpe": 1.0, "max_drawdown": -0.3,
            "deflated_sharpe": 0.99, "deflated_sharpe_vs_equal": None}
    manifest = {
        "run_date": "2026-11-29", "model_version": "5.0.0", "git_commit": "abc1234def",
        "complete": True, "dry_run": False, "portfolio_only": False, "errors": [],
        "book_as_of": "2026-11-27",
        "warnings": [r"cash of EUR 4,321 moved; see C:\Users\someone\book.yaml"],
        "valuation": {"total_eur": TOTAL, "cash_eur": CASH, "positions": [
            {"symbol": "AAA", "name": "Alpha Co", "quantity": QUANTITY, "close": 12.0,
             "value_eur": VALUE, "weight": VALUE / TOTAL}]},
        "research": {"AAA": {"verdict": "mixed", "score": 0.1}},
        "thesis_check": {"AAA": {"status": "no thesis stored", "fired": ["close 12.00 EUR"]}},
        "portfolio": {
            "benchmark": {"symbol": "IDX.AS", "name": "test index"},
            "m2": [_window(104, "2025-01-03", "2026-11-27"),
                   _window(60, "2025-10-03", "2026-11-27")],
            "estimated": ["XX"], "unavailable": [], "rules": {"only stocks and ETFs": True},
            "factors": {"status": "ok", "factors_through": "2026-09-25",
                        "book_weeks_after_factor_data": 9, "book_estimated_weeks": 3,
                        "book": _fit(), "book_without_estimates": _fit(-0.9, 30),
                        "holdings": {"AAA": {**_fit(), "type": "etf"}}, "holdings_tested": 1,
                        "bonferroni_alpha": 0.05},
            "allocation": {"status": "tested", "out_of_sample_weeks": 200, "start": "2022-01-07",
                           "end": "2026-11-27", "negative_rate_weeks": 12, "trials": 4,
                           "weights": {}, "rebalanced": "2026-11-06",
                           "rules": {"equal weight": rule}, "benchmark": rule},
            "forward": None},
    }
    manifest.update(changes)
    return manifest


def _folder(tmp_path, manifest=None, drift=0.0):
    folder = tmp_path / "run"
    folder.mkdir(exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps(manifest or _manifest()), encoding="utf-8")
    days = pd.date_range("2025-01-03", "2026-11-27", freq="W-FRI")
    rng = np.random.default_rng(0)
    bench = rng.normal(0.002, 0.02, len(days))
    pd.DataFrame({
        "friday": days, "value": WEEK_VALUE, "flow": 0.0, "estimated": 0.0,
        "book_return": bench + drift + rng.normal(0, 0.001, len(days)),
        "benchmark_return": bench, "risk_free": -0.0001}).to_csv(folder / "weekly.csv",
                                                                 index=False)
    return folder


def _page(tmp_path, **options):
    return desk_note.render(note_data.load(_folder(tmp_path, **options)))


def _text(page):
    return re.sub(r"<[^>]+>", " ", re.sub(r"<style>.*?</style>", " ", page, flags=re.DOTALL))


class TestNoAmounts:
    def test_no_value_quantity_price_or_path_appears(self, tmp_path):
        text = _text(_page(tmp_path))
        for amount in (TOTAL, CASH, VALUE, QUANTITY, WEEK_VALUE, QUANTITY * 12):
            for spelling in note_data._spellings(amount):
                assert spelling not in text, spelling
        assert "EUR 4" not in text and "Users" not in text and "12.00 EUR" not in text
        # The warning is kept, with what was in it named as withheld.
        assert note_data.WITHHELD in text and note_data.PATH_WITHHELD in text

    @pytest.mark.parametrize("text", ["EUR 12", "12 EUR", "$3.5bn", "4,2 €", "total 98,765",
                                      r"C:\Users\me", "file:///c/x"])
    def test_the_guard_finds(self, text):
        assert note_data.find_amounts(text, {TOTAL})

    @pytest.mark.parametrize("text", [
        r"wrote C:\Users\me\My Projects\some repo\runs\x.json",
        "see /home/me/my folder/x.csv", r"see runs\2026-11-29\x.json"])
    def test_a_path_with_spaces_goes_to_the_end_of_the_line(self, text):
        got = note_data.scrub(text, set())
        assert got.endswith(note_data.PATH_WITHHELD) and "x." not in got

    @pytest.mark.parametrize("text", ["60 weeks", "+21.1%", "hedged to EUR and the book",
                                      "EURUSD=X", "p 0.91 over 104 weeks"])
    def test_the_guard_leaves_alone(self, text):
        assert not note_data.find_amounts(text, {TOTAL, 60.0, 104.0})


class TestContent:
    def test_title_and_conclusion_last(self, tmp_path):
        page = _page(tmp_path)
        assert " vs " in re.search(r"<h1>(.*?)</h1>", page).group(1)
        assert re.findall(r"<h2>(.*?)</h2>", page)[-1] == "Conclusion"
        assert "IDX.AS" in page and "test index" in page

    def test_a_tiny_gap_is_called_noise_and_negative_rates_are_counted(self, tmp_path):
        page = _page(tmp_path)
        ending = page[page.index("<h2>Conclusion</h2>"):]
        assert desk_note.NOISE in ending and "beats" not in ending
        assert "negative risk-free rate in this window: 100" in page

    def test_a_large_gap_is_still_not_called_a_signal(self, tmp_path):
        page = _page(tmp_path, drift=0.01)
        assert "not called a signal" in page

    def test_no_weight_without_a_passing_rule(self, tmp_path):
        page = _page(tmp_path)
        assert "no weight is recommended" in page and "passes both tests" not in page
        assert "99%" in page and "Current weights, not a recommendation" in page

    def test_loadings_that_differ_are_named(self, tmp_path):
        data = note_data.load(_folder(tmp_path))
        assert desk_note.loadings_that_differ(data.portfolio["factors"]) == [
            desk_note.FACTOR_NAMES["HML"]]

    def test_weights_with_cash_add_to_all(self, tmp_path):
        assert re.search(r"Total \(rounded\)</td><td>100\.0%", _page(tmp_path))

    def test_parts_that_were_not_computed_say_so(self, tmp_path):
        manifest = _manifest(portfolio_only=True)
        manifest["portfolio"].update(
            factors={"status": "not computed: no files"},
            allocation={"status": "not enough history", "rules": {}},
            forward={"status": "not computed: x"})
        page = _page(tmp_path, manifest=manifest)
        for words in ("not computed: no files", "not enough history", "not computed: x",
                      "no holdings table", "The factor exposure was not computed"):
            assert words in page, words

    def test_a_holding_without_a_factor_test_is_named(self, tmp_path):
        manifest = _manifest()
        manifest["portfolio"]["factors"]["holdings"]["BBB"] = {
            "status": "not computed: BBB: no price history at EUR 4,321", "weeks": 0}
        page = _page(tmp_path, manifest=manifest)
        assert "Holdings without a factor test: BBB: BBB: no price history" in page
        assert "4,321" not in page

    def test_the_windows_carry_the_run_s_own_figures(self, tmp_path):
        manifest = _manifest()
        manifest["portfolio"]["m2"][0].update(m2=0.1234, book_return=0.2345,
                                              benchmark_return=0.3456)
        text = _text(_page(tmp_path, manifest=manifest))
        for figure in ("+12.3%", "+23.4%", "+34.6%"):
            assert figure in text, figure

    def test_a_followed_return_is_shown_as_percentages(self, tmp_path):
        manifest = _manifest()
        manifest["portfolio"]["forward"] = {
            "status": "ok", "frozen_close": "2026-11-27", "end": "2026-12-04",
            "weights_return": 0.011, "benchmark_return": 0.004, "missing": [],
            "book_changed": True, "covered_weight": 1.0}
        page = _page(tmp_path, manifest=manifest)
        assert "+1.1% against +0.4%" in page and "changed since" in page

    def test_the_note_refuses_itself_on_a_leak(self, tmp_path):
        manifest = _manifest()
        manifest["portfolio"]["benchmark"]["name"] = "worth EUR 5"
        with pytest.raises(NoteError, match="amount|check"):
            _page(tmp_path, manifest=manifest)


class TestUndefinedTests:
    def test_an_undefined_p_reads_as_noise_in_a_sentence(self):
        assert desk_note._verdict(float("nan")) == desk_note.NOISE
        assert desk_note._verdict(0.01).startswith("is unlikely")

    def test_a_window_without_weeks_stops(self, tmp_path):
        manifest = _manifest()
        manifest["portfolio"]["m2"] = [_window(104, "2030-01-04", "2030-02-01")]
        with pytest.raises(NoteError, match="usable week"):
            _page(tmp_path, manifest=manifest)


class TestRefusals:
    @pytest.mark.parametrize("changes", [{"errors": ["x"]}, {"complete": False},
                                         {"dry_run": True}, {"portfolio": None}])
    def test_an_unfinished_run_is_not_written_up(self, tmp_path, changes):
        with pytest.raises(NoteError):
            note_data.load(_folder(tmp_path, _manifest(**changes)))


class TestWriting:
    def _evals(self, tmp_path):
        results = tmp_path / "results"
        results.mkdir()
        (results / "2026-11-28_1.md").write_text(
            "# Eval results 2026-11-28 15:34\n\nCommit: `a8965dc`\n\n"
            "**8 of 8 graded checks pass.** Not counted: 0 SKIPPED.\n\n"
            "- peer_count: 1 of 1 pass\n", encoding="utf-8")
        return results

    def test_evals_are_copied_into_the_run_and_read_from_there(self, tmp_path):
        folder = _folder(tmp_path)
        page, pdf = desk_note.write(folder, lambda h, p: p.write_bytes(b"%PDF"),
                                    self._evals(tmp_path))
        assert (folder / note_data.EVALS_COPY).exists() and pdf.exists()
        text = page.read_text(encoding="utf-8")
        assert "8 of 8 graded checks pass" in text and "grades are of other code" in text

    def test_a_refused_folder_gets_no_files(self, tmp_path):
        folder = _folder(tmp_path, _manifest(complete=False))
        with pytest.raises(NoteError):
            desk_note.write(folder, lambda h, p: None, self._evals(tmp_path))
        assert not (folder / note_data.EVALS_COPY).exists()
        assert not (folder / "evals_results.md").exists()

    def test_a_year_in_a_date_is_not_an_amount(self):
        assert not note_data.find_amounts("from 2025-01-03 on", {2025.0})

    def test_a_failed_print_leaves_no_old_pdf(self, tmp_path):
        folder = _folder(tmp_path)
        (folder / desk_note.PDF_NAME).write_bytes(b"old")

        def broken(page, target):
            raise NoteError("no Edge")

        with pytest.raises(NoteError):
            desk_note.write(folder, broken)
        assert (folder / desk_note.HTML_NAME).exists()
        assert not (folder / desk_note.PDF_NAME).exists()
