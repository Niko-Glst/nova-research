"""Stage 3a: the book, the data check, the order of a run and the thesis check."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from agents import report_archive, signal_snapshots
from common import replay, run_mode
from config.settings import load_pipeline_config
from portfolio import datacheck, run, thesis_check
from portfolio.book import BookError, load_book

CONFIG = load_pipeline_config()
SATURDAY = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)


def _position(symbol="AAA.AS", currency="EUR", **changes):
    return {"symbol": symbol, "symbol_verified": True, "name": symbol, "type": "stock",
            "quantity": 2.0, "currency": currency, "entry_date": "2026-01-05",
            "average_price": 10.0, **changes}


def _book(tmp_path, *positions, **changes):
    raw = {"as_of": "2026-11-27", "cash": {"EUR": 5.0},
           "positions": list(positions) or [_position(), _position("BBB", "USD")], **changes}
    path = tmp_path / "book.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _bars(last: str, close=20.0, count=10):
    index = pd.bdate_range(end=last, periods=count, tz="UTC")
    return pd.DataFrame({"Close": [close] * count}, index=index)


def _data_check(last="2026-11-27", currencies=None, bars=None):
    currencies = {"AAA.AS": "EUR", "BBB": "USD", "IWDE.AS": "EUR", **(currencies or {})}

    def history(symbol):
        if bars and symbol in bars:
            return bars[symbol]
        return _bars(last, 1.1 if symbol.endswith("=X") else 20.0)

    def check(holdings, cash, now, config):
        return datacheck.check(holdings, cash, now, config, history, currencies.get)

    return check


class TestBook:
    def test_a_valid_book_loads(self, tmp_path):
        book = load_book(_book(tmp_path))
        assert [p.symbol for p in book.positions] == ["AAA.AS", "BBB"]
        assert book.as_of == date(2026, 11, 27)

    @pytest.mark.parametrize("changes, message", [
        ({"symbol_verified": False}, "symbol_verified"),
        ({"quantity": 0}, "above zero"),
        ({"quantity": "two"}, "not a number"),
        ({"type": "turbo"}, "type must be"),
        ({"thesis": {"exit_levels": {"stop": 1}}}, "exit_levels"),
    ])
    def test_a_doubtful_position_stops(self, tmp_path, changes, message):
        with pytest.raises(BookError, match=message):
            load_book(_book(tmp_path, _position(**changes)))

    def test_a_duplicate_and_negative_cash_stop(self, tmp_path):
        with pytest.raises(BookError, match="more than once"):
            load_book(_book(tmp_path, _position(), _position()))
        with pytest.raises(BookError, match="below zero"):
            load_book(_book(tmp_path, cash={"EUR": -1.0}))


class TestStaleness:
    @pytest.mark.parametrize("symbol, last, now, missed", [
        # Monday morning: Friday is the last finished session.
        ("AAA.AS", date(2026, 11, 27), datetime(2026, 11, 30, 8, tzinfo=timezone.utc), 0),
        # Monday after the close in Amsterdam, not yet in New York.
        ("AAA.AS", date(2026, 11, 27), datetime(2026, 11, 30, 17, tzinfo=timezone.utc), 1),
        ("BBB", date(2026, 11, 27), datetime(2026, 11, 30, 17, tzinfo=timezone.utc), 0),
        # Thanksgiving is not a missing session.
        ("BBB", date(2026, 11, 25), datetime(2026, 11, 27, 12, tzinfo=timezone.utc), 0),
        # Christmas in Frankfurt: 24 and 25 December are closed.
        ("CCC.DE", date(2026, 12, 23), datetime(2026, 12, 28, 8, tzinfo=timezone.utc), 0),
    ])
    def test_missed_sessions(self, symbol, last, now, missed):
        assert datacheck.missed_sessions(last, symbol, now, CONFIG) == missed

    def test_one_missing_session_warns_two_stop(self):
        warn = _data_check("2026-11-26")({"AAA.AS": "EUR"}, [], SATURDAY, CONFIG)
        assert not warn.errors and "1 session missing" in warn.warnings[0]
        stop = _data_check("2026-11-25")({"AAA.AS": "EUR"}, [], SATURDAY, CONFIG)
        assert "stale" in stop.errors[0]

    def test_an_open_session_is_not_a_close(self):
        bars = _bars("2026-11-27", 20.0)
        bars.iloc[-1] = 99.0
        check = _data_check(bars={"AAA.AS": bars})(
            {"AAA.AS": "EUR"}, [], datetime(2026, 11, 27, 10, tzinfo=timezone.utc), CONFIG)
        assert check.quotes["AAA.AS"].close == 20.0

    def test_wrong_currency_and_unknown_exchange_stop(self):
        check = _data_check(currencies={"AAA.AS": "USD"})(
            {"AAA.AS": "EUR", "X.ZZ": "EUR"}, [], SATURDAY, CONFIG)
        assert any("the book says EUR" in e for e in check.errors)
        assert any("no exchange calendar" in e for e in check.errors)

    def test_pence_are_a_hundredth_of_a_pound(self):
        check = _data_check()({}, ["GBp"], SATURDAY, CONFIG)
        assert check.fx["GBp"] == pytest.approx(110.0)
        assert check.to_eur(110.0, "GBp") == pytest.approx(1.0)


class TestThesisCheck:
    def _position(self, tmp_path, thesis):
        return load_book(_book(tmp_path, _position(thesis=thesis))).positions[0]

    def test_nothing_stored(self, tmp_path):
        empty = {"catalysts": None, "proves_it_wrong": None, "exit_levels": None}
        result = thesis_check.check(self._position(tmp_path, empty), 20.0)
        assert result["status"] == thesis_check.NO_THESIS

    def test_a_level_fires_and_text_is_kept(self, tmp_path):
        position = self._position(tmp_path, {"catalysts": "orders",
                                             "exit_levels": {"below": 25.0}})
        result = thesis_check.check(position, 20.0)
        assert result["status"] == "exit level reached" and result["fired"]
        assert result["catalysts"] == "orders"

    def test_text_only_is_not_machine_checked(self, tmp_path):
        position = self._position(tmp_path, {"proves_it_wrong": "margins fall"})
        assert "not machine-checkable" in thesis_check.check(position, 20.0)["status"]


def _report(symbol, peers=True):
    return SimpleNamespace(symbol=symbol, verdict="mixed", score=0.1, confidence=0.9,
                           errors={}, thesis=None, peers=peers)


@pytest.fixture
def writers(monkeypatch):
    """Report and snapshot writers that only note what they were asked to write."""
    written = SimpleNamespace(reports=[], snapshots=[])
    monkeypatch.setattr(report_archive, "save_report",
                        lambda report, *a, **k: written.reports.append(report.symbol))
    monkeypatch.setattr(signal_snapshots, "has_peer_read", lambda report: report.peers)
    monkeypatch.setattr(signal_snapshots, "record",
                        lambda report: written.snapshots.append(report.symbol)
                        or signal_snapshots.SnapshotResult("recorded"))
    return written


def _run(tmp_path, analyze=_report, check=None, **options):
    return run.run(_book(tmp_path), tmp_path / "runs", tmp_path / "reports", now=SATURDAY,
                   analyze=analyze, check_data=check or _data_check(), **options)


class TestRun:
    def test_one_macro_read_for_every_analysis(self, tmp_path, writers):
        reads, seen = [], []

        def analyze(symbol, macro_figures=None):
            seen.append(macro_figures)
            return _report(symbol)

        def read_macro():
            reads.append(1)
            return [{"label": "Rate", "series": "DFF", "value": 4.0, "date": "2026-11-27",
                     "note": ""}]

        _run(tmp_path, analyze=analyze, read_macro=read_macro)
        assert len(reads) == 1 and len(seen) == 2 and seen[0] is seen[1] is not None

    def test_a_complete_run(self, tmp_path, writers):
        result = _run(tmp_path)
        manifest = json.loads((result.folder / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["complete"] and not manifest["errors"]
        assert writers.reports == writers.snapshots == ["AAA.AS", "BBB"]
        # 2 x 20 EUR + 2 x 20 USD at 1.1 + 5 EUR cash
        assert manifest["valuation"]["total_eur"] == pytest.approx(81.36)
        assert "archive/AAA.AS_" in manifest["research"]["AAA.AS"]["report"]
        assert (result.folder / "inputs" / "tape.json").exists()
        assert (result.folder / "index.html").exists()

    def test_a_second_run_never_overwrites(self, tmp_path, writers):
        first, second = _run(tmp_path), _run(tmp_path)
        assert [first.folder.name, second.folder.name] == ["2026-11-28", "2026-11-28-2"]

    def test_stale_data_writes_no_history(self, tmp_path, writers):
        result = _run(tmp_path, check=_data_check("2026-11-20"))
        assert not result.ok and not result.manifest["complete"]
        assert not writers.reports and not writers.snapshots

    def test_one_failed_analysis_writes_no_history(self, tmp_path, writers):
        def analyze(symbol):
            if symbol == "BBB":
                raise RuntimeError("no data")
            return _report(symbol)

        result = _run(tmp_path, analyze)
        assert "BBB: analysis failed" in result.manifest["errors"][0]
        assert not writers.reports
        assert (result.folder / "inputs" / "tape.json").exists()

    def test_a_missing_analyst_writes_no_history(self, tmp_path, writers):
        def analyze(symbol):
            report = _report(symbol)
            report.errors = {"insider": "timeout"} if symbol == "BBB" else {}
            return report

        result = _run(tmp_path, analyze)
        assert result.manifest["errors"] == ["BBB: insider failed -- timeout"]
        assert not result.manifest["complete"] and not writers.reports

    def test_an_unwritable_index_is_not_complete(self, tmp_path, writers, monkeypatch):
        def broken(manifest):
            raise OSError("locked")

        monkeypatch.setattr(run, "render_index", broken)
        result = _run(tmp_path)
        manifest = json.loads((result.folder / "manifest.json").read_text(encoding="utf-8"))
        assert not manifest["complete"] and "index not written" in manifest["errors"][0]
        assert not (result.folder / "index.html").exists()

    def test_a_dry_run_writes_no_history(self, tmp_path, writers):
        result = _run(tmp_path, dry_run=True)
        assert result.ok and not result.manifest["complete"]
        assert result.folder.name == "2026-11-28-dry"
        assert not writers.reports and not writers.snapshots

    def test_a_failed_write_is_listed(self, tmp_path, writers, monkeypatch):
        def record(report):
            if report.symbol == "BBB":
                raise OSError("locked")
            return signal_snapshots.SnapshotResult("recorded")

        monkeypatch.setattr(signal_snapshots, "record", record)
        result = _run(tmp_path)
        assert not result.manifest["complete"]
        assert "locked" in result.manifest["errors"][0]
        assert "snapshot AAA.AS" in result.manifest["written"]

    def test_no_peers_and_an_existing_snapshot_are_named(self, tmp_path, writers, monkeypatch):
        monkeypatch.setattr(
            signal_snapshots, "record",
            lambda report: signal_snapshots.SnapshotResult("exists", "2026-11-27", "earlier"))
        result = _run(tmp_path, lambda s: _report(s, peers=s == "BBB"))
        research = result.manifest["research"]
        assert research["AAA.AS"]["snapshot"] == "not recorded: no peer comparison"
        assert research["BBB"]["snapshot"] == (
            "already recorded for the close of 2026-11-27 (recorded_at earlier)")

    def test_replaying_a_run_capture_cannot_write_history(self, tmp_path, writers):
        result = _run(tmp_path, dry_run=True)
        with (replay.replay(result.folder / "inputs", strict=False),
              pytest.raises(run_mode.ReplayWriteError)):
            run_mode.refuse_in_replay("pipeline")
