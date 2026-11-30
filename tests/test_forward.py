"""Following frozen weights forward: written once, no look-back, nothing filled in."""

from pathlib import Path

import pandas as pd
import pytest

from common import run_mode
from portfolio import forward, run_index

BENCH = {"symbol": "IDX.AS", "currency": "EUR"}
HELD = {"A.AS": 3.0, "B": 1.0}


def _series(before, after, end="2026-12-04"):
    index = pd.bdate_range("2026-11-16", end)
    return pd.Series([before if d <= pd.Timestamp("2026-11-27") else after for d in index], index)


def _history(prices):
    def history(symbol, start):
        if symbol not in prices:
            raise ValueError("no data")
        return prices[symbol]

    return history


def _freeze(tmp_path, weights=None, currencies=None):
    path = tmp_path / "forward.yaml"
    forward.freeze("2026-11-27", weights or {"A.AS": 3.0, "B": 1.0},
                   currencies or {"A.AS": "EUR", "B": "USD"}, HELD, path)
    return path


PRICES = {"A.AS": _series(10.0, 11.0), "B": _series(20.0, 20.0), "IDX.AS": _series(5.0, 5.1),
          "EURUSD=X": _series(1.10, 1.00)}


def test_weights_are_normalised_and_written_once(tmp_path):
    path = _freeze(tmp_path)
    assert forward.load(path)["weights"] == {"A.AS": 0.75, "B": 0.25}
    assert forward.freeze("2026-12-31", {"C": 1.0}, {"C": "EUR"}, {"C": 1}, path) is False
    assert forward.load(path)["frozen_close"] == "2026-11-27"


def test_a_replay_cannot_freeze(tmp_path):
    with run_mode.replaying(), pytest.raises(run_mode.ReplayWriteError):
        _freeze(tmp_path)


def test_the_return_in_euro_since_the_frozen_close(tmp_path):
    result = forward.measure(forward.load(_freeze(tmp_path)), BENCH, HELD, _history(PRICES))
    # A +10%; B flat in dollars while the dollar gains 10% on the euro.
    assert result["weights_return"] == pytest.approx(0.75 * 0.10 + 0.25 * 0.10)
    assert result["benchmark_return"] == pytest.approx(0.02)
    assert result["end"] == "2026-12-04" and not result["book_changed"]


def test_before_a_new_close_there_is_no_return(tmp_path):
    prices = {k: v[:"2026-11-27"] for k, v in PRICES.items()}
    result = forward.measure(forward.load(_freeze(tmp_path)), BENCH, HELD, _history(prices))
    assert result["status"] == "no close after the frozen one yet"
    assert "weights_return" not in result


def test_a_missing_instrument_is_named_and_not_counted_as_flat(tmp_path):
    prices = {k: v for k, v in PRICES.items() if k != "B"}
    result = forward.measure(forward.load(_freeze(tmp_path)), BENCH, {"A.AS": 3.0},
                             _history(prices))
    assert result["missing"] == ["B"] and result["covered_weight"] == 0.75
    assert result["weights_return"] == pytest.approx(0.10) and result["book_changed"]
    page = run_index._forward(result)
    assert "B" in page and "75%" in page and "changed since" in page


def test_the_end_is_the_latest_day_all_have(tmp_path):
    prices = {**PRICES, "B": PRICES["B"][:"2026-12-01"]}
    result = forward.measure(forward.load(_freeze(tmp_path)), BENCH, HELD, _history(prices))
    assert result["end"] == "2026-12-01"


def test_only_a_complete_live_run_freezes(tmp_path, monkeypatch):
    from agents import report_archive, signal_snapshots
    from portfolio import stage
    from tests.test_pipeline import SATURDAY, _book, _data_check, _report

    monkeypatch.setattr(report_archive, "save_report", lambda *a, **k: None)
    monkeypatch.setattr(signal_snapshots, "has_peer_read", lambda report: False)

    def figures(book, now, config):
        return stage.Portfolio(summary={"m2": [], "rules": {}, "fx_note": ""},
                               frozen_close="2026-11-27", weights={"AAA.AS": 0.5, "BBB": 0.5})

    source = tmp_path / "statement.csv"
    source.write_text("x", encoding="utf-8")
    book = _book(tmp_path, source=str(source))
    target = tmp_path / "frozen.yaml"

    def go(**options):
        from portfolio import run

        return run.run(book, tmp_path / "runs", tmp_path / "reports", now=SATURDAY,
                       analyze=_report, check_data=_data_check(), portfolio=figures,
                       forward_path=target, **options)

    assert go(dry_run=True).ok and not target.exists()
    result = go()
    assert result.manifest["complete"] and target.exists()
    assert forward.load(target)["quantities"] == {"AAA.AS": 2.0, "BBB": 2.0}


def test_a_failed_freeze_is_a_warning_not_a_failed_run(monkeypatch):
    from types import SimpleNamespace

    from portfolio import run

    def broken(*args):
        raise OSError("locked")

    monkeypatch.setattr(forward, "freeze", broken)
    book = SimpleNamespace(positions=[SimpleNamespace(symbol="A", currency="EUR", quantity=1)])
    manifest = {"written": [], "warnings": [], "errors": [], "complete": True}
    run._freeze_weights(book, SimpleNamespace(weights={"A": 1.0}, frozen_close="2026-11-27"),
                        Path("unused"), manifest)
    assert manifest["complete"] and not manifest["errors"]
    assert "not frozen" in manifest["warnings"][0]


def test_a_replay_never_reads_the_live_weights(tmp_path, monkeypatch):
    live = tmp_path / "live.yaml"
    live.write_text("frozen_close: 2026-11-27", encoding="utf-8")
    monkeypatch.setattr(forward, "PATH", live)
    assert forward.load()["frozen_close"]
    with run_mode.replaying():
        with pytest.raises(ValueError, match="no frozen weights"):
            forward.load()
        assert forward.load(live)["frozen_close"]  # a named copy is read
