"""Importing your own statement: what is written, what is left open, what stops."""

from __future__ import annotations

import pandas as pd
import pytest

from portfolio import importer
from portfolio.book import load_book
from tests.test_performance import ROWS, _statement


def _bars(low=49.0, high=51.0):
    def bars(symbol, start):
        index = pd.bdate_range(start, periods=60)
        return pd.DataFrame({"Low": low, "High": high, "Close": 50.0, "Stock Splits": 0.0},
                            index=index)

    return bars


def _import(tmp_path, bars=None, symbols=("AA.AS",)):
    source = _statement(tmp_path / "mine.csv", ROWS)
    return importer.import_statement(
        source, tmp_path / "book.yaml", tmp_path / "map.yaml", tmp_path / "exports",
        search=lambda isin: list(symbols), bars=bars or _bars(), currency_of=lambda s: "EUR")


def test_a_statement_becomes_a_book_the_pipeline_reads(tmp_path):
    _, instruments = _import(tmp_path)
    book = load_book(tmp_path / "book.yaml")
    assert [(p.symbol, p.quantity, p.average_price) for p in book.positions] == [
        ("AA.AS", 10.0, 50.0)]
    assert book.cash == {"EUR": 1100.0} and len(book.flows) == 3
    assert instruments == {"AA": {"currency": "EUR", "symbol": "AA.AS"}}
    assert (tmp_path / "exports" / "mine.csv").exists()


def test_a_listing_that_does_not_fit_the_trades_is_left_open(tmp_path):
    book, instruments = _import(tmp_path, _bars(90.0, 95.0))
    assert book["positions"][0]["symbol"] == importer.UNKNOWN
    assert book["positions"][0]["symbol_verified"] is False
    assert instruments["AA"]["symbol"] is None
    assert "estimate" not in instruments["AA"]  # consent is the user's to give


def test_existing_files_are_never_overwritten(tmp_path):
    (tmp_path / "book.yaml").write_text("mine", encoding="utf-8")
    with pytest.raises(importer.ImportProblem, match="not overwritten"):
        _import(tmp_path)
    assert (tmp_path / "book.yaml").read_text(encoding="utf-8") == "mine"
    assert not (tmp_path / "map.yaml").exists()


def test_a_missing_file_stops(tmp_path):
    with pytest.raises(importer.ImportProblem, match="no file"):
        importer.import_statement(tmp_path / "nothing.csv", tmp_path / "b", tmp_path / "m")


def test_a_sold_position_is_not_held():
    trades = pd.DataFrame({
        "day": pd.to_datetime(["2026-01-02", "2026-01-09"]), "isin": "AA", "name": "X",
        "quantity": [5.0, -5.0], "price": [10.0, 11.0], "currency": "EUR"})
    assert importer.positions_of(trades) == {}


def test_a_sale_listed_before_its_purchase_leaves_nothing():
    trades = pd.DataFrame({
        "day": pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-09"]), "isin": "AA",
        "name": "X", "quantity": [-4.0, 16.0, -12.0], "price": [15.0, 14.0, 21.0],
        "currency": "EUR"})
    assert importer.positions_of(trades) == {}


def test_a_fund_name_cut_short_by_the_broker_is_still_a_fund(tmp_path):
    rows = [("01-01-2026", "", "flatex Deposit", "EUR", "1.000,00"),
            ("02-01-2026", "AA", "Koop 10 @ 50 EUR", "EUR", "-500,00")]
    source = _statement(tmp_path / "mine.csv", rows)
    raw = source.read_text(encoding="utf-8").replace(",X,AA,", ",ISHARES EXAMPLE INDEX FD SHRT,AA,")
    source.write_text(raw, encoding="utf-8")
    book, _ = importer.build(source, search=lambda q: ["AA.AS"], bars=_bars(),
                             currency_of=lambda s: "EUR")
    assert book["positions"][0]["type"] == "etf"


def test_the_same_ticker_is_tried_on_other_exchanges():
    found = list(importer.candidates("XX", "FOO UCITS ETF", "EUR",
                                     lambda query: ["FOO.L"] if query == "XX" else []))
    assert found[:3] == ["FOO.L", "FOO.AS", "FOO.DE"]
