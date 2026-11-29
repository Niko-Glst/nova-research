"""Build the private book and instrument map from your own broker statement.

Every listing is checked against your own trades. One that cannot be verified is
left for you to fill in; the pipeline stops on it rather than guess.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import pandas as pd
import yaml
import yfinance as yf

from common.rate_limit import get_limiter
from config.settings import ROOT_DIR, load_pipeline_config
from portfolio import performance, stage
from portfolio.book import BOOK_PATH
from portfolio.datacheck import fetch_currency
from portfolio.degiro import read_statement

STATEMENT_DIR = ROOT_DIR / "data" / "book" / "exports"
UNKNOWN = "UNKNOWN"
HISTORY_YEARS = 5
# Brokers cut fund names short, so an issuer of only funds counts too (not one
# that is itself a listed share, such as Invesco or Amundi).
_FUND_WORDS = ("UCITS", "ETF", "ETC", "ISHARES", "VANGUARD", "XTRACKERS", "SPDR", "LYXOR",
               "VANECK")
_NAME_NOISE = {"UCITS", "ETF", "ETC", "N.V.", "NV", "SA", "INC", "INC.", "PLC", "CORP", "CORP.",
               "CLASS", "A", "B", "ACC", "DIS", "USD", "EUR", "(ACC)", "1C"}
# Yahoo suffixes where an instrument quoted in this currency may be listed.
_SUFFIXES = {"EUR": (".AS", ".DE", ".PA", ".BR", ".MI"), "USD": ("", ".L"),
             "GBp": (".L",), "GBP": (".L",)}


class ImportProblem(ValueError):
    """Nothing was written."""


def search_symbols(query: str) -> list[str]:
    """Yahoo listings for an ISIN or a name. This sends the query to Yahoo."""
    get_limiter("yfinance").wait()
    return [quote["symbol"] for quote in yf.Search(query, max_results=8).quotes]


def candidates(isin: str, name: str, currency: str, search: Callable):
    """Listings to try, in order: by ISIN, by name, then the same tickers elsewhere."""
    seen: list[str] = []
    # Brokers cut names short and add words Yahoo does not know.
    words = [w for w in name.split() if w.upper() not in _NAME_NOISE]
    for query in (isin, " ".join(words[:4]), " ".join(words[:2])):
        if not query:
            continue
        for symbol in search(query):
            if symbol not in seen:
                seen.append(symbol)
                yield symbol
    for base in [s.split(".")[0] for s in list(seen)]:
        for suffix in _SUFFIXES.get(currency, ()):
            symbol = base + suffix
            if symbol not in seen:
                seen.append(symbol)
                yield symbol


def positions_of(trades: pd.DataFrame) -> dict[str, dict]:
    """Per ISIN still held: quantity, average price without costs, first buy."""
    out = {}
    for isin, rows in trades.groupby("isin", sort=False):
        quantity = cost = 0.0
        first = None
        for row in rows.itertuples():
            if row.quantity > 0:
                first = first or row.day
                quantity += row.quantity
                cost += row.quantity * row.price
            elif quantity:
                cost *= max(quantity + row.quantity, 0) / quantity
                quantity += row.quantity
                if quantity <= 1e-9:
                    quantity = cost = 0.0
                    first = None
        # The sum decides what is held: a sale may be listed before its purchase.
        total = float(rows["quantity"].sum())
        if total > 1e-9 and quantity > 1e-9:
            out[isin] = {"quantity": total, "average_price": cost / quantity,
                         "entry_date": first.date(), "currency": rows["currency"].iloc[-1],
                         "name": str(rows["name"].iloc[-1])}
    return out


def find_listing(isin: str, trades: pd.DataFrame, currency: str, since: pd.Timestamp,
                 search: Callable, bars: Callable, currency_of: Callable,
                 suffixes: set[str] | None = None) -> str | None:
    """The first listing whose prices fit your own trades, else None."""
    own = trades[(trades["isin"] == isin) & trades["market"] & (trades["price"] > 0)]
    if own.empty:
        return None
    # Trades in a currency used before today's listing say nothing about it.
    other = own.loc[own["currency"] != currency, "day"]
    if len(other):
        since = max(since, other.max() + timedelta(days=1))
    first = max(since, own["day"].min())
    if not (own["day"] >= first).any():
        first = own["day"].max()
    name = str(own["name"].iloc[-1])
    for symbol in candidates(isin, name, currency, search):
        suffix = "." + symbol.rsplit(".", 1)[1] if "." in symbol else ""
        if suffixes is not None and suffix not in suffixes:
            continue  # a holding needs an exchange calendar in config/pipeline.yaml
        try:
            if currency_of(symbol) != currency:
                continue
            listing = bars(symbol, (first - timedelta(days=14)).date().isoformat())
            splits = listing["Stock Splits"]
            real = performance.unadjust(listing, splits)
            if not performance.check_listing(isin, trades, real, currency, splits, first):
                return symbol
        except Exception:  # noqa: BLE001, S112 -- an unusable candidate: try the next
            continue
    return None


def build(statement: Path, search: Callable = search_symbols, bars: Callable = stage.fetch_bars,
          currency_of: Callable = fetch_currency,
          progress: Callable[[str], None] = lambda message: None) -> tuple[dict, dict]:
    """(book, instruments) for a statement. Writes nothing."""
    trades, cash = read_statement(statement)
    as_of = cash["day"].max()
    window = as_of - pd.Timedelta(weeks=max(stage.WINDOWS))
    held = positions_of(trades)
    since = as_of - pd.DateOffset(years=HISTORY_YEARS)

    before = trades[trades["day"] <= window].groupby("isin")["quantity"].sum()
    needed = sorted(set(trades.loc[trades["day"] > window, "isin"])
                    | set(before[before.abs() > 1e-9].index) | set(held))
    instruments = {}
    calendars = set(load_pipeline_config()["exchanges"])
    for number, isin in enumerate(needed, start=1):
        progress(f"{number}/{len(needed)} looking up {isin}")
        currency = trades.loc[trades["isin"] == isin, "currency"].iloc[-1]
        instruments[isin] = {
            "currency": str(currency),
            "symbol": find_listing(isin, trades, currency, since, search, bars, currency_of,
                                   calendars if isin in held else None)}

    positions = []
    for isin, row in held.items():
        symbol = instruments[isin]["symbol"]
        positions.append({
            "symbol": symbol or UNKNOWN, "symbol_verified": symbol is not None, "isin": isin,
            "name": row["name"],
            "type": "etf" if any(w in row["name"].upper() for w in _FUND_WORDS) else "stock",
            "quantity": float(row["quantity"]), "currency": str(row["currency"]),
            "entry_date": str(row["entry_date"]),
            "average_price": round(float(row["average_price"]), 4),
            "thesis": {"catalysts": None, "proves_it_wrong": None, "exit_levels": None}})
    money = cash.groupby("currency")["amount"].sum().round(2)
    book = {
        "as_of": str(as_of.date()),
        "cash": {str(c): float(v) for c, v in money.items() if abs(v) >= 0.02},
        "positions": positions,
        "flows": [{"date": str(r.day.date()), "amount": float(r.amount), "currency": r.currency}
                  for r in cash[cash["external"]].itertuples()],
    }
    return book, instruments


def import_statement(source: str | Path, book_path: Path = BOOK_PATH,
                     instruments_path: Path = stage.INSTRUMENTS_PATH,
                     statement_dir: Path = STATEMENT_DIR, **options) -> tuple[dict, dict]:
    """Copy the statement under data/book/ and write the two private files."""
    source = Path(source)
    if not source.is_file():
        raise ImportProblem(f"no file at {source}")
    kept = Path(statement_dir) / source.name
    for target in (Path(book_path), Path(instruments_path)):
        if target.exists():
            raise ImportProblem(f"{target} exists; move it aside first, it is not overwritten")
    if kept.exists() and kept.read_bytes() != source.read_bytes():
        raise ImportProblem(f"{kept} exists with other content; rename your file")
    book, instruments = build(source, **options)
    kept.parent.mkdir(parents=True, exist_ok=True)
    if not kept.exists():
        shutil.copyfile(source, kept)
    try:
        stored = kept.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
    except ValueError:
        stored = kept.resolve().as_posix()
    book = {"source": stored, **book}
    for target, content in ((Path(book_path), book), (Path(instruments_path), instruments)):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# Private and gitignored. Built from your broker statement.\n"
                          + yaml.safe_dump(content, sort_keys=False, allow_unicode=True),
                          encoding="utf-8")
    return book, instruments
