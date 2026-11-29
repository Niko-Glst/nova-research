"""Read and validate the private book, config/nova_book.yaml.

Anything doubtful stops the run: a guessed symbol or quantity would end up in
every number downstream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

from common.tickers import valid_ticker
from config.settings import ROOT_DIR

BOOK_PATH = ROOT_DIR / "config" / "nova_book.yaml"
TYPES = ("stock", "etf")


class BookError(ValueError):
    """The book cannot be used as it is."""


@dataclass(frozen=True)
class Position:
    symbol: str
    name: str
    type: str
    quantity: float
    currency: str
    entry_date: date
    average_price: float
    thesis: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Book:
    as_of: date
    cash: dict[str, float]
    positions: tuple[Position, ...]
    flows: tuple[dict, ...]
    path: Path
    statement: Path | None = None  # the broker statement it was built from


def _day(value, where: str) -> date:
    try:
        return value if type(value) is date else date.fromisoformat(str(value))
    except ValueError:
        raise BookError(f"{where}: {value!r} is not a date (YYYY-MM-DD)") from None


def _number(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BookError(f"{where}: {value!r} is not a number")
    number = float(value)
    if not math.isfinite(number):
        raise BookError(f"{where}: {value!r} is not a finite number")
    return number


def _thesis(raw, where: str) -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise BookError(f"{where}: thesis must be a mapping")
    levels = raw.get("exit_levels")
    if levels is not None:
        if not isinstance(levels, dict) or not levels or set(levels) - {"below", "above"}:
            raise BookError(f"{where}: exit_levels takes `below` and/or `above`")
        levels = {k: _number(v, f"{where} exit_levels.{k}") for k, v in levels.items()}
    return {**raw, "exit_levels": levels}


def _position(raw: dict) -> Position:
    if not isinstance(raw, dict) or not raw.get("symbol"):
        raise BookError(f"a position has no symbol: {raw!r}")
    symbol = str(raw["symbol"]).strip().upper()
    if not valid_ticker(symbol):
        raise BookError(f"{symbol}: not a valid ticker")
    if raw.get("symbol_verified") is not True:
        raise BookError(f"{symbol}: symbol_verified is not true; check the listing first")
    kind = raw.get("type")
    if kind not in TYPES:
        raise BookError(f"{symbol}: type must be one of {TYPES}, not {kind!r}")
    quantity = _number(raw.get("quantity"), f"{symbol} quantity")
    price = _number(raw.get("average_price"), f"{symbol} average_price")
    if quantity <= 0 or price <= 0:
        raise BookError(f"{symbol}: quantity and average_price must be above zero")
    currency = str(raw.get("currency") or "").strip()
    if not currency:
        raise BookError(f"{symbol}: no currency")
    return Position(symbol=symbol, name=str(raw.get("name") or symbol), type=kind,
                    quantity=quantity, currency=currency,
                    entry_date=_day(raw.get("entry_date"), f"{symbol} entry_date"),
                    average_price=price, thesis=_thesis(raw.get("thesis"), symbol))


def load_book(path: str | Path | None = None) -> Book:
    path = Path(path or BOOK_PATH)
    if not path.exists():
        raise BookError(f"no book at {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw.get("positions"):
        raise BookError(f"{path} holds no positions")
    positions = tuple(_position(p) for p in raw["positions"])
    symbols = [p.symbol for p in positions]
    doubles = sorted({s for s in symbols if symbols.count(s) > 1})
    if doubles:
        raise BookError(f"listed more than once: {', '.join(doubles)}")
    cash_raw = raw.get("cash")
    if not isinstance(cash_raw, dict):
        raise BookError("cash must list an amount per currency")
    cash = {str(k): _number(v, f"cash {k}") for k, v in cash_raw.items()}
    negative = [k for k, v in cash.items() if v < 0]
    if negative:
        raise BookError(f"cash below zero in {', '.join(negative)}")
    return Book(as_of=_day(raw.get("as_of"), "as_of"), cash=cash, positions=positions,
                flows=tuple(raw.get("flows") or ()), path=path,
                statement=ROOT_DIR / raw["source"] if raw.get("source") else None)
