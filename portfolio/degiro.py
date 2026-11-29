"""Read a DEGIRO account statement (Dutch CSV export) into trades and cash rows.

Cash is the running sum of every row except the transfers between the DEGIRO
account and the flatex bank (the same money twice) and the withdrawal and iDEAL
bookkeeping rows, which cancel out. An unrecognised trade row stops.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_RENAME = {"Mutatie": "currency", "Unnamed: 8": "amount"}
_NOT_CASH = re.compile(r"Cash Sweep|Overboeking (?:naar|van) uw geldrekening|"
                       r"Processed Flatex Withdrawal|Reservation iDEAL")
_EXTERNAL = re.compile(r"^(?:flatex|Sofort) Deposit|[Tt]erugstorting")
# Money that is performance of the book. A wording on neither list stops.
_RETURN = re.compile(
    r"^(?:Koop|Verkoop|PRODUCTWIJZIGING|SPLIT AANPASSING|DELISTING|AFWIKKELING|Dividend|"
    r"DEGIRO (?:Transactiekosten|Aansluitingskosten|Verrekening)|Transactiebelasting|"
    r"Valuta (?:Creditering|Debitering)|Rente|Flatex Interest|Inkomsten uit Securities|"
    r"Shortstock|ADR/GDR|Contante Verrekening|Trustly/Sofort Storting Kosten)")
_TRADE = re.compile(r"(Koop|Verkoop|SPLIT AANPASSING:)\s+([\d.]+)\b.*?@\s*([\d.,]+)\s+([A-Z]{3})")


class StatementError(ValueError):
    """The statement cannot be read as expected."""


def _number(text) -> float:
    return 0.0 if pd.isna(text) else float(str(text).replace(".", "").replace(",", "."))


def read_statement(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(trades, cash), oldest first.

    trades: day, isin, name, quantity (signed), price, currency, split, market
            (an ordinary buy or sale, whose price must fit the market's).
    cash:   day, currency, amount, external (a deposit or withdrawal).
    """
    # As text: a column read as float would lose its decimal comma handling.
    raw = pd.read_csv(path, dtype=str).rename(columns=_RENAME)
    missing = {"Datum", "Product", "ISIN", "Omschrijving", "currency", "amount"} - set(raw.columns)
    if missing:
        raise StatementError(f"{path}: columns missing: {sorted(missing)}")
    raw = raw.iloc[::-1].reset_index(drop=True)
    raw["day"] = pd.to_datetime(raw["Datum"], format="%d-%m-%Y")
    raw["text"] = raw["Omschrijving"].fillna("").str.replace("\xa0", " ")
    raw["amount"] = raw["amount"].map(_number)

    trades = []
    for row in raw[raw["text"].str.contains("@")].itertuples():
        found = _TRADE.search(row.text)
        if not found:
            raise StatementError(f"{path}: cannot read the trade of {row.day:%Y-%m-%d}: "
                                 f"{row.text[:80]!r}")
        side, quantity, price, currency = found.groups()
        quantity = float(quantity.replace(".", ""))
        split = side.startswith("SPLIT")
        if split:  # money out is a buy, money in a sale
            side = "Verkoop" if row.amount > 0 else "Koop"
        trades.append({"day": row.day, "isin": row.ISIN, "name": row.Product,
                       "quantity": quantity if side == "Koop" else -quantity,
                       "price": _number(price), "currency": currency, "split": split,
                       "market": row.text.startswith(("Koop", "Verkoop"))})

    cash = raw[(raw["amount"] != 0) & ~raw["text"].str.contains(_NOT_CASH)]
    external = cash["text"].str.contains(_EXTERNAL)
    unknown = cash[~external & ~cash["text"].str.contains(_RETURN)]
    if len(unknown):
        row = unknown.iloc[0]
        raise StatementError(f"{path}: unknown money row of {row['day']:%Y-%m-%d}: "
                             f"{row['text'][:60]!r}; is it a deposit or a return?")
    cash = pd.DataFrame({"day": cash["day"], "currency": cash["currency"],
                         "amount": cash["amount"],
                         "external": external})
    if not trades:
        raise StatementError(f"{path}: no trades found")
    return pd.DataFrame(trades), cash.reset_index(drop=True)


def balances(path: str | Path) -> pd.DataFrame:
    """The broker's own running balance after each row: day, currency, balance."""
    raw = pd.read_csv(path, dtype=str).rename(columns={"Saldo": "currency",
                                                       "Unnamed: 10": "balance"})
    raw = raw.iloc[::-1].dropna(subset=["currency"])
    return pd.DataFrame({"day": pd.to_datetime(raw["Datum"], format="%d-%m-%Y"),
                         "currency": raw["currency"],
                         "balance": raw["balance"].map(_number)}).reset_index(drop=True)
