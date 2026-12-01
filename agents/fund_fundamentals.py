"""Look-through valuation of an equity fund, against world index funds.

A fund has no earnings of its own; Yahoo gives the valuation of the shares in it.
Those figures come as reciprocals (earnings / price, not price / earnings), under
labels that say the opposite. They are compared as they come, so nothing is lost,
and turned over only to be shown.

The verdict follows the stock rule (fa_analyst): each multiple more than the
tolerance below the median of the reference funds is a vote for cheap, above it
for expensive, and a multiple needs `peer_comparison.min_peers` references.

A fund of one sector or country measured against the world mostly shows what it
holds: a technology fund reads expensive, a bank-heavy country cheap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median

import yfinance as yf

from agents.fa_analyst import _VALUATION_TOLERANCE, PeerComparison, min_peers
from common.rate_limit import get_limiter
from common.replay import ReplayMiss
from config.settings import load_scoring_config

NICHE = "world index funds"
# Our metric name -> Yahoo's row. Price/cash flow is shown, not judged, as for stocks.
ROWS = {"trailing_pe": "Price/Earnings", "price_to_book": "Price/Book",
        "price_to_sales": "Price/Sales", "price_to_cashflow": "Price/Cashflow"}
JUDGED = ("trailing_pe", "price_to_book", "price_to_sales")
HOLDINGS_SHOWN = 10


@dataclass(frozen=True)
class FundProfile:
    """What is in the fund, shown and not scored."""

    top_holdings: tuple[tuple[str, str, float], ...]  # symbol, name, share of the fund
    sectors: tuple[tuple[str, float], ...]  # sector, share, largest first
    price_to_cashflow: float | None
    reference_cashflow: float | None


@dataclass(frozen=True)
class FundRead:
    metrics: dict[str, float]  # the fund's multiples, as multiples
    comparison: PeerComparison
    profile: FundProfile


def _part(symbol: str, name: str):
    """One part of Yahoo's fund data, None when it is not there."""
    try:
        return getattr(yf.Ticker(symbol).funds_data, name)
    except ReplayMiss:
        raise
    except Exception:  # noqa: BLE001 -- missing is shown as unknown, never filled in
        return None


def yields(symbol: str) -> dict[str, float]:
    """The reciprocal multiples of one fund that are there and plausible."""
    get_limiter("yfinance").wait()
    table = _part(symbol, "equity_holdings")
    if table is None or symbol not in getattr(table, "columns", ()):
        return {}  # never the "Category Average" column: that is another yardstick
    bounds = load_scoring_config()["fund_comparison"]["bounds"]
    found = {}
    for name, row in ROWS.items():
        try:
            value = float(table.loc[row, symbol])
        except (KeyError, TypeError, ValueError):
            continue
        low, high = bounds[name]
        if math.isfinite(value) and value > 0 and low <= 1.0 / value <= high:
            found[name] = value
    return found


def compare(own: dict[str, float], references: dict[str, dict[str, float]]) -> PeerComparison:
    """`own` and `references` are reciprocal multiples. Pure."""
    used = sorted(s for s, values in references.items() if values)
    symbol_metrics, medians, relative, peer_values = {}, {}, {}, {}
    for name in JUDGED:
        found = {s: references[s][name] for s in used if name in references[s]}
        if not found:
            continue
        peer_values[name] = {s: 1.0 / v for s, v in found.items()}
        # The median of the multiples themselves, as for stocks: with an even count
        # it differs from the inverted median of the yields.
        medians[name] = median(peer_values[name].values())
        if name in own:
            symbol_metrics[name] = 1.0 / own[name]
            relative[name] = symbol_metrics[name] / medians[name]
    votes = [relative[n] for n in relative if len(peer_values[n]) >= min_peers()]
    if not votes:
        verdict = "unknown"
    else:
        cheap = sum(1 for v in votes if v < 1 - _VALUATION_TOLERANCE)
        rich = sum(1 for v in votes if v > 1 + _VALUATION_TOLERANCE)
        verdict = "cheap" if cheap > rich else "expensive" if rich > cheap else "in-line"
    notes = (f"Compared against {len(used)} {NICHE}: {', '.join(used) or 'none'}. Valuation of "
             f"the shares in the fund reads {verdict}.")
    return PeerComparison(niche=NICHE, peers_used=used, is_sector_fallback=False,
                          symbol_metrics=symbol_metrics, peer_medians=medians,
                          relative=relative, verdict=verdict, notes=notes,
                          peer_values=peer_values, index_reference=True)


def _share(value) -> float | None:
    """A finite number, or None: one unreadable row must not stop the report."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _profile(symbol: str, own: dict, references: dict) -> FundProfile:
    holdings = []
    table = _part(symbol, "top_holdings")
    if table is not None and hasattr(table, "iterrows"):
        for code, row in table.head(HOLDINGS_SHOWN).iterrows():
            share = _share(row.get("Holding Percent"))
            if share is not None:
                holdings.append((str(code), str(row.get("Name") or ""), share))
    weights = _part(symbol, "sector_weightings") or {}
    sectors = sorted(((str(k), share) for k, v in weights.items() if (share := _share(v))),
                     key=lambda x: -x[1])
    cash = [1.0 / r["price_to_cashflow"] for r in references.values() if "price_to_cashflow" in r]
    return FundProfile(
        top_holdings=tuple(holdings), sectors=tuple(sectors),
        price_to_cashflow=1.0 / own["price_to_cashflow"] if "price_to_cashflow" in own else None,
        reference_cashflow=median(cash) if cash else None)


def read(symbol: str) -> FundRead:
    """Fetch the fund and the reference funds. The fund itself is never its own
    reference."""
    symbol = symbol.strip().upper()
    own = yields(symbol)
    names = load_scoring_config()["fund_comparison"]["reference_funds"]
    references = {s: yields(s) for s in names if s != symbol} if own else {}
    comparison = compare(own, references)
    metrics = {name: 1.0 / value for name, value in own.items()}
    return FundRead(metrics=metrics, comparison=comparison,
                    profile=_profile(symbol, own, references))
