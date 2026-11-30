"""Today's weights, frozen once and followed from then on. Percentages only.

Nothing here looks back: the weights are fixed on a close, and the return is
measured only after it. Bought once and held: no rebalancing, no cash, no costs.
Re-freezing means deleting the file by hand.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yaml

from common import run_mode
from common.files import atomic_write_text
from common.locking import history_lock
from config.settings import ROOT_DIR
from portfolio import performance

PATH = ROOT_DIR / "data" / "book" / "forward_weights.yaml"


def load(path: Path | None = None) -> dict | None:
    """The frozen weights, None when none were frozen. A replay must name the
    run's own copy: the live file is of another moment."""
    if path is None and run_mode.is_replaying():
        raise ValueError("the capture holds no frozen weights")
    path = Path(path or PATH)
    if not path.exists():
        return None
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def freeze(frozen_close, weights: dict[str, float], currencies: dict[str, str],
           quantities: dict[str, float], path: Path | None = None) -> bool:
    """Write the weights once; False when they were frozen before."""
    run_mode.refuse_in_replay("forward.freeze")
    path = Path(path or PATH)
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("no weights to freeze")
    content = {"frozen_close": str(frozen_close),
               "weights": {s: round(w / total, 6) for s, w in weights.items()},
               "currencies": {s: currencies[s] for s in weights},
               "quantities": {s: float(quantities[s]) for s in weights}}
    with history_lock():
        if path.exists():
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, "# Private. Frozen once; delete by hand to freeze again.\n"
                          + yaml.safe_dump(content, sort_keys=False))
    return True


def _in_eur(closes: pd.Series, currency: str, day: pd.Timestamp, fx: dict) -> float:
    price = performance.value_asof(closes, day, "price")
    return price if currency == "EUR" else price / performance.value_asof(fx[currency], day, currency)


def measure(frozen: dict, benchmark: dict, held: dict[str, float],
            history: Callable) -> dict:
    """Return since the frozen close against the benchmark, both dividend-adjusted
    and in EUR. `history(symbol, start)` gives daily adjusted closes."""
    since = pd.Timestamp(date.fromisoformat(str(frozen["frozen_close"])))
    start = (since - timedelta(days=14)).date().isoformat()
    closes, missing = {}, []
    for symbol in frozen["weights"]:
        try:
            series = history(symbol, start).dropna()
        except Exception:  # noqa: BLE001 -- named as missing, never counted as 0%
            missing.append(symbol)
            continue
        if series.empty or series.index[0] > since:
            missing.append(symbol)
        else:
            closes[symbol] = series
    index = history(benchmark["symbol"], start).dropna()
    result = {"frozen_close": str(frozen["frozen_close"]), "missing": sorted(missing),
              "book_changed": frozen["quantities"] != {s: float(q) for s, q in held.items()},
              "benchmark": benchmark["symbol"]}
    covered = sum(frozen["weights"][s] for s in closes)
    result["covered_weight"] = covered
    if not closes:
        return {**result, "status": "no instrument has a price"}

    # The latest day on or before which every instrument has a close.
    end = min([series.index[-1] for series in closes.values()] + [index.index[-1]])
    result["end"] = str(end.date())
    if end <= since:
        return {**result, "status": "no close after the frozen one yet"}

    fx = {}
    currencies = {frozen["currencies"][s] for s in closes} | {benchmark["currency"]}
    for currency in currencies - {"EUR"}:
        major, scale = ("GBP", 100.0) if currency == "GBp" else (currency, 1.0)
        fx[currency] = history(f"EUR{major}=X", start).dropna() * scale

    def growth(series, currency):
        return _in_eur(series, currency, end, fx) / _in_eur(series, currency, since, fx)

    mix = sum(frozen["weights"][s] * growth(closes[s], frozen["currencies"][s])
              for s in closes) / covered
    return {**result, "status": "ok", "weights_return": mix - 1,
            "benchmark_return": growth(index, benchmark["currency"]) - 1}
