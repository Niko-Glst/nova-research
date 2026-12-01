"""The macro backdrop and the macro leg: rates, inflation, unemployment, credit.

The owner approved the rules and the weight on 2026-11-30 (model 7.0.0); they are
in config/scoring.yaml `macro`. The thresholds are not tested, and because the
figures are the same for every ticker, all verdicts move together.

Which series, and how old each may be, is in config/pipeline.yaml `macro`; every
series is allowlisted in config/allowed_sources.yaml. A figure that cannot be
fetched or is too old is unknown: never carried over, never filled in.
"""

from __future__ import annotations

import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date, timedelta, timezone
from html import escape

import pandas as pd

from common import clock, run_mode
from common.rate_limit import get_limiter
from common.replay import ReplayMiss
from config.settings import load_allowed_sources, load_pipeline_config, load_scoring_config
from correlations import fred
from portfolio import ecb

TIMEOUT_SECONDS = 20
CACHE_SECONDS = 6 * 3600  # rates publish during the day, and a server runs for days
FAILED_CACHE_SECONDS = 15 * 60
_cache: dict[tuple, tuple[float, list[dict]]] = {}
_cache_lock = threading.Lock()
LOOK_BACK_DAYS = 800  # a year-on-year change needs more than a year


def _fetch(source: str, series: str, start: date) -> pd.Series:
    """One allowlisted series as values indexed by date."""
    if source == "fred":
        return fred.fetch_fred_series(f"FRED:{series}")["Close"]
    allowed = load_allowed_sources().get("ecb_macro") or {}
    if series not in allowed.get("series", []):
        raise ValueError(f"{series} is not an allowlisted ECB series")
    query = urllib.parse.urlencode({"format": "csvdata", "startPeriod": start.isoformat()})
    request = urllib.request.Request(f"{allowed['url']}/{series}?{query}",
                                     headers={"User-Agent": "nova-research"})
    get_limiter("ecb").wait()
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return ecb.parse_csv(response.read().decode("utf-8"))


def _year_on_year(values: pd.Series) -> pd.Series:
    """Percent change against the same month a year before; no month, no figure."""
    earlier = values.copy()
    earlier.index = earlier.index + pd.DateOffset(years=1)
    return ((values / earlier - 1.0) * 100.0).dropna()


def figure(spec: dict, today: date) -> dict:
    """{label, series, value, date, note}; value is None when unknown, with the reason.

    With `prior_months`, also prior_value and prior_date: the last observation on
    or before that many months before the newest one.
    """
    out = _unknown(spec, "")
    try:
        values = _fetch(spec["source"], spec["series"],
                        today - timedelta(days=LOOK_BACK_DAYS)).dropna()
        values = values[values.index <= pd.Timestamp(today)]
        if spec.get("transform") == "year_on_year" and not values.empty:
            newest = values.index[-1]
            values = _year_on_year(values)
            if values.empty or values.index[-1] < newest:
                # An older month's change must not pass as the latest.
                out["note"] = f"no figure a year before {newest:%Y-%m}"
                return out
        if values.empty:
            out["note"] = "no observation"
            return out
    except ReplayMiss:
        raise
    except Exception as exc:  # noqa: BLE001 -- shown as unknown with the reason
        out["note"] = f"not fetched ({type(exc).__name__})"
        return out
    day = values.index[-1].date()
    out["date"] = day.isoformat()
    if (today - day).days > spec["max_age_days"]:
        out["note"] = "too old"
        return out
    out["value"] = round(float(values.iloc[-1]), 2)
    if spec.get("prior_months"):
        cut = values.index[-1] - pd.DateOffset(months=spec["prior_months"])
        earlier = values[values.index <= cut]
        if not earlier.empty:
            out["prior_value"] = round(float(earlier.iloc[-1]), 2)
            out["prior_date"] = earlier.index[-1].date().isoformat()
    return out


def _unknown(spec: dict, note: str) -> dict:
    return {"label": spec["label"], "series": spec["series"], "value": None, "date": "",
            "note": note}


def unavailable(note: str) -> list[dict]:
    """Every configured figure as unknown, without fetching anything."""
    return [_unknown(spec, note) for spec in load_pipeline_config()["macro"]]


def read(today: date | None = None) -> list[dict]:
    """Every configured figure. A live read is kept for a while; a capture or a
    replay never uses or fills that cache."""
    today = today or clock.now(timezone.utc).date()
    specs = load_pipeline_config()["macro"]
    if run_mode.is_captured():
        return [figure(spec, today) for spec in specs]
    key = (today, repr(specs))
    with _cache_lock:  # one fetch, however many requests arrive at once
        kept = _cache.get(key)
        if kept is None or time.monotonic() >= kept[0]:
            figures = [figure(spec, today) for spec in specs]
            failed = any(f["note"].startswith("not fetched") for f in figures)
            lifetime = FAILED_CACHE_SECONDS if failed else CACHE_SECONDS
            kept = _cache[key] = (time.monotonic() + lifetime, figures)
    return [dict(f) for f in kept[1]]


@dataclass(frozen=True)
class MacroRead:
    signal: str  # "favourable" / "neutral" / "unfavourable" / "unknown"
    rules: dict = field(default_factory=dict)  # rule -> +1/0/-1, only those with a figure
    inputs: dict = field(default_factory=dict)  # what the rules read, as stored
    region: str = "us"  # whose inflation: "us" or "euro"


def evaluate(inputs: dict) -> tuple[str, dict]:
    """The owner's rules on stored figures; used live and when rescoring. A rule
    without a figure is left out, not counted as 0."""
    config = load_scoring_config()["macro"]
    rules: dict[str, int] = {}
    curve = inputs.get("curve")
    if curve is not None:
        rules["curve"] = -1 if curve < config["curve"]["negative_below"] else 0
    spread = inputs.get("hy_spread")
    if spread is not None:
        high = config["high_yield"]
        rules["high_yield"] = (-1 if spread > high["bad_above"]
                               else 1 if spread < high["good_below"] else 0)
    rate, prior = inputs.get("policy_rate"), inputs.get("policy_rate_prior")
    if rate is not None and prior is not None:
        change, step = round(rate - prior, 2), config["policy_rate"]["step"]
        rules["policy_rate"] = 1 if change <= -step else -1 if change >= step else 0
    inflation = inputs.get("inflation")
    if inflation is not None:
        rules["inflation"] = -1 if inflation > config["inflation"]["bad_above"] else 0
    if not rules:
        return "unknown", rules
    mean, signal_at = sum(rules.values()) / len(rules), config["signal_at"]
    signal = ("favourable" if mean >= signal_at
              else "unfavourable" if mean <= -signal_at else "neutral")
    return signal, rules


def region_of(symbol: str) -> str:
    """"euro" for a listing on a euro-area exchange (Yahoo suffix), else "us"."""
    suffix = symbol.rsplit(".", 1)[1].upper() if "." in symbol else ""
    return "euro" if suffix in load_scoring_config()["macro"]["euro_suffixes"] else "us"


def analyze(symbol: str, figures: list[dict]) -> MacroRead:
    """The macro leg for one ticker from an already fetched backdrop."""
    config = load_scoring_config()["macro"]
    region = region_of(symbol)
    by_series = {f.get("series"): f for f in figures}
    inputs: dict = {}

    def take(name: str, series: str, prefix: str = "") -> None:
        found = by_series.get(series) or {}
        value = found.get(f"{prefix}value")
        if value is not None:
            inputs[name], inputs[f"{name}_date"] = value, found.get(f"{prefix}date", "")

    take("curve", config["curve"]["series"])
    take("hy_spread", config["high_yield"]["series"])
    take("policy_rate", config["policy_rate"]["series"])
    take("policy_rate_prior", config["policy_rate"]["series"], "prior_")
    take("inflation", config["inflation"][region])
    signal, rules = evaluate(inputs)
    return MacroRead(signal=signal, rules=rules, inputs=inputs, region=region)


def table_html(figures: list[dict]) -> str:
    rows = "".join(
        f"<tr><td>{escape(f['label'])}</td><td>"
        + ("unknown" if f["value"] is None else f"{f['value']:.2f}%")
        + f"</td><td>{escape(f['date'] or '-')}</td><td>{escape(f['note'])}</td></tr>"
        for f in figures)
    return ("<table><thead><tr><th>Figure</th><th>Latest</th><th>As of</th><th></th></tr>"
            f"</thead><tbody>{rows}</tbody></table>")
