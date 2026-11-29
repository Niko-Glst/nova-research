"""The ECB 9-month AAA spot rate, the risk-free rate of the M2 measure.

Only series listed under `ecb` in config/allowed_sources.yaml. No key needed.
"""

from __future__ import annotations

import csv
import io
import urllib.parse
import urllib.request
from datetime import date

import pandas as pd

from common.rate_limit import get_limiter
from config.settings import load_allowed_sources

TIMEOUT_SECONDS = 20
MAX_ATTEMPTS = 3


def parse_csv(text: str) -> pd.Series:
    """Percent per year, indexed by date."""
    rows = list(csv.DictReader(io.StringIO(text)))
    values = {pd.Timestamp(r["TIME_PERIOD"]): float(r["OBS_VALUE"])
              for r in rows if r.get("OBS_VALUE")}
    if not values:
        raise ValueError("the ECB answer holds no observations")
    return pd.Series(values).sort_index()


def fetch_rate(start: date, series: str | None = None) -> pd.Series:
    allowed = load_allowed_sources().get("ecb") or {}
    series = series or allowed["series"][0]
    if series not in allowed.get("series", []):
        raise ValueError(f"{series} is not an allowlisted ECB series")
    query = urllib.parse.urlencode({"format": "csvdata", "startPeriod": start.isoformat()})
    request = urllib.request.Request(f"{allowed['url']}/{series}?{query}",
                                     headers={"User-Agent": "nova-research"})
    for attempt in range(1, MAX_ATTEMPTS + 1):
        get_limiter("ecb").wait()
        try:
            # Through the module attribute, so a capture records it.
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                return parse_csv(response.read().decode("utf-8"))
        except OSError:
            if attempt == MAX_ATTEMPTS:
                raise
