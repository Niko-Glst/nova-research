"""Kenneth French's developed-market factors, daily, from the allowlisted host.

The zips are read in memory, never extracted to disk. A file that does not look
exactly as expected stops.
"""

from __future__ import annotations

import hashlib
import io
import urllib.parse
import urllib.request
import zipfile

import pandas as pd

from common import clock
from common.rate_limit import get_limiter
from config.settings import load_allowed_sources

TIMEOUT_SECONDS = 60
MAX_ATTEMPTS = 3
MAX_BYTES = 5_000_000  # unpacked; the daily files are well under a megabyte
MISSING = -99.99
FIVE = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF")
MOMENTUM = ("WML",)
FACTORS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "WML")


class FrenchError(ValueError):
    """The factor files cannot be used."""


def parse_zip(data: bytes, member: str, columns: tuple[str, ...]) -> pd.DataFrame:
    """Daily rows as fractions, indexed by date; missing values are NaN."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        if names != [member]:
            raise FrenchError(f"expected only {member} in the zip, found {names}")
        if archive.getinfo(member).file_size > MAX_BYTES:
            raise FrenchError(f"{member} is larger than expected")
        lines = archive.read(member).decode("latin-1").splitlines()

    header = None
    rows = {}
    for line in lines:
        cells = [c.strip() for c in line.split(",")]
        if header is None:
            if cells[0] == "" and len(cells) > 1 and cells[1]:
                if tuple(cells[1:]) != columns:
                    raise FrenchError(f"{member}: columns {cells[1:]}, expected {list(columns)}")
                header = cells[1:]
            continue
        if not (len(cells[0]) == 8 and cells[0].isdigit()):
            if rows:
                break  # the footer, or another section
            continue
        values = [float(c) for c in cells[1:]]
        if len(values) != len(columns):
            raise FrenchError(f"{member}: a row of {cells[0]} has {len(values)} values")
        rows[pd.Timestamp(cells[0])] = [float("nan") if v == MISSING else v / 100 for v in values]
    if header is None or not rows:
        raise FrenchError(f"{member}: no header or no daily rows")
    return pd.DataFrame.from_dict(rows, orient="index", columns=header).sort_index()


def _download(file: str) -> bytes:
    allowed = load_allowed_sources().get("french") or {}
    if file not in (allowed.get("files") or []):
        raise FrenchError(f"{file} is not on the allowlist")
    url = f"{allowed['url']}/{file}"
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.hostname != allowed.get("host"):
        raise FrenchError(f"{url}: not https on the allowlisted host")
    request = urllib.request.Request(url, headers={"User-Agent": "nova-research"})
    for attempt in range(1, MAX_ATTEMPTS + 1):
        get_limiter("french").wait()
        try:
            # Through the module attribute, so a capture records it.
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                return response.read()
        except OSError:
            if attempt == MAX_ATTEMPTS:
                raise
    raise AssertionError("unreachable")


def join(five: pd.DataFrame, momentum: pd.DataFrame) -> pd.DataFrame:
    """Both files up to where both end. A day in only one stays, as missing, so
    its week is dropped and counted rather than compounded short."""
    return five.join(momentum, how="outer").loc[:min(five.index[-1], momentum.index[-1])]


def fetch_daily() -> tuple[pd.DataFrame, dict]:
    """The six factors and RF per trading day, and what was downloaded."""
    allowed = load_allowed_sources().get("french") or {}
    five_file, momentum_file = allowed["files"]
    frames, source = [], {"downloaded_at": clock.now().astimezone().isoformat(timespec="seconds")}
    for file, member, columns in (
            (five_file, "Developed_5_Factors_Daily.csv", FIVE),
            (momentum_file, "Developed_MOM_Factor_Daily.csv", MOMENTUM)):
        data = _download(file)
        source[file] = hashlib.sha256(data).hexdigest()
        frames.append(parse_zip(data, member, columns))
    daily = join(*frames)
    source["last_factor_date"] = str(daily.index[-1].date())
    return daily, source
