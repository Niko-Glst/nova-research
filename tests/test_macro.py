"""The macro backdrop and leg: unknown rather than old or filled in."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from agents import macro
from config.settings import load_allowed_sources, load_pipeline_config

TODAY = date(2026, 11, 30)
SPEC = {"label": "Rate", "source": "fred", "series": "DFF", "max_age_days": 10}


def _fake(values, dates):
    return lambda *args: pd.Series(values, index=pd.to_datetime(dates), dtype=float)


def test_the_latest_figure_with_its_date(monkeypatch):
    monkeypatch.setattr(macro, "_fetch", _fake([1.0, 2.0, 9.0],
                                               ["2026-11-20", "2026-11-27", "2026-12-04"]))
    assert macro.figure(SPEC, TODAY) == {"label": "Rate", "series": "DFF", "value": 2.0,
                                         "date": "2026-11-27", "note": ""}


def test_an_old_figure_is_unknown(monkeypatch):
    monkeypatch.setattr(macro, "_fetch", _fake([1.0], ["2026-11-01"]))
    got = macro.figure(SPEC, TODAY)
    assert got["value"] is None and got["note"] == "too old" and got["date"] == "2026-11-01"


def test_year_on_year_needs_the_same_month(monkeypatch):
    spec = {**SPEC, "transform": "year_on_year", "max_age_days": 80}
    monkeypatch.setattr(macro, "_fetch", _fake([100.0, 103.0], ["2025-10-01", "2026-10-01"]))
    assert macro.figure(spec, TODAY)["value"] == pytest.approx(3.0)
    monkeypatch.setattr(macro, "_fetch", _fake([100.0, 103.0], ["2025-09-01", "2026-10-01"]))
    assert macro.figure(spec, TODAY)["value"] is None
    monkeypatch.setattr(macro, "_fetch", _fake([100.0, 101.0, 103.0],
                                               ["2025-09-01", "2026-09-01", "2026-10-01"]))
    got = macro.figure(spec, TODAY)
    assert got["value"] is None and got["note"] == "no figure a year before 2026-10"


def test_a_failed_fetch_is_unknown():
    got = macro.read(TODAY)  # conftest blocks the network
    assert all(f["value"] is None and "not fetched" in f["note"] for f in got)
    assert "unknown" in macro.table_html(got)


def test_every_configured_series_is_allowlisted():
    allowed = load_allowed_sources()
    lists = {"fred": allowed["fred"]["series"], "ecb": allowed["ecb_macro"]["series"]}
    for spec in load_pipeline_config()["macro"]:
        assert spec["series"] in lists[spec["source"]], spec
