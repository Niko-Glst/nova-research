"""Load eval cases: evals/cases/<id>/case.yaml and an optional override.py.

override.py may define OVERRIDES (see common.replay.apply_overrides) and
CAPTURED_AT, an ISO time that replaces the capture's clock.
"""

from __future__ import annotations

import runpy
from dataclasses import dataclass
from pathlib import Path

import yaml

from evals.checks import CHECKS, FAIL, PASS

CASES_DIR = Path(__file__).parent / "cases"
ORIGINS = ("captured", "reconstructed")


class CaseError(ValueError):
    """A case that does not say where it comes from or what it checks."""


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    origin: str
    source: str
    base: str
    criteria: dict[str, dict]
    overrides: tuple = ()
    captured_at: str | None = None


def load_case(directory: Path) -> Case:
    directory = Path(directory)
    data = yaml.safe_load((directory / "case.yaml").read_text(encoding="utf-8")) or {}
    for field in ("title", "origin", "source", "base", "criteria"):
        if not data.get(field):
            raise CaseError(f"{directory.name}: missing {field}")
    if data["origin"] not in ORIGINS:
        raise CaseError(f"{directory.name}: origin must be one of {ORIGINS}")
    for name, params in data["criteria"].items():
        if name not in CHECKS:
            raise CaseError(f"{directory.name}: {name} is not a confirmed criterion")
        if (params or {}).get("expected") not in (PASS, FAIL):
            raise CaseError(f"{directory.name}: {name} needs expected: PASS or FAIL")
    extra = {}
    if (directory / "override.py").exists():
        extra = runpy.run_path(str(directory / "override.py"))
    if data["origin"] == "reconstructed" and not (
            extra.get("OVERRIDES") or extra.get("CAPTURED_AT")):
        raise CaseError(f"{directory.name}: reconstructed, but override.py changes nothing")
    return Case(id=directory.name, title=data["title"], origin=data["origin"],
                source=data["source"], base=data["base"], criteria=data["criteria"],
                overrides=tuple(extra.get("OVERRIDES", ())),
                captured_at=extra.get("CAPTURED_AT"))


def load_cases(directory: Path = CASES_DIR) -> list[Case]:
    return [load_case(path) for path in sorted(Path(directory).iterdir())
            if (path / "case.yaml").exists()]
