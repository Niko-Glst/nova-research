"""What the desk note may see of a run folder: percentages, never amounts.

The loader takes only the fields listed here; values, quantities, prices, rates
and thesis levels are never handed to the renderer. A second line of defence
withholds anything that looks like an amount or a local path.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from common.files import atomic_write_text

WITHHELD = "[amount withheld]"
PATH_WITHHELD = "[path withheld]"
EVALS_COPY = "evals_summary.json"
WEEKLY_COLUMNS = ("friday", "book_return", "benchmark_return", "risk_free")
# Amounts below this are not searched for: they collide with counts and percentages.
SMALLEST_AMOUNT = 1000

_CODES = r"(?:EUR|USD|GBP|CHF|HKD|GBp|€|\$|£)"
_NUMBER = r"[-+]?\d[\d.,]*(?:\s?(?:k|m|bn|M|B)\b)?"
_MONEY = re.compile(rf"(?:{_CODES}\s?{_NUMBER})|(?:{_NUMBER}\s?{_CODES}(?![A-Za-z=]))")
# Paths hold spaces (this project's own folder does), so everything from where one
# starts to the end of its line goes. Drive, UNC, file URL, home-like roots and the
# repository's own folders.
_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|file:/|\\\\|(?<![\w.])/(?:home|Users|mnt|var|tmp)/"
                   r"|(?<![\w/])(?:runs|reports|data|config|evals)[\\/])[^\n<>]*")


class NoteError(ValueError):
    """The note cannot be written."""


@dataclass
class RunData:
    folder: Path
    run_date: str
    model_version: str
    git_commit: str
    benchmark: dict
    portfolio_only: bool
    book_as_of: str
    portfolio: dict
    weekly: list[dict]
    holdings: list[dict]  # symbol, name, weight, verdict, score, thesis status
    macro: list[dict]  # agents/macro figures of the run; empty before 2026-11-30
    cash_weight: float | None
    warnings: list[str]
    amounts: set[float] = field(default_factory=set)  # only for the guard
    evals: dict | None = None


def _spellings(amount: float) -> set[str]:
    whole = f"{abs(amount):.0f}"
    grouped = f"{abs(amount):,.0f}"
    cents = f"{abs(amount):.2f}"
    return {whole, grouped, grouped.replace(",", "."), cents, cents.replace(".", ","),
            f"{abs(amount):,.2f}"}


def find_amounts(text: str, amounts: set[float]) -> list[str]:
    """Everything in `text` that must not be in the note."""
    found = [m.group(0) for m in _MONEY.finditer(text)]
    found += [m.group(0) for m in _PATH.finditer(text)]
    for amount in amounts:
        if abs(amount) < SMALLEST_AMOUNT:
            continue
        for spelling in _spellings(amount):
            if re.search(rf"(?<![\d.,]){re.escape(spelling)}(?![\d%]|[.,]\d|-\d\d-)", text):
                found.append(spelling)
    return found


def scrub(text: str, amounts: set[float]) -> str:
    """`text` with amounts and local paths named as withheld, never dropped."""
    text = _PATH.sub(PATH_WITHHELD, str(text))
    text = _MONEY.sub(WITHHELD, text)
    for found in find_amounts(text, amounts):
        text = text.replace(found, WITHHELD)
    return text


def _amounts(manifest: dict, weekly_rows: list[dict]) -> set[float]:
    out: set[float] = set()
    valuation = manifest.get("valuation") or {}
    for key in ("total_eur", "cash_eur"):
        if valuation.get(key) is not None:
            out.add(float(valuation[key]))
    for p in valuation.get("positions", []):
        out.update(float(p[k]) for k in ("value_eur", "quantity") if p.get(k) is not None)
        if p.get("quantity") and p.get("close"):
            out.add(float(p["quantity"]) * float(p["close"]))
    for row in weekly_rows:
        for key in ("value", "flow", "estimated"):
            if row.get(key) not in (None, ""):
                out.add(float(row[key]))
    return out


def copy_evals(folder: Path, results_dir: Path) -> None:
    """Keep the latest eval results in the run folder, which the note is built from."""
    # Dated result files only: a README must not pass for the latest results.
    latest = max(results_dir.glob("2???-??-??_*.md"), default=None) if results_dir.exists() else None
    if latest is None:
        return
    text = latest.read_text(encoding="utf-8")

    def find(pattern: str) -> str:
        match = re.search(pattern, text)
        return match.group(1) if match else ""

    summary = {"file": f"evals/results/{latest.name}",
               "sha256": hashlib.sha256(latest.read_bytes()).hexdigest(),
               "date": find(r"# Eval results (.+)"), "commit": find(r"Commit: `(\w+)`"),
               "result": find(r"\*\*(.+?)\*\*"),
               "counts": find(r"Not counted: (.+?)\.\s*\n"),
               "criteria": re.findall(r"^- (\w+: .+)$", text, re.MULTILINE)}
    atomic_write_text(folder / EVALS_COPY, json.dumps(summary, indent=2))
    shutil.copyfile(latest, folder / "evals_results.md")


def _holdings(manifest: dict) -> tuple[list[dict], float | None]:
    valuation = manifest.get("valuation") or {}
    positions = valuation.get("positions") or []
    if not positions:
        return [], None
    total = valuation.get("total_eur")
    thesis = manifest.get("thesis_check") or {}
    rows = []
    for p in positions:
        research = manifest.get("research", {}).get(p["symbol"], {})
        rows.append({"symbol": p["symbol"], "name": p["name"], "weight": p["weight"],
                     "verdict": research.get("verdict"), "score": research.get("score"),
                     "thesis": (thesis.get(p["symbol"]) or {}).get("status")})
    cash = valuation.get("cash_eur")
    return rows, None if cash is None or not total else cash / total


def load(folder: str | Path) -> RunData:
    folder = Path(folder)
    path = folder / "manifest.json"
    if not path.exists():
        raise NoteError(f"{folder} has no manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("errors"):
        raise NoteError("the run has errors")
    if manifest.get("dry_run"):
        raise NoteError("a dry run is not written up")
    if not manifest.get("complete"):
        raise NoteError("the run is not complete")
    portfolio = manifest.get("portfolio")
    if not portfolio or not portfolio.get("benchmark"):
        raise NoteError("the run has no portfolio figures, or predates them: run it again")
    with (folder / "weekly.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    holdings, cash = _holdings(manifest)
    evals = folder / EVALS_COPY
    return RunData(
        folder=folder, run_date=manifest["run_date"], model_version=manifest["model_version"],
        git_commit=(manifest.get("git_commit") or "")[:7], benchmark=portfolio["benchmark"],
        portfolio_only=bool(manifest.get("portfolio_only")),
        book_as_of=manifest.get("book_as_of", ""), portfolio=portfolio,
        weekly=[{k: row.get(k, "") for k in WEEKLY_COLUMNS} for row in rows],
        macro=list(manifest.get("macro") or []),
        holdings=holdings, cash_weight=cash, warnings=list(manifest.get("warnings", [])),
        amounts=_amounts(manifest, rows),
        evals=json.loads(evals.read_text(encoding="utf-8")) if evals.exists() else None)
