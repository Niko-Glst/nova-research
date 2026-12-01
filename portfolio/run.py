"""One run of the pipeline: stage 3a of docs/PIPELINE.md.

Phase A (inside the capture): data check and every analysis. No history is
written. Phase B, only if all of A succeeded: reports and snapshots, then the
manifest with `complete: true`.
"""

from __future__ import annotations

import functools
import hashlib
import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from agents import report_archive, research_report, signal_snapshots
from common import replay
from common.files import atomic_write_text
from config.settings import ROOT_DIR, load_pipeline_config
from portfolio import datacheck, forward, stage, thesis_check
from portfolio.book import load_book
from portfolio.run_index import render_index

RUNS_DIR = ROOT_DIR / "runs"
REPORTS_DIR = ROOT_DIR / "reports"
MANIFEST = "manifest.json"
INPUTS = "inputs"
CONFIG_FILES = ("config/scoring.yaml", "config/pipeline.yaml", "config/allowed_sources.yaml",
                "config/custom_peers.yaml")


@dataclass
class RunResult:
    folder: Path
    manifest: dict

    @property
    def ok(self) -> bool:
        return not self.manifest["errors"]


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=ROOT_DIR, capture_output=True, text=True,
                              timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def new_folder(runs_dir: Path, day: str, kind: str = "") -> Path:
    """runs/DATE, then DATE-2, DATE-3: an earlier run is never overwritten."""
    stem = f"{day}-{kind}" if kind else day
    runs_dir.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        folder = runs_dir / (stem if number == 1 else f"{stem}-{number}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            number += 1


def _write_manifest(folder: Path, manifest: dict) -> None:
    atomic_write_text(folder / MANIFEST,
                      json.dumps(manifest, indent=2, ensure_ascii=False, default=str))


def _valuation(book, check) -> dict:
    values = {p.symbol: check.to_eur(p.quantity * check.quotes[p.symbol].close, p.currency)
              for p in book.positions}
    cash = sum(check.to_eur(amount, currency) for currency, amount in book.cash.items())
    total = sum(values.values()) + cash
    return {"total_eur": round(total, 2), "cash_eur": round(cash, 2),
            "positions": [{"symbol": p.symbol, "name": p.name, "quantity": p.quantity,
                           "close": check.quotes[p.symbol].close, "currency": p.currency,
                           "close_date": str(check.quotes[p.symbol].last_date),
                           "value_eur": round(values[p.symbol], 2),
                           "weight": values[p.symbol] / total if total else None}
                          for p in book.positions]}


def _phase_a(book, manifest: dict, folder: Path, now: datetime, config: dict,
             analyze: Callable, check_data: Callable, portfolio: Callable | None,
             research: bool, read_macro: Callable | None = None) -> tuple[object, dict, object]:
    reports, figures = {}, None
    with replay.record(folder / INPUTS, {"kind": "pipeline"}):
        holdings = {p.symbol: p.currency for p in book.positions}
        holdings.setdefault(config["benchmark"]["symbol"], config["benchmark"]["currency"])
        check = check_data(holdings, book.cash, now, config)
        manifest["warnings"] += check.warnings
        manifest["errors"] += check.errors
        if not check.errors and portfolio is not None:
            # First: it is quick, and a failure here saves a long research run.
            try:
                figures = portfolio(book, now, config)
            except Exception as exc:  # noqa: BLE001 -- reported, and it stops the run
                manifest["errors"].append(f"portfolio: {type(exc).__name__}: {exc}")
        backdrop = None
        if not manifest["errors"] and read_macro is not None:
            # Inside the capture. Each figure fails on its own, as unknown.
            backdrop = manifest["macro"] = read_macro()
        if not manifest["errors"] and research:
            for position in book.positions:
                # Caught inside the capture, so the inputs are kept for diagnosis.
                try:
                    shared = {} if backdrop is None else {"macro_figures": backdrop}
                    report = reports[position.symbol] = analyze(position.symbol, **shared)
                except Exception as exc:  # noqa: BLE001 -- reported, and it stops the run
                    manifest["errors"].append(
                        f"{position.symbol}: analysis failed -- {type(exc).__name__}: {exc}")
                    continue
                # A verdict with an analyst missing is not saved as this week's.
                manifest["errors"] += [f"{position.symbol}: {leg} failed -- {message}"
                                       for leg, message in (report.errors or {}).items()]
    return check, reports, figures


def _phase_b(reports: dict, manifest: dict, folder: Path, reports_dir: Path,
             stamp: datetime) -> None:
    for symbol, report in reports.items():
        entry = manifest["research"][symbol]
        report_archive.save_report(report, reports_dir, now=stamp)
        archived = report_archive.archive_path(reports_dir, report.symbol, stamp)
        entry["report"] = _relative(archived, folder)
        manifest["written"].append(entry["report"])
        _write_manifest(folder, manifest)
        if not signal_snapshots.has_peer_read(report):
            entry["snapshot"] = "not recorded: no peer comparison"
        else:
            result = signal_snapshots.record(report)
            entry["snapshot"] = result.reason()
            if result.recorded:
                manifest["written"].append(f"snapshot {symbol}")
        _write_manifest(folder, manifest)


def _freeze_weights(book, figures, forward_path: Path, manifest: dict) -> None:
    """After the run is complete, so a failure here is a warning, not a failed run."""
    if figures is None or not figures.weights:
        return
    try:
        held = {p.symbol: p for p in book.positions}
        if forward.freeze(figures.frozen_close, figures.weights,
                          {s: held[s].currency for s in figures.weights},
                          {s: held[s].quantity for s in figures.weights}, forward_path):
            manifest["written"].append("today's weights frozen to be followed")
    except Exception as exc:  # noqa: BLE001 -- the reports and snapshots stand
        manifest["warnings"].append(f"today's weights not frozen: {type(exc).__name__}: {exc}")


def _relative(path: Path, folder: Path) -> str:
    import os

    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:  # another drive
        return Path(path).resolve().as_uri()


def _summary(report) -> dict:
    thesis = getattr(report, "thesis", None)
    return {"verdict": report.verdict, "score": report.score, "confidence": report.confidence,
            "analyst_errors": dict(report.errors or {}),
            "thesis_now": None if thesis is None else
            {"summary": thesis.summary, "breaks_if": list(thesis.breaks_if)}}


def _finish(folder: Path, manifest: dict) -> None:
    """The manifest, then the index built from it, so the index never claims more."""
    _write_manifest(folder, manifest)
    try:
        atomic_write_text(folder / "index.html", render_index(manifest))
    except Exception as exc:  # noqa: BLE001 -- recorded, and the run is not complete
        manifest["complete"] = False
        manifest["errors"].append(f"index not written -- {type(exc).__name__}: {exc}")
        _write_manifest(folder, manifest)


def run(book_path=None, runs_dir: Path | None = None, reports_dir: Path | None = None,
        dry_run: bool = False, now: datetime | None = None,
        analyze: Callable = research_report.analyze,
        check_data: Callable = datacheck.check,
        portfolio: Callable = stage.run,
        portfolio_only: bool = False,
        forward_path: Path | None = None,
        read_macro: Callable | None = None,
        progress: Callable[[str], None] = lambda message: None) -> RunResult:
    if dry_run and portfolio_only:
        raise ValueError("--dry-run and --portfolio-only exclude each other")
    book = load_book(book_path)  # an unusable book stops before anything is made
    config = load_pipeline_config()
    now = now or datetime.now().astimezone()
    day = now.astimezone(ZoneInfo(config["dedupe_timezone"])).date().isoformat()
    kind = "dry" if dry_run else "portfolio" if portfolio_only else ""
    folder = new_folder(Path(runs_dir or RUNS_DIR), day, kind)
    reports_dir = Path(reports_dir or REPORTS_DIR)
    manifest = {
        "run_date": day, "started_at": now.isoformat(timespec="seconds"),
        "dry_run": dry_run, "portfolio_only": portfolio_only, "complete": False,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "model_version": research_report.MODEL_VERSION,
        "config_sha256": {name: _sha256(ROOT_DIR / name) for name in CONFIG_FILES},
        "book_sha256": _sha256(book.path), "book_as_of": str(book.as_of),
        "errors": [], "warnings": [], "written": [], "research": {},
    }
    if (now.date() - book.as_of).days > config["book_max_age_days"]:
        manifest["warnings"].append(f"the book is as of {book.as_of}; trades after that "
                                    "date are not in it")
    _write_manifest(folder, manifest)
    try:
        (folder / INPUTS).mkdir()
        shutil.copyfile(book.path, folder / INPUTS / "book.yaml")
        if book.statement is None:
            portfolio = None
            manifest["warnings"].append("the book names no statement: no portfolio figures")
            if portfolio_only:
                manifest["errors"].append("--portfolio-only needs a statement")
        else:
            instruments = stage.INSTRUMENTS_PATH
            for source, name in ((book.statement, "statement.csv"),
                                 (instruments, "instruments.yaml")):
                if source.exists():
                    shutil.copyfile(source, folder / INPUTS / name)
                    manifest["config_sha256"][name] = _sha256(source)
        forward_path = Path(forward_path or forward.PATH)
        if forward_path.exists():
            # The run reads its own copy, so its inputs are complete.
            shutil.copyfile(forward_path, folder / INPUTS / "forward_weights.yaml")
            manifest["config_sha256"]["forward_weights.yaml"] = _sha256(forward_path)
            if portfolio is stage.run:
                portfolio = functools.partial(
                    stage.run, forward_path=folder / INPUTS / "forward_weights.yaml")
        progress("data check, portfolio and research (no history is written yet)")
        check, reports, figures = _phase_a(book, manifest, folder, now, config, analyze,
                                           check_data, portfolio, not portfolio_only,
                                           read_macro)
        if figures is not None:
            manifest["warnings"] += figures.warnings
            manifest["portfolio"] = figures.summary
            for name, content in figures.files.items():
                atomic_write_text(folder / name, content)
        capture = replay.load_manifest(folder / INPUTS)
        manifest["sources_first_fetch"] = capture.get("first_fetch", {})
        manifest["quotes"] = {s: {"close": q.close, "date": str(q.last_date),
                                  "currency": q.currency} for s, q in check.quotes.items()}
        manifest["fx_per_eur"] = check.fx
        manifest["research"] = {s: _summary(r) for s, r in reports.items()}
        if not manifest["errors"]:
            manifest["valuation"] = _valuation(book, check)
            manifest["thesis_check"] = {
                p.symbol: thesis_check.check(p, check.quotes[p.symbol].close)
                for p in book.positions}
            if portfolio_only:
                manifest["complete"] = True  # nothing for phase B to write
            elif not dry_run:
                progress("writing reports and snapshots")
                _phase_b(reports, manifest, folder, reports_dir, now.replace(tzinfo=None))
                manifest["complete"] = True
                _freeze_weights(book, figures, forward_path, manifest)
    except Exception as exc:  # noqa: BLE001 -- reported, and it stops the run
        manifest["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        _finish(folder, manifest)
    return RunResult(folder, manifest)
