"""Capture the raw inputs of one stock report, and replay it offline.

    python capture.py capture MP                 # live, saved under runs/
    python capture.py replay runs/DATE/inputs/MP # offline, compared with the capture

Neither command records a signal snapshot or saves a report.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
import sys
from datetime import date
from importlib.metadata import version
from pathlib import Path

from agents import macro, research_report
from common import replay
from config.settings import ROOT_DIR

CONFIG_FILES = ("scoring.yaml", "allowed_sources.yaml", "custom_peers.yaml",
                "strategy.yaml", "correlation_universes.yaml")
REPORT = "report.txt"


def config_hashes() -> dict[str, str | None]:
    out = {}
    for name in CONFIG_FILES:
        path = ROOT_DIR / "config" / name
        out[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    return out


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT_DIR, capture_output=True, text=True,
                          check=False).stdout.strip()


def capture(symbol: str, directory: Path, **arguments):
    """Run analyze live and save its raw inputs and its report to `directory`."""
    manifest = {
        "symbol": symbol.strip().upper(),
        "arguments": arguments,  # ask_peers is never given: a capture cannot prompt
        "model_version": research_report.MODEL_VERSION,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "versions": {"python": platform.python_version(),
                     **{p: version(p) for p in ("pandas", "numpy", "yfinance")}},
        "config_sha256": config_hashes(),
        "tape_has_macro": True,
    }
    with replay.record(directory, manifest):
        report = research_report.analyze(symbol, **arguments)
        text = research_report.format_report(report)
        manifest.update(verdict=report.verdict, score=report.score, errors=report.errors)
    (directory / REPORT).write_text(text, encoding="utf-8")
    return report


def replay_arguments(manifest: dict) -> dict:
    """The captured arguments. A tape from before 7.0.0 holds no macro answers, so
    the leg is unknown there rather than fetched."""
    arguments = dict(manifest["arguments"])
    if not manifest.get("tape_has_macro"):
        arguments["macro_figures"] = macro.unavailable("not on tape")
    return arguments


def run_replay(directory: Path, strict: bool = True):
    """The report rebuilt from the capture in `directory`, and its text."""
    manifest = replay.load_manifest(directory)
    changed = [name for name, digest in config_hashes().items()
               if digest != manifest["config_sha256"].get(name)]
    if changed:
        print(f"WARNING: config changed since the capture: {', '.join(changed)}",
              file=sys.stderr)
    with replay.replay(directory, strict=strict):
        report = research_report.analyze(manifest["symbol"], **replay_arguments(manifest))
        text = research_report.format_report(report)
    return report, text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    take = commands.add_parser("capture", help="run live and save the raw inputs")
    take.add_argument("symbol")
    take.add_argument("--out", type=Path, help="default: runs/DATE/inputs/SYMBOL")
    again = commands.add_parser("replay", help="rebuild the report offline")
    again.add_argument("directory", type=Path)
    again.add_argument("--lenient", action="store_true",
                       help="only warn about recorded answers that were not used")
    args = parser.parse_args(argv)

    if args.command == "capture":
        symbol = args.symbol.strip().upper()
        directory = args.out or ROOT_DIR / "runs" / date.today().isoformat() / "inputs" / symbol
        if (directory / replay.TAPE).exists():
            parser.error(f"{directory} already holds a capture; pass another --out")
        report = capture(symbol, directory)
        print(report.summary)
        for leg, error in report.errors.items():
            print(f"  {leg}: {error}")
        print(f"Saved to {directory}")
        return 0

    report, text = run_replay(args.directory, strict=not args.lenient)
    print(report.summary)
    same = text == (args.directory / REPORT).read_text(encoding="utf-8")
    print("Identical to the captured report." if same else "DIFFERS from the captured report.")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
