"""Write the desk note of a run folder: HTML and PDF, percentages only."""

from __future__ import annotations

import argparse
import subprocess
import sys

from config.settings import ROOT_DIR
from portfolio import desk_note
from portfolio.note_data import NoteError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="a run folder, e.g. runs/2026-11-29")
    args = parser.parse_args(argv)
    try:
        page, pdf = desk_note.write(args.run, evals_dir=ROOT_DIR / "evals" / "results")
    except (NoteError, OSError, subprocess.SubprocessError) as exc:
        print(f"no desk note: {exc}", file=sys.stderr)
        return 1
    print(f"{page}\n{pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
