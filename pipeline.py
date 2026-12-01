"""Run the weekly pipeline on the book. See docs/PIPELINE.md."""

from __future__ import annotations

import argparse
import sys

from agents import macro
from portfolio import run as pipeline_run
from portfolio.book import BookError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Research output only, not financial advice.")
    parser.add_argument("--book", help="book file (default config/nova_book.yaml)")
    parser.add_argument("--dry-run", action="store_true",
                        help="check data and research, write no report or snapshot")
    parser.add_argument("--portfolio-only", action="store_true",
                        help="values, M2 and correlations only; no research, no history")
    args = parser.parse_args(argv)
    if args.dry_run and args.portfolio_only:
        parser.error("--dry-run and --portfolio-only exclude each other")
    try:
        result = pipeline_run.run(args.book, dry_run=args.dry_run, read_macro=macro.read,
                                  portfolio_only=args.portfolio_only,
                                  progress=lambda m: print(m, file=sys.stderr))
    except BookError as exc:
        print(f"book: {exc}", file=sys.stderr)
        return 1
    for line in result.manifest["warnings"]:
        print(f"warning: {line}", file=sys.stderr)
    for line in result.manifest["errors"]:
        print(f"error: {line}", file=sys.stderr)
    print(f"{'done' if result.ok else 'stopped'}: {result.folder / 'index.html'}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
