"""Load your own DEGIRO account statement (Dutch CSV export) into the pipeline.

Everything stays on your machine, in files git ignores. The ISINs of your
instruments are sent to Yahoo to find their listings.
"""

from __future__ import annotations

import argparse
import sys

from portfolio import importer
from portfolio.degiro import StatementError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statement", help="the account statement CSV (all dates)")
    args = parser.parse_args(argv)
    try:
        book, instruments = importer.import_statement(
            args.statement, progress=lambda m: print(m, file=sys.stderr))
    except (importer.ImportProblem, StatementError) as exc:
        print(f"nothing written: {exc}", file=sys.stderr)
        return 1

    print(f"{len(book['positions'])} holdings, book as of {book['as_of']}.")
    unknown = [p["isin"] for p in book["positions"] if not p["symbol_verified"]]
    unpriced = [i for i, e in instruments.items() if e["symbol"] is None and i not in unknown]
    if unknown:
        print("Fill in the Yahoo symbol in config/nova_book.yaml and "
              f"config/nova_instruments.yaml, then set symbol_verified: true: {', '.join(unknown)}")
    if unpriced:
        print("Sold, and no price history found. Add `estimate: true` in "
              "config/nova_instruments.yaml to carry them at your last trade price: "
              f"{', '.join(unpriced)}")
    print("Next: python pipeline.py --portfolio-only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
