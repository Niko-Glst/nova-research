"""Grade every case offline and write a results page.

    python -m evals.run

Needs the captures in evals/fixtures/ (gitignored); a case without its capture
is SKIPPED. Only PASS and FAIL count towards the pass rate.
"""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

import capture
from agents import research_report
from common import replay
from evals.checks import CHECKS, FAIL, NOT_GRADED, PASS
from evals.loader import Case, load_cases

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "evals" / "fixtures"
RESULTS_DIR = ROOT / "evals" / "results"
ERROR, SKIPPED = "ERROR", "SKIPPED"


def grade_case(case: Case, fixtures: Path = FIXTURES_DIR) -> list[dict]:
    """One row per criterion of the case."""
    def rows(grade_of):
        found = []
        for name, params in case.criteria.items():
            grade, reason = grade_of(name, params)
            found.append({"case": case.id, "criterion": name, "grade": grade,
                          "expected": params["expected"], "reason": reason})
        return found

    base = Path(fixtures) / case.base
    if not (base / replay.TAPE).exists():
        return rows(lambda n, p: (SKIPPED, f"capture {case.base} is not on this machine"))
    try:
        manifest = replay.load_manifest(base)
        # Not strict: a later code change may stop asking for something.
        with replay.replay(base, strict=False, overrides=case.overrides,
                           captured_at=case.captured_at):
            report = research_report.analyze(manifest["symbol"],
                                             **capture.replay_arguments(manifest))
            text = research_report.format_report(report)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"[:200]
        return rows(lambda n, p: (ERROR, reason))

    def check(name, params):
        try:
            return CHECKS[name](report, text, params)
        except Exception as exc:
            return ERROR, f"{type(exc).__name__}: {exc}"[:200]

    return rows(check)


def results_page(rows: list[dict], commit: str, when: str) -> str:
    graded = [r for r in rows if r["grade"] in (PASS, FAIL)]
    passed = sum(r["grade"] == PASS for r in graded)
    lines = [f"# Eval results {when}", "", f"Commit: `{commit}`", "",
             f"**{passed} of {len(graded)} graded checks pass.** Not counted: "
             + ", ".join(f"{sum(r['grade'] == g for r in rows)} {g}"
                         for g in (NOT_GRADED, ERROR, SKIPPED)) + ".", ""]
    # Per criterion, so an easy check cannot hide behind the total.
    for name in CHECKS:
        grades = [r["grade"] for r in graded if r["criterion"] == name]
        if grades:
            lines.append(f"- {name}: {grades.count(PASS)} of {len(grades)} pass")
    lines += ["", "| Case | Criterion | Grade | Expected | Reason |", "|---|---|---|---|---|"]
    for r in rows:
        counted = r["grade"] in (PASS, FAIL)
        flag = "" if not counted or r["grade"] == r["expected"] else " (changed)"
        reason = r["reason"].replace("|", "/").replace("\n", " ")
        lines.append(f"| {r['case']} | {r['criterion']} | {r['grade']}{flag} "
                     f"| {r['expected']} | {reason} |")
    return "\n".join(lines) + "\n"


def current_commit() -> str:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()

    dirty = " (uncommitted changes)" if git("status", "--porcelain") else ""
    return git("rev-parse", "--short", "HEAD") + dirty


def main() -> int:
    rows = [row for case in load_cases() for row in grade_case(case)]
    now = datetime.now()
    commit = current_commit()
    page = results_page(rows, commit, now.strftime("%Y-%m-%d %H:%M"))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{now:%Y-%m-%d_%H%M%S}.md"
    path.write_text(page, encoding="utf-8")
    print(page)
    print(f"Written to {path}")
    # A baseline is expected to fail; only a case that could not run is an error.
    return exit_code(rows)


def exit_code(rows: list[dict]) -> int:
    """1 if a case errored, or if nothing at all was graded."""
    if any(r["grade"] == ERROR for r in rows):
        return 1
    return 0 if any(r["grade"] in (PASS, FAIL) for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
