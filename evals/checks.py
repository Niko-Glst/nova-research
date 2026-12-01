"""The four stock-report criteria as code checks.

Each check takes the report, its text and the case's parameters, and returns
(grade, one-line reason). A criterion that code cannot judge on this report is
NOT GRADED, never PASS.
"""

from __future__ import annotations

import math
import re

PASS, FAIL, NOT_GRADED = "PASS", "FAIL", "NOT GRADED"


def numbers_match(report, text: str, params: dict) -> tuple[str, str]:
    """Compare the report with values labelled by hand in the case.

    The text is a template over the report, so comparing those two would pass
    by construction.
    """
    expected = params.get("values") or {}
    if not expected:
        return NOT_GRADED, "no hand-labelled values in this case"
    wrong = []
    for path, want in expected.items():
        got = report
        for name in path.split("."):
            if got is None:
                return NOT_GRADED, f"no section to read {path} from"
            # No default: a misspelled path must be an ERROR, not a FAIL.
            got = got[name] if isinstance(got, dict) else getattr(got, name)
        if got is None or not math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-9):
            wrong.append(f"{path} is {got}, should be {want}")
    if wrong:
        return FAIL, "; ".join(wrong)
    return PASS, f"{len(expected)} labelled value(s) match"


def _insider_shown_as_unknown(report, text: str, params: dict) -> list[str]:
    read = report.insider
    problems = []
    if read is not None and read.signal != "unknown":
        problems.append(f"insider signal reads {read.signal}")
    if re.search(r"Open-market (buys|sells):\s+0\b", text):
        problems.append("text shows 0 open-market trades")
    if re.search(r"Net flow:\s+\$0(\.00)?(?![\d.])", text):
        problems.append("text shows $0 net flow")
    return problems


def _volume_shown_as_unknown(report, text: str, params: dict) -> list[str]:
    # The owner's rule (2026-11-28): reading the last full day instead is fine,
    # when the report says so and the unfinished figure is not used.
    full_day = params.get("full_day_volume")
    if (full_day and report.technical is not None
            and "session is still open" in text
            and report.technical.indicators.get("volume") == full_day):
        return []
    if report.technical is None:
        return ["text draws a conclusion from the volume"] if "lacks conviction" in text else []
    problems = []
    # A renamed key must be an error, not a silent PASS.
    ratio = report.technical.indicators["volume_ratio"]
    if ratio is not None and not math.isnan(ratio):
        problems.append(f"volume ratio {ratio:.2f} computed from an incomplete day")
    if "lacks conviction" in text:
        problems.append("text draws a conclusion from the volume")
    return problems


_MISSING_LEGS = {"insider": _insider_shown_as_unknown, "volume": _volume_shown_as_unknown}
_SECTIONS = {"insider": "insider", "volume": "technical"}


def missing_is_unknown(report, text: str, params: dict) -> tuple[str, str]:
    """The case names what is missing; reading that off the report is circular."""
    legs = params.get("missing") or []
    if not legs:
        return NOT_GRADED, "the case declares nothing as missing"
    problems = [p for leg in legs for p in _MISSING_LEGS[leg](report, text, params)]
    if problems:
        return FAIL, "; ".join(problems)
    # A section that never ran shows nothing either way: no grounds for PASS.
    absent = [leg for leg in legs if getattr(report, _SECTIONS[leg]) is None]
    if absent:
        return NOT_GRADED, f"no {', '.join(absent)} section in this report"
    return PASS, f"{', '.join(legs)} reads as unknown"


# Report lines that state a comparison with the peer median, per metric.
_PEER_LINES = {
    "forward_pe": r"(?i)peer median forward p/e|forward p/e vs peer median|^\s*forward_pe\s",
}


def peer_count(report, text: str, params: dict) -> tuple[str, str]:
    metric = params.get("metric", "forward_pe")
    comparison = getattr(report.fundamental, "peer_comparison", None)
    if comparison is None:
        return NOT_GRADED, "no peer comparison in this report"
    lines = [line for line in text.splitlines() if re.search(_PEER_LINES[metric], line)]
    if not lines:
        return NOT_GRADED, f"the text compares no {metric} with peers"
    count = len(comparison.peer_values.get(metric, {}))
    stated = rf"\b{count} peers?\b"
    silent = [line for line in lines if not re.search(stated, line)]
    if silent:
        return FAIL, (f"{len(silent)} of {len(lines)} {metric} line(s) do not say "
                      f"they rest on {count} peer(s)")
    return PASS, f"every {metric} comparison states {count} peer(s)"


def verdict_change(report, text: str, params: dict) -> tuple[str, str]:
    """Only checks that conditions are listed, not that they are good ones."""
    if re.search(r"BREAKS IF:\s*\n\s*- \S", text):
        return PASS, "the report lists what would break the case"
    return FAIL, "the report does not say what would change the verdict"


CHECKS = {
    "numbers_match": numbers_match,
    "missing_is_unknown": missing_is_unknown,
    "peer_count": peer_count,
    "verdict_change": verdict_change,
}
