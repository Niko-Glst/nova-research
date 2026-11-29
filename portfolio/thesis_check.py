"""Test the thesis stored at entry against the last close.

Only exit levels are machine-checkable. The stored text is shown as the owner
gave it and is never rewritten.
"""

from __future__ import annotations

from portfolio.book import Position

NO_THESIS = "no thesis stored"


def check(position: Position, close: float) -> dict:
    thesis = position.thesis or {}
    levels = thesis.get("exit_levels")
    texts = {k: thesis.get(k) for k in ("catalysts", "proves_it_wrong")}
    if not levels and not any(texts.values()):
        return {"status": NO_THESIS, "fired": [], **texts, "exit_levels": None}
    fired = []
    if levels:
        if "below" in levels and close <= levels["below"]:
            fired.append(f"close {close:.2f} is at or below {levels['below']:.2f} "
                         f"{position.currency}")
        if "above" in levels and close >= levels["above"]:
            fired.append(f"close {close:.2f} is at or above {levels['above']:.2f} "
                         f"{position.currency}")
        status = "exit level reached" if fired else "no exit level reached"
    else:
        status = "no exit levels stored; the text is not machine-checkable"
    return {"status": status, "fired": fired, **texts, "exit_levels": levels}
