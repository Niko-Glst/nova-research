"""A technical read with a finished close, which a snapshot needs to be recorded."""

from types import SimpleNamespace


def closed(close_date: str = "2026-10-20", session_open: bool = False) -> SimpleNamespace:
    return SimpleNamespace(signal="neutral", indicators={}, close_date=close_date,
                           session_open=session_open)
