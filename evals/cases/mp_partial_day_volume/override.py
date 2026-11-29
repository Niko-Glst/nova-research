"""The last daily bar holds only part of the day's volume."""


def _partial_last_bar(history):
    history = history.copy()
    history.iloc[-1, history.columns.get_loc("Volume")] = 1_774_032
    return history


CAPTURED_AT = "2026-11-27T16:54:00+01:00"
OVERRIDES = [(["yfinance", "MP", "history"], _partial_last_bar)]
