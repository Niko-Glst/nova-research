"""Four rows from the captured TW.L table: two buybacks, two director buys."""

import pandas as pd

_ROWS = [  # insider, shares, value, text, date
    ("Warby (Sarah)", 25000, 25100.0, "Bought at price 1.00 per share.", "2026-11-17"),
    ("Taylor Wimpey PLC", 610000, 628910.0, "Buy Back at price 1.03 per share.", "2026-11-13"),
    ("Daly (Jennifer)", 7520, 7753.0, "Bought at price 1.03 per share.", "2026-11-13"),
    ("Taylor Wimpey PLC", 580000, 621180.0, "Buy Back at price 1.07 per share.", "2026-10-30"),
]


def _four_rows(frame):
    rows = [{"Insider": who, "Shares": shares, "Value": value, "Text": text,
             "Start Date": pd.Timestamp(day), "URL": "", "Position": "",
             "Transaction": "", "Ownership": "D"}
            for who, shares, value, text, day in _ROWS]
    return pd.DataFrame(rows, columns=frame.columns)


OVERRIDES = [(["yfinance", "TW.L", "insider_transactions"], _four_rows)]
