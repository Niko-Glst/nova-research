"""Only ALB and IPX keep a forward P/E."""


def _without_forward_pe(info):
    return {key: value for key, value in info.items() if key != "forwardPE"}


OVERRIDES = [(["yfinance", peer, "info"], _without_forward_pe)
             for peer in ("UEC", "LAC", "TMC", "CRML")]
