"""One way to read a provider's company name."""

from __future__ import annotations

import re

# The share class some providers append: "TAYLOR WIMPEY PLC ORD 1P".
_SHARE_CLASS = re.compile(
    r"\s+ord(inary)?\.?(\s+(shs?|shares?))?(\s+(gbp|eur|usd|sek|nok|dkk|chf)?[\d\s./]*p?)?$",
    re.IGNORECASE,
)

# Legal-form suffixes: nobody writes "Schneider Electric S.E." in a post title.
_LEGAL_SUFFIX = re.compile(
    r"[\s,]+(s\.?e|s\.?a|a\.?g|aktiengesellschaft|plc|n\.?v|ltd|limited|inc|corp|"
    r"corporation|co|company|holdings?|group)\.?$",
    re.IGNORECASE,
)


def plain_company_name(company_name: str) -> str:
    """The name without share class and legal suffixes:
    'BE Semiconductor Industries N.V.' -> 'BE Semiconductor Industries'."""
    name = _SHARE_CLASS.sub("", company_name.strip()).strip()
    while True:
        stripped = _LEGAL_SUFFIX.sub("", name).strip()
        if stripped == name or not stripped:
            return name
        name = stripped


def same_company(first: str, second: str) -> bool:
    """Whether two spellings name the same company. Exact after normalising:
    a partial match would catch people and parent or sister companies."""
    def key(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", plain_company_name(name).lower())

    return bool(key(first)) and key(first) == key(second)
