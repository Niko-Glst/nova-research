"""Record the raw answers of the data libraries, and play them back offline.

The patches sit on yfinance, urllib and praw rather than on our fetchers, so a
replay still runs our own parsing, which is where past bugs were.

Process-wide and not thread-safe: use it from capture.py or an eval runner,
never inside serve.py.
"""

from __future__ import annotations

import json
import os
import re
import socket
import tempfile
import urllib.parse
import urllib.request
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import yfinance as yf

from common import clock, codec, run_mode
from common.files import atomic_write_text
from common.rate_limit import RateLimiter

TAPE = "tape.json"
MANIFEST = "manifest.json"

TICKER_ATTRIBUTES = frozenset({
    "info", "insider_transactions", "options", "news", "splits",
    "quarterly_cashflow", "balance_sheet", "cashflow",
})
TICKER_METHODS = frozenset({"history", "option_chain", "get_earnings_dates"})
_SECRET_PARAMS = frozenset({"token", "apikey", "api_key", "key"})
_SECRET_ENV = re.compile(r"KEY|SECRET|TOKEN|PASSWORD|CLIENT_ID|USER_AGENT")
_POST_FIELDS = ("title", "selftext", "score", "created_utc", "permalink")

# (module, function) for every credential read that decides which sources run
_CREDENTIALS = (
    ("agents.sentiment_analyst", "get_reddit_credentials"),
    ("agents.news_sources", "get_tiingo_credentials"),
    ("agents.news_sources", "get_finnhub_credentials"),
    ("agents.sec_edgar", "get_sec_user_agent"),
)


class ReplayMiss(RuntimeError):
    """The replayed run asked for something the capture does not hold, or the
    other way round."""


class Session:
    """The recorded answers: for each call, a list in the order they came."""

    def __init__(self, recording: bool, tape: dict | None = None,
                 credentials: dict[str, bool | dict] | None = None) -> None:
        self.recording = recording
        self.tape: dict[str, list[dict]] = tape if tape is not None else {}
        self.credentials: dict[str, bool | dict] = credentials if credentials is not None else {}
        self.first_fetch: dict[str, str] = {}
        self.used: dict[str, int] = {}
        self.misses: list[str] = []

    def call(self, key_parts: list, live: Callable[[], object]):
        """Record `live()`, or return what it returned at capture time."""
        key = json.dumps(codec.encode(key_parts), sort_keys=True)
        if self.recording:
            self.first_fetch.setdefault(str(key_parts[0]), clock_free_now())
            try:
                value = live()
            except ReplayMiss:
                raise
            except Exception as exc:
                entry = {"err": codec.encode_error(exc)}
            else:
                # Outside the try: our failure to record is not the source's error.
                try:
                    entry = {"ok": codec.encode(value)}
                except (TypeError, ValueError) as exc:
                    self.miss(f"cannot record {key_parts[:3]}: {exc}")
            self.tape.setdefault(key, []).append(entry)
        else:
            entries = self.tape.get(key, [])
            position = self.used.get(key, 0)
            if position >= len(entries):
                self.miss(f"not in the capture (call {position + 1}): {key[:200]}")
            entry = entries[position]
            self.used[key] = position + 1
        # The live run gets the round-tripped value too, so both see the same objects.
        if "err" in entry:
            raise codec.decode_error(entry["err"])
        return codec.decode(entry["ok"])

    def miss(self, message: str):
        # Remembered because analyze() swallows exceptions into report.errors.
        self.misses.append(message)
        raise ReplayMiss(message)

    def unused(self) -> list[str]:
        return [key for key, entries in self.tape.items() if self.used.get(key, 0) < len(entries)]


def clock_free_now() -> str:
    """The real time, also while the analysis clock is pinned."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def redact_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    query = [(k, "REDACTED" if k.lower() in _SECRET_PARAMS else v)
             for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))


# --------------------------------------------------------------------------
# Stand-ins for the libraries
# --------------------------------------------------------------------------


FUND_PARTS = frozenset({"equity_holdings", "top_holdings", "sector_weightings"})


class _FundsData:
    """yfinance's FundsData cannot be recorded whole: each part is its own call."""

    def __init__(self, session: Session, symbol: str, real) -> None:
        self._session, self._symbol, self._real = session, symbol, real

    def __getattr__(self, name):
        if name not in FUND_PARTS:
            self._session.miss(f"yfinance funds_data.{name} is not covered by common/replay.py")
        return self._session.call(["yfinance", self._symbol, "funds_data", name],
                                  lambda: getattr(self._real.funds_data, name))


def _ticker_class(session: Session, real_class):
    class Ticker:
        def __init__(self, symbol, *args, **kwargs):
            self.ticker = symbol
            # never built in replay
            self._real = real_class(symbol, *args, **kwargs) if session.recording else None

        def __getattr__(self, name):
            if name == "funds_data":
                return _FundsData(session, self.ticker, self._real)
            if name in TICKER_ATTRIBUTES:
                return session.call(["yfinance", self.ticker, name],
                                    lambda: getattr(self._real, name))
            if name in TICKER_METHODS:
                return lambda *a, **kw: session.call(
                    ["yfinance", self.ticker, name, list(a), kw],
                    lambda: getattr(self._real, name)(*a, **kw))
            session.miss(f"yfinance.Ticker.{name} is not covered by common/replay.py")

    return Ticker


def _search_class(session: Session, real_class):
    class Search:
        def __init__(self, query, **kwargs):
            self.news = session.call(["yfinance.search", query, kwargs],
                                     lambda: real_class(query, **kwargs).news)

    return Search


class _Response:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        body, self._body = self._body, b""
        return body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _urlopen(session: Session, real_urlopen):
    def urlopen(request, *args, **kwargs):
        url = getattr(request, "full_url", request)

        def live() -> bytes:
            with real_urlopen(request, *args, **kwargs) as response:
                return response.read()

        return _Response(session.call(["http", redact_url(url)], live))

    return urlopen


def _reddit_class(session: Session, real_module):
    class Reddit:
        def __init__(self, **kwargs):  # holds the client secret: never part of a key
            self._real = real_module.Reddit(**kwargs) if session.recording else None

        def subreddit(self, name):
            def search(query, **kwargs):
                def live():
                    posts = self._real.subreddit(name).search(query, **kwargs)
                    return [{f: getattr(p, f, None) for f in _POST_FIELDS} for p in posts]

                found = session.call(["reddit", name, query, kwargs], live)
                return [SimpleNamespace(**post) for post in found]

            return SimpleNamespace(search=search)

    return Reddit


def _credential(session: Session, name: str, real):
    def get(*args, **kwargs):
        if session.recording:
            try:
                value = real(*args, **kwargs)
            except Exception as exc:
                error = {"err": codec.encode_error(exc)}
                session.credentials[name] = error
                # The live run raises the round-tripped error too, as in Session.call.
                raise codec.decode_error(error["err"]) from None
            session.credentials[name] = True
            return value
        if name not in session.credentials:
            session.miss(f"{name} was not read at capture time")
        stored = session.credentials[name]
        if stored is not True:
            raise codec.decode_error(stored["err"])
        if name == "get_sec_user_agent":
            return "replay"
        return SimpleNamespace(client_id="replay", client_secret="replay",
                               user_agent="replay", api_key="replay")

    return get


def _local_reader(session: Session, name: str, real):
    """Our own history, as it stood at capture time. The arguments are not part
    of the key: the one call analyze makes passes none."""
    def read(*args, **kwargs):
        return session.call(["local", name], lambda: real(*args, **kwargs))

    return read


# --------------------------------------------------------------------------
# The session
# --------------------------------------------------------------------------


@contextmanager
def _patched(patches: list[tuple[object, str, object]]) -> Iterator[None]:
    originals = [(target, name, getattr(target, name)) for target, name, _ in patches]
    try:
        for target, name, value in patches:
            setattr(target, name, value)
        yield
    finally:
        for target, name, value in originals:
            setattr(target, name, value)


@contextmanager
def _session(session: Session, moment: datetime) -> Iterator[Session]:
    import importlib

    import praw

    from agents import currency, flow_evidence, sec_edgar, signal_snapshots, ta_analyst
    from backtests import market_data
    from correlations import data as correlation_data

    def blocked(*args, **kwargs):
        session.miss("a network connection was attempted during replay")

    saved_rates, saved_empty = dict(currency._rates), set(ta_analyst._known_empty)
    with tempfile.TemporaryDirectory(prefix="nova-replay-") as scratch:
        patches: list[tuple[object, str, object]] = [
            (yf, "Ticker", _ticker_class(session, yf.Ticker)),
            (yf, "Search", _search_class(session, yf.Search)),
            (urllib.request, "urlopen", _urlopen(session, urllib.request.urlopen)),
            (praw, "Reddit", _reddit_class(session, SimpleNamespace(Reddit=praw.Reddit))),
            # empty disk caches, so every answer comes from the library or the tape
            (market_data, "OHLCV_CACHE", Path(scratch) / "ohlcv"),
            (market_data, "EARNINGS_CACHE", Path(scratch) / "earnings"),
            (correlation_data, "CACHE_DIR", Path(scratch) / "prices"),
            (sec_edgar, "CACHE_DIR", Path(scratch) / "sec"),
            (signal_snapshots, "load_rows",
             _local_reader(session, "signal_rows", signal_snapshots.load_rows)),
            (flow_evidence, "issuance_reference",
             _local_reader(session, "issuance_reference", flow_evidence.issuance_reference)),
        ]
        for module_name, function in _CREDENTIALS:
            module = importlib.import_module(module_name)
            patches.append((module, function,
                            _credential(session, function, getattr(module, function))))
        if not session.recording:
            from curl_cffi import requests as curl_requests

            patches += [
                (RateLimiter, "wait", lambda self: None),
                (ta_analyst, "_sleep", lambda seconds: None),
                # yfinance goes through libcurl, which the socket block cannot see
                (curl_requests.Session, "request", blocked),
                (curl_requests.AsyncSession, "request", blocked),
                (socket.socket, "connect", blocked),
            ]
        try:
            currency._rates.clear()
            currency._rates["USD"] = 1.0
            ta_analyst._known_empty.clear()
            with _patched(patches), clock.pinned(moment):
                yield session
        finally:
            currency._rates.clear()
            currency._rates.update(saved_rates)
            ta_analyst._known_empty.clear()
            ta_analyst._known_empty.update(saved_empty)


def _check_no_secrets(text: str) -> None:
    for name, value in os.environ.items():
        if _SECRET_ENV.search(name) and len(value) >= 8:
            if value in text or json.dumps(value)[1:-1] in text:
                raise RuntimeError(f"Capture not written: it contains the value of {name}.")


@contextmanager
def record(directory: str | Path, manifest: dict | None = None) -> Iterator[Session]:
    """Run live and save every answer to `directory`.

    `manifest` is stored with the capture; the block may add to it. Nothing is
    written if the block raises.
    """
    from config import settings  # noqa: F401  (loads .env before the secret scan)

    moment = datetime.now().astimezone()
    manifest = manifest if manifest is not None else {}
    session = Session(recording=True)
    with run_mode.recording(), _session(session, moment):
        yield session
    if session.misses:
        raise ReplayMiss("; ".join(session.misses))
    manifest.update(tape_format=1, captured_at=moment.isoformat(), credentials=session.credentials,
                    first_fetch=session.first_fetch)
    tape = json.dumps(session.tape, ensure_ascii=False)
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2)
    _check_no_secrets(tape + manifest_text)
    directory = Path(directory)
    atomic_write_text(directory / TAPE, tape)
    atomic_write_text(directory / MANIFEST, manifest_text)


def load_manifest(directory: str | Path) -> dict:
    return json.loads((Path(directory) / MANIFEST).read_text(encoding="utf-8"))


def apply_overrides(tape: dict, overrides) -> dict:
    """A copy of `tape` with recorded answers rewritten, for eval cases.

    Each override is (prefix of the call's key parts, function of the answer).
    One that matches no successful call raises: the case would test nothing.
    """
    changed = dict(tape)
    for prefix, transform in overrides:
        matched = False
        for key, entries in changed.items():
            if codec.decode(json.loads(key))[:len(prefix)] != list(prefix):
                continue
            rewritten = []
            for entry in entries:
                if "ok" in entry:
                    matched = True
                    entry = {"ok": codec.encode(transform(codec.decode(entry["ok"])))}
                rewritten.append(entry)
            changed[key] = rewritten
        if not matched:
            raise ReplayMiss(f"override matches no recorded answer: {list(prefix)}")
    return changed


@contextmanager
def replay(directory: str | Path, strict: bool = True, overrides=(),
           captured_at: str | None = None) -> Iterator[Session]:
    """Answer from the capture in `directory`: no network, no history written.

    A call the capture lacks always raises on exit. Recorded answers that were
    never asked for raise too when `strict`, else they only warn (for code that
    has changed since the capture).
    """
    directory = Path(directory)
    manifest = load_manifest(directory)
    tape = json.loads((directory / TAPE).read_text(encoding="utf-8"))
    session = Session(recording=False, tape=apply_overrides(tape, overrides),
                      credentials=manifest["credentials"])
    moment = datetime.fromisoformat(captured_at or manifest["captured_at"])
    with run_mode.replaying(), _session(session, moment):
        yield session
    if session.misses:
        raise ReplayMiss(f"{len(session.misses)} miss(es): " + "; ".join(session.misses[:5]))
    unused = session.unused()
    if unused:
        message = f"{len(unused)} recorded call(s) never used: " + "; ".join(unused[:5])
        if strict:
            raise ReplayMiss(message)
        warnings.warn(message, stacklevel=3)
