"""Capture and replay (docs/PIPELINE.md section 5), offline with fake libraries."""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from collections import namedtuple
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import yfinance as yf

import capture
from agents import (breadth_history, fa_analyst, flow_history, implied_move, report_archive,
                    sec_edgar, signal_snapshots, snapshot_store, track_record)
from backtests import market_data
from common import clock, codec, replay, run_mode
from common.rate_limit import RateLimiter
from correlations import html as correlation_html


def round_trip(value):
    return codec.loads(codec.dumps(value))


def test_frames_round_trip_with_time_zones_and_missing_values():
    index = pd.DatetimeIndex(["2026-01-02", "2026-01-05"], tz="America/New_York", name="Date")
    frame = pd.DataFrame({"Close": [1.5, np.nan], "Volume": [10, 20], "Text": ["a", None],
                          "When": pd.to_datetime(["2026-01-01", None])}, index=index)
    pd.testing.assert_frame_equal(round_trip(frame), frame)


def test_statement_columns_series_and_empty_frames_round_trip():
    statement = pd.DataFrame([[1.0, 2.0]], index=["Net Buyback"],
                             columns=pd.to_datetime(["2025-12-31", "2024-12-31"]))
    pd.testing.assert_frame_equal(round_trip(statement), statement)
    splits = pd.Series([4.0], index=pd.DatetimeIndex(["2020-08-31"], tz="America/New_York"),
                       name="Stock Splits")
    pd.testing.assert_series_equal(round_trip(splits), splits)
    pd.testing.assert_frame_equal(round_trip(pd.DataFrame()), pd.DataFrame())


def test_plain_values_round_trip():
    chain = namedtuple("Options", ["calls", "underlying"])(1, {"x": float("inf")})
    value = {"info": {"pe": float("nan"), "n": np.int64(3)}, "chain": chain, 1: (2, b"x")}
    out = round_trip(value)
    assert np.isnan(out["info"]["pe"]) and out["info"]["n"] == 3
    assert out["chain"].calls == 1 and out["chain"].underlying["x"] == float("inf")
    assert out[1] == (2, b"x")


def test_unknown_types_are_refused():
    with pytest.raises(TypeError):
        codec.dumps(object())


def test_errors_keep_their_class_and_lose_the_body():
    error = urllib.error.HTTPError("https://x.test/a?token=abc", 429, "slow down", {}, None)
    stored = codec.encode_error(error)
    assert "abc" not in json.dumps(stored)
    back = codec.decode_error(stored)
    assert isinstance(back, urllib.error.HTTPError) and back.code == 429
    assert isinstance(codec.decode_error(codec.encode_error(TimeoutError("t"))), TimeoutError)
    bad_json = json.JSONDecodeError("bad", "secret body", 0)
    assert "secret body" not in json.dumps(codec.encode_error(bad_json))


def test_secrets_are_redacted_from_urls():
    assert "abc" not in replay.redact_url("https://x.test/a?symbol=MP&token=abc")


def test_pinned_clock():
    moment = datetime(2026, 1, 2, 23, 30, tzinfo=timezone.utc)
    with clock.pinned(moment):
        assert clock.now(timezone.utc) == moment
        assert clock.now() == moment.replace(tzinfo=None)
        assert clock.timestamp() == moment.timestamp()
    assert clock.now(timezone.utc) > moment.replace(year=2025)


# --- record and replay against fake libraries ---------------------------------


class FakeTicker:
    calls = 0

    def __init__(self, symbol):
        self.symbol = symbol

    @property
    def info(self):
        FakeTicker.calls += 1
        return {"shortName": self.symbol, "marketCap": 100}

    def history(self, period="1y", auto_adjust=True):
        return pd.DataFrame({"Close": [1.0, 2.0]},
                            index=pd.date_range("2026-01-01", periods=2, tz="UTC"))


@pytest.fixture
def fake_network(monkeypatch):
    monkeypatch.setattr(yf, "Ticker", FakeTicker)
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda request, *a, **kw: replay._Response(b'{"ok": true}'))
    monkeypatch.setattr(RateLimiter, "wait", lambda self: None)


def fetch_everything():
    ticker = yf.Ticker("MP")
    with urllib.request.urlopen("https://x.test/a?token=abcdefgh") as response:
        body = response.read()
    return ticker.info, ticker.history(period="5d"), body


def test_replay_returns_what_was_recorded_without_the_library(tmp_path, fake_network, monkeypatch):
    with replay.record(tmp_path):
        recorded = fetch_everything()
    assert "abcdefgh" not in (tmp_path / replay.TAPE).read_text(encoding="utf-8")

    def unreachable(*args, **kwargs):
        raise AssertionError("the real library was used during replay")

    monkeypatch.setattr(yf, "Ticker", unreachable)
    monkeypatch.setattr(urllib.request, "urlopen", unreachable)
    with replay.replay(tmp_path):
        replayed = fetch_everything()
    assert replayed[0] == recorded[0] and replayed[2] == recorded[2]
    pd.testing.assert_frame_equal(replayed[1], recorded[1])


def test_a_miss_raises_even_when_the_caller_swallows_it(tmp_path, fake_network):
    with replay.record(tmp_path):
        yf.Ticker("MP").info
    with pytest.raises(replay.ReplayMiss):
        with replay.replay(tmp_path):
            yf.Ticker("MP").info
            try:
                yf.Ticker("OTHER").info
            except Exception:
                pass


def test_extra_and_unused_calls_are_noticed(tmp_path, fake_network):
    with replay.record(tmp_path):
        yf.Ticker("MP").info
    with pytest.raises(replay.ReplayMiss):
        with replay.replay(tmp_path):
            yf.Ticker("MP").info
            yf.Ticker("MP").info
    with pytest.raises(replay.ReplayMiss, match="never used"):
        with replay.replay(tmp_path):
            pass
    with pytest.warns(UserWarning):
        with replay.replay(tmp_path, strict=False):
            pass


def test_replay_blocks_the_network(tmp_path, fake_network):
    with replay.record(tmp_path):
        pass
    with pytest.raises(replay.ReplayMiss):
        with replay.replay(tmp_path):
            socket.socket().connect(("127.0.0.1", 9))


def test_a_capture_with_a_secret_in_it_is_not_written(tmp_path, fake_network, monkeypatch):
    monkeypatch.setenv("FAKE_API_KEY", "supersecret123")
    with pytest.raises(RuntimeError, match="FAKE_API_KEY"):
        with replay.record(tmp_path, {"note": "supersecret123"}):
            pass
    assert not (tmp_path / replay.TAPE).exists()


def test_caches_are_redirected_for_default_arguments(tmp_path, fake_network, monkeypatch):
    real = tmp_path / "real"
    monkeypatch.setattr(market_data, "OHLCV_CACHE", real / "ohlcv")
    monkeypatch.setattr(sec_edgar, "CACHE_DIR", real / "sec")
    with replay.record(tmp_path / "capture"):
        market_data.load_ohlcv("MP", fetcher=lambda s, p: yf.Ticker(s).history(period=p)
                               .rename_axis("date").assign(Open=1.0, High=2.0, Low=0.5, Volume=1))
    assert not real.exists()


@pytest.mark.parametrize("write", [
    lambda p: signal_snapshots.record(object(), path=p / "s.csv"),
    lambda p: signal_snapshots.record_rescores([], path=p / "r.csv"),
    lambda p: snapshot_store.append(pd.DataFrame(), p),
    lambda p: report_archive.save_report(object(), p),
    lambda p: report_archive.write_index(p),
    lambda p: fa_analyst.save_custom_peers("MP", ["X"]),
    lambda p: track_record.write_outputs([], p / "t.csv"),
    lambda p: breadth_history.write_outputs([], {}, p / "b.csv"),
    lambda p: flow_history.write_outputs([], pd.DataFrame(), {}),
    lambda p: implied_move.write_study({}, None, p / "i.csv"),
    lambda p: correlation_html._write("", "n", "b", p, None),
    lambda p: correlation_html.write_index(p),
])
def test_no_history_is_written_during_replay(tmp_path, write):
    with run_mode.replaying():
        with pytest.raises(run_mode.ReplayWriteError):
            write(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name, error", [
    ("get_reddit_credentials", ValueError("Required environment variable 'X' is missing.")),
    ("get_sec_user_agent", FileNotFoundError("Scoring config not found.")),
])
def test_a_failed_credential_read_replays_the_same_error(name, error):
    def real():
        raise error

    recording = replay.Session(recording=True)
    with pytest.raises(type(error)) as live:
        replay._credential(recording, name, real)()
    replay._check_no_secrets(json.dumps(recording.credentials))
    stored = json.loads(json.dumps(recording.credentials))
    replaying = replay.Session(recording=False, credentials=stored)
    with pytest.raises(type(error)) as replayed:
        replay._credential(replaying, name, real)()
    assert str(replayed.value) == str(live.value) == str(error)


def test_an_answer_that_cannot_be_recorded_writes_no_capture(tmp_path):
    directory = tmp_path / "capture"
    with pytest.raises(replay.ReplayMiss, match="cannot record"):
        with replay.record(directory) as session:
            with pytest.raises(replay.ReplayMiss):
                session.call(["odd"], object)
    assert not (directory / replay.TAPE).exists()


def test_a_whole_report_replays_identically(tmp_path, fake_network, monkeypatch):
    """Most legs fail against this thin fake; the failures must replay too."""
    monkeypatch.setattr(yf, "Search", lambda *a, **kw: type("S", (), {"news": []})())
    first = capture.capture("MP", tmp_path, include_peers=False)
    second, text = capture.run_replay(tmp_path)
    assert text == (tmp_path / capture.REPORT).read_text(encoding="utf-8")
    assert (second.verdict, second.score, second.errors) == (first.verdict, first.score,
                                                            first.errors)
