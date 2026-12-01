"""Every test gets its own empty signal history, never the real one."""

from __future__ import annotations

import pytest

from agents import signal_snapshots, snapshot_store
from common import locking
from portfolio import forward


@pytest.fixture(autouse=True)
def isolated_history(tmp_path, tmp_path_factory, monkeypatch):
    """Once the store is migrated, every recorded run goes to it, whatever path a
    caller passes, so without this a test would add its rows to the track record."""
    monkeypatch.setenv(locking.ENV_PATH,
                       str(tmp_path_factory.mktemp("lock") / "history.lock"))
    monkeypatch.setattr(forward, "PATH", tmp_path / "forward_weights.yaml")
    monkeypatch.setattr(snapshot_store, "STORE_DIR", tmp_path / "snapshot_store")
    monkeypatch.setattr(signal_snapshots, "SNAPSHOT_PATH", tmp_path / "signals.csv")
    monkeypatch.setattr(signal_snapshots, "RESCORED_PATH", tmp_path / "rescored.csv")


@pytest.fixture(autouse=True)
def _no_macro_network(monkeypatch):
    """No test reaches FRED or the ECB through the macro backdrop."""
    from agents import macro

    def offline(*args):
        raise ConnectionError("no network in tests")

    monkeypatch.setattr(macro, "_fetch", offline)
