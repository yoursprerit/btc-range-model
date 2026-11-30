"""Regression: fetch_hourly must keep the primary's newest hourly bars when the
macro series stamp their bars at different minutes (ARTY went stale a day)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

import ticker_core as tc    # noqa: E402
import ticker_config        # noqa: E402
import gldm_core as gc      # noqa: E402


def _bars(stamps, base):
    idx = pd.to_datetime(stamps, format="mixed")
    v = [base + i for i in range(len(idx))]
    return pd.DataFrame({"open": v, "high": v, "low": v, "close": v,
                         "volume": 1.0}, index=idx)


PRIMARY = ["2026-11-24 19:30", "2026-11-24 20:30", "2026-11-25 14:30", "2026-11-25 15:15"]
MACRO = ["2026-11-24 19:57", "2026-11-24 20:56", "2026-11-25 14:57", "2026-11-25 15:15:54"]


def _fake(primary_sym):
    def chart(sym, interval, start=None, range_=None, timeout=30):
        return _bars(PRIMARY if sym == primary_sym else MACRO,
                     100.0 if sym == primary_sym else 1.0)
    return chart


def test_ticker_hourly_keeps_latest_primary_bar(monkeypatch):
    cfg = ticker_config.get_config("ARTY")
    monkeypatch.setattr(tc, "_chart", _fake(cfg.primary_symbol))
    h = tc.fetch_hourly(cfg)
    assert h.index.max() == pd.Timestamp("2026-11-25 15:00")
    assert pd.Timestamp("2026-11-25 14:00") in h.index
    assert h["px_close"].notna().all()


def test_gldm_hourly_keeps_latest_primary_bar(monkeypatch):
    monkeypatch.setattr(gc, "_chart", _fake(gc.PRIMARY_SYMBOL))
    h = gc.fetch_hourly()
    assert h.index.max() == pd.Timestamp("2026-11-25 15:00")
    assert h["gldm_close"].notna().all()


def _snapshot_bars():
    idx = pd.to_datetime(["2026-11-27 18:00", "2026-11-30 14:30", "2026-11-30 14:55:10"], format="mixed")
    return pd.DataFrame({"open": [58.37, 60.32, 61.01], "high": [58.91, 61.05, 61.01],
                         "low": [58.16, 60.05, 61.01], "close": [58.91, 60.965, 61.01],
                         "volume": [119787.0, 77981.0, 0.0]}, index=idx)


def test_zero_volume_snapshot_tick_does_not_replace_real_bar(monkeypatch):
    cfg = ticker_config.get_config("ARTY")
    monkeypatch.setattr(tc, "_chart", lambda *a, **k: _snapshot_bars())
    h = tc.fetch_hourly(cfg)
    row = h.loc["2026-11-30 14:00"]
    assert row["px_volume"] == 77981.0          # not 0
    assert row["px_open"] == 60.32 and row["px_high"] == 61.05 and row["px_low"] == 60.05
    assert row["px_close"] == 61.01             # latest price wins
    feat = tc.build_hourly_features(cfg, h)
    assert feat.index.max() == pd.Timestamp("2026-11-30 14:00")


def test_gldm_zero_volume_snapshot_tick(monkeypatch):
    monkeypatch.setattr(gc, "_chart", lambda *a, **k: _snapshot_bars())
    h = gc.fetch_hourly()
    assert h.loc["2026-11-30 14:00", "gldm_volume"] == 77981.0
