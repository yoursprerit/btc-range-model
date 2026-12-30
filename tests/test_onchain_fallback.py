"""The on-chain fetch must degrade, not drop a column (which blocks the BTC bar).

Regression for 2026-12-16: blockchain.info timed out on one metric and was ~8 days
behind on the rest, so ``oc_n_unique_addresses`` vanished, the validator refused
the whole refresh and BTC's signal stayed one bar stale.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

try:                                   # the pull script imports yfinance at top level
    import yfinance  # noqa: F401
except ImportError:                    # only the on-chain helpers are under test
    import types
    sys.modules["yfinance"] = types.ModuleType("yfinance")

_P = Path(__file__).resolve().parent.parent / "scripts" / "pull_backtest_data.py"
_spec = importlib.util.spec_from_file_location("pull_backtest_data", _P)
pull = importlib.util.module_from_spec(_spec)
sys.modules["pull_backtest_data"] = pull
_spec.loader.exec_module(pull)

IDX = pd.date_range("2026-11-01", "2026-12-15", freq="D")
LAST_REAL = pd.Timestamp("2026-12-07")
MAPPED = ("oc_hash_rate", "oc_n_transactions", "oc_market_cap")


def _frames(skip=()):
    """blockchain.info stand-in: every metric ends 12-07, ``skip`` ones failed."""
    out = {}
    for m in pull._ONCHAIN:
        c = pull._oc_col(m)
        if c in skip:
            continue
        i = IDX[IDX <= LAST_REAL]
        out[c] = pd.Series(np.linspace(100, 130, len(i)), index=i, name=c)
    return out


def _df(frames):
    df = pd.DataFrame(index=IDX)
    for c, s in frames.items():
        df[c] = s.reindex(IDX).ffill(limit=7)
    return df


def _prev(frames):
    p = _df(frames)
    for c in p.columns:
        p[c] = p[c].ffill()
    return p.iloc[:-1]            # committed through 12-14


def test_failed_metric_is_restored_not_dropped():
    fr = _frames()
    prev = _prev(fr)
    col = "oc_n_unique_addresses"
    live = {k: v for k, v in fr.items() if k != col}
    df, rep = pull._stale_onchain_tail(_df(live), live, prev, {})
    assert col in df.columns
    assert df[col].notna().all()                      # row 12-15 included
    assert df[col].iloc[-1] == prev[col].iloc[-1]     # carried, not invented
    assert rep[col]["fetched"] is False


def test_carry_beyond_old_ffill_limit_of_7():
    fr = _frames()
    df, rep = pull._stale_onchain_tail(_df(fr), fr, _prev(fr), {})
    assert df.tail(10).notna().to_numpy().all()       # 8 stale days, old limit was 7
    assert rep["oc_hash_rate"]["carried_rows"] == 8
    assert rep["oc_hash_rate"]["last_real"] == "2026-12-07"


def test_carry_is_capped():
    fr = _frames()
    df, _ = pull._stale_onchain_tail(_df(fr), fr, _prev(fr), {}, limit=3)
    assert pd.isna(df["oc_hash_rate"].iloc[-1])        # 8 stale days > 3-day cap


def test_backup_fills_only_after_last_real_and_is_rescaled():
    fr = _frames()
    # the backup runs 1.25x high; the fill must come back on the real level
    level = pd.Series(np.linspace(100, 130, 37), index=IDX[:37])
    level = level.reindex(IDX).ffill()
    backups = {c: level * 1.25 for c in MAPPED}
    df, rep = pull._stale_onchain_tail(_df(fr), fr, _prev(fr), backups)
    for c in MAPPED:
        assert df.loc[LAST_REAL, c] == fr[c].iloc[-1]          # last real untouched
        assert df.loc[IDX[-1], c] == pytest.approx(130)
        assert rep[c]["backup_rows"] == 8
    assert rep["oc_difficulty"]["backup_rows"] == 0            # no backup given


@pytest.mark.parametrize("backup", [
    pd.Series(1e6, index=IDX),                                 # other unit
    pd.Series(np.where(np.arange(len(IDX)) % 2, 80.0, 160.0), index=IDX),  # noise
])
def test_backup_that_disagrees_is_refused(backup):
    fr = _frames()
    df, rep = pull._stale_onchain_tail(_df(fr), fr, _prev(fr),
                                       {"oc_hash_rate": backup})
    assert df["oc_hash_rate"].iloc[-1] == fr["oc_hash_rate"].iloc[-1]
    assert rep["oc_hash_rate"]["backup_rows"] == 0


def test_backup_fill_is_not_capped():
    fr = _frames()
    backup = pd.Series(115.0, index=IDX)
    df, _ = pull._stale_onchain_tail(_df(fr), fr, _prev(fr),
                                     {"oc_hash_rate": backup}, limit=3)
    assert df["oc_hash_rate"].notna().all()


def test_metrics_without_a_backup_are_held_past_the_cap():
    fr = _frames()
    df, _ = pull._stale_onchain_tail(_df(fr), fr, _prev(fr), {}, limit=3)
    for c in pull._HOLD_WITHOUT_BACKUP:
        assert df[c].iloc[-1] == fr[c].iloc[-1]


def test_history_before_last_real_is_never_touched():
    fr = _frames()
    cm = {c: pd.Series(1.0, index=IDX) for c in MAPPED}
    df, _ = pull._stale_onchain_tail(_df(fr), fr, _prev(fr), cm)
    for c in MAPPED:
        pd.testing.assert_series_equal(df[c][:LAST_REAL], fr[c], check_names=False,
                                       check_freq=False)


def test_retry_then_success(monkeypatch):
    calls = {"n": 0}

    class R:
        def raise_for_status(self): pass
        def json(self): return {"values": [{"x": 1_765_000_000, "y": 5.0}]}

    def fake_get(*a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("read timed out")
        return R()

    monkeypatch.setattr(pull.requests, "get", fake_get)
    monkeypatch.setattr(pull.time, "sleep", lambda s: None)
    s = pull._fetch_onchain_metric("hash-rate", pull.time.monotonic() + 60)
    assert calls["n"] == 3 and len(s) == 1


def test_gives_up_after_budget(monkeypatch):
    monkeypatch.setattr(pull.requests, "get",
                        lambda *a, **k: (_ for _ in ()).throw(TimeoutError("x")))
    monkeypatch.setattr(pull.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError):
        pull._fetch_onchain_metric("hash-rate", pull.time.monotonic() + 60)
    with pytest.raises(RuntimeError, match="budget"):
        pull._fetch_onchain_metric("hash-rate", pull.time.monotonic() - 1)
