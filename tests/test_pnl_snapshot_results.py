"""The CI-built snapshot also serves the V1/V2 universe results to the app."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

import pnl_snapshot as ps  # noqa: E402

_VIN = dict(btc_sha="a", btc_to="2026-10-12", sleeves_sha="b", n_sleeves=8)


def _snap(**kw):
    return dict(results={"v1": [{"key": "A"}], "v2": [{"key": "B"}]},
                vintage_in=dict(_VIN), built_at="2026-10-12T20:00:00+00:00", **kw)


def test_served_when_vintage_matches(monkeypatch):
    monkeypatch.setattr(ps.ov, "data_vintage", lambda: dict(_VIN))
    hit = ps.get_results(_snap(), "V2")
    assert hit["results"] == [{"key": "B"}]
    assert hit["computed_at"] == pd.Timestamp("2026-10-12T20:00:00+00:00")


def test_rejected_when_data_changed_since_build(monkeypatch):
    monkeypatch.setattr(ps.ov, "data_vintage", lambda: dict(_VIN, sleeves_sha="c"))
    assert ps.get_results(_snap(), "v2") is None


def test_absent_snapshot_unknown_view_or_old_schema(monkeypatch):
    monkeypatch.setattr(ps.ov, "data_vintage", lambda: dict(_VIN))
    assert ps.get_results(None, "v2") is None
    assert ps.get_results(_snap(), "combined") is None      # the app splices v1+v2
    old = dict(vintage_in=dict(_VIN), built_at="2026-10-12T20:00:00+00:00")
    assert ps.get_results(old, "v2") is None                # pre-results snapshot


def _fake_engine(monkeypatch):
    """A universe run that tops up the datasets, as the real engines do."""
    disk = dict(_VIN)

    def _run(version):
        disk.update(sleeves_sha="topped-up")
        return [{"key": f"live-{version}"}]

    monkeypatch.setattr(ps.ov, "data_vintage", lambda: dict(disk))
    monkeypatch.setattr(ps.ov, "run_universe", _run)
    monkeypatch.setattr(ps, "_LIVE", {})
    monkeypatch.setattr(ps, "_TOPPED_UP", {})
    return disk


def test_own_top_up_does_not_reject_the_snapshot(monkeypatch):
    _fake_engine(monkeypatch)
    ps.run_live("v2")
    assert ps.get_results(_snap(), "v2")["results"] == [{"key": "B"}]
    assert ps.get_results(_snap(), "v1") is not None


def test_live_run_reused_until_a_newer_snapshot(monkeypatch):
    _fake_engine(monkeypatch)
    ps.run_live("v2")
    hit = ps.reusable_results(_snap(), "v2")
    assert hit["reused"] and hit["results"] == [{"key": "live-v2"}]
    newer = dict(_snap(), built_at="2999-01-01T00:00:00+00:00")
    assert ps.reusable_results(newer, "v2")["results"] == [{"key": "B"}]


def test_live_run_dropped_when_the_checkout_changes(monkeypatch):
    disk = _fake_engine(monkeypatch)
    ps.run_live("v2")
    disk.update(sleeves_sha="pulled-from-main")
    assert ps.reusable_results(_snap(), "v2") is None
