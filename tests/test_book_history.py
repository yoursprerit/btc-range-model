"""Data helpers behind the Target Book page's History tab."""
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for p in (_REPO, _REPO / "app", _REPO / "scripts"):
    sys.path.insert(0, str(p))

import book_history_app as bh  # noqa: E402


def _book(as_of, weights, cash=0.0):
    return {"as_of": as_of, "weights": weights, "cash_weight": cash}


def test_allocation_maps_to_traded_symbols_and_includes_cash():
    a = bh.allocation(_book("2026-10-01", {"BTC": 0.3, "XLE": 0.0, "SATA": 0.3}, 0.4))
    assert a == {"IBIT": 0.3, "SATA": 0.3, "CASH": 0.4}


def test_changes_cover_opens_closes_and_resizes():
    prev = _book("2026-10-01", {"XLE": 0.2, "XOP": 0.1, "SATA": 0.3}, 0.4)
    now = _book("2026-10-02", {"XLE": 0.25, "ERX": 0.05, "SATA": 0.3}, 0.4)
    got = {r["symbol"]: round(r["change"], 4)
           for r in bh.allocation_changes(now, prev)}
    assert got == {"XOP": -0.1, "XLE": 0.05, "ERX": 0.05}


def test_history_frame_is_newest_first_with_cash_last():
    df = bh.history_frame([_book("2026-10-01", {"XLE": 1.0}),
                           _book("2026-10-02", {"SATA": 0.3}, 0.7)])
    assert list(df.index) == ["2026-10-02", "2026-10-01"]
    assert list(df.columns) == ["XLE", "SATA", "CASH"]
    assert df.loc["2026-10-01", "CASH"] == 0.0


def test_weekend_publish_is_not_a_traded_day():
    assert bh.traded_day({"generated_at_utc": "2026-12-26T13:15:00+00:00"}) is False
    assert bh.traded_day({"generated_at_utc": "2026-12-28T13:15:00+00:00"}) is True
    assert bh.traded_day({}) is None
