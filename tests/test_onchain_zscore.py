"""A stalled on-chain feed must not freeze the BTC signal (flat-window z-score)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "app"))

from onchain_features import zscore30  # noqa: E402


def _series(n=90, flat_from=50):
    s = pd.Series(np.log(np.linspace(1.0, 2.0, n)))
    s.iloc[flat_from:] = s.iloc[flat_from]
    return s


def test_flat_window_is_zero_not_nan():
    z = zscore30(_series())
    assert z.iloc[29:].notna().all()
    assert (z.iloc[79:] == 0.0).all()


def test_matches_the_plain_zscore_on_moving_windows():
    s = _series()
    plain = (s - s.rolling(30).mean()) / s.rolling(30).std()
    pd.testing.assert_series_equal(zscore30(s).iloc[:79], plain.iloc[:79])


def test_warmup_and_missing_values_stay_nan():
    s = _series()
    s.iloc[-1] = np.nan
    z = zscore30(s)
    assert z.iloc[:29].isna().all()
    assert np.isnan(z.iloc[-1])


def test_live_inference_paths_use_the_shared_helper():
    for rel in ("app/btc_hourly_app.py", "backtest_trailing_stop.py",
                "backtest_stop_loss_reentry.py"):
        src = (_REPO / rel).read_text()
        assert "zscore30(" in src, rel
        assert 'f"{col}_z30"] = (' not in src, rel
