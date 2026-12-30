"""On-chain feature arithmetic shared by every live CT-model inference path."""
from __future__ import annotations

import pandas as pd


def zscore30(s: pd.Series) -> pd.Series:
    """30-bar rolling z-score that reads a FLAT window as 0, not NaN.

    When blockchain.info stops publishing, the pull carries the last value
    forward. After 30 identical bars the plain z-score is 0/0, the feature
    builders' ``dropna()`` discards the bar, and the BTC signal silently
    freezes while the price data is current (2026-12-29: ``oc_difficulty``
    flat since 11-28 stopped the signal at the 12-27 bar). A value equal to its
    own window mean is zero deviations from it. Warm-up and missing bars stay
    NaN."""
    roll = s.rolling(30)
    z = (s - roll.mean()) / roll.std()
    return z.mask(roll.max() == roll.min(), 0.0)
