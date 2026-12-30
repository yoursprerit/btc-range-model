#!/usr/bin/env python3
"""
Pull ALL data used by the CT model for backtesting:
  - BTC-USD OHLCV            (yfinance)
  - 7 macro series           (yfinance: ETH, SPX, NDX, VIX, Gold, DXY, TNX)
  - 11 on-chain metrics      (blockchain.info)
  - Coinbase BTC premium     (Coinbase Exchange API)
  - MSTR OHLCV               (yfinance)
  - MSTU OHLCV               (yfinance, post-inception Sep 18 2024)
  - MSTU synthetic prices    (OLS on MSTR log-returns)
  - ETH-USD OHLCV            (Binance, 12:00-UTC bars — the spot-ETH sleeve
                              traded off the BTC CT signal; executed as ETHA)

Saves versioned CSVs to data/backtest/ and updates manifest.json.

Run manually to refresh the dataset:
    python scripts/pull_backtest_data.py

The UI reads manifest.json to display the dataset version badge and uses
raw_features_daily.csv to build CT model predictions without live API calls.
"""

import hashlib, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

REPO_ROOT  = Path(__file__).resolve().parent.parent
DATA_DIR   = REPO_ROOT / "data" / "backtest"
INCEPTION  = pd.Timestamp("2024-09-18")   # MSTU first trading day
FETCH_FROM = "2023-11-01"                 # 200+ days before earliest backtest start

_MACRO_SYMS = {
    "eth": "ETH-USD", "spx": "^GSPC", "ndx": "^IXIC",
    "vix": "^VIX",   "gold": "GC=F",  "dxy": "DX-Y.NYB", "tnx": "^TNX",
}
_ONCHAIN = [
    "hash-rate", "difficulty", "n-transactions", "miners-revenue",
    "n-unique-addresses", "transaction-fees-usd", "mempool-size",
    "estimated-transaction-volume-usd", "market-cap",
    "avg-block-size", "cost-per-transaction",
]
_CB_URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"

# Binance public hosts for hourly klines, in the order they are tried.
# `api.binance.com` returns HTTP 451 from US-hosted infrastructure (GitHub
# Actions, Streamlit Community Cloud), so it comes last.  These hosts do NOT
# serve the same klines: `api.binance.us` is a separate venue with its own
# (far thinner) order book, while `data-api.binance.vision` mirrors
# Binance.com.  The FIRST host that answers owns the whole series — the
# committed vintage's volume history is on that venue's scale and the vintage
# freeze pins it, so a mid-series host swap would splice two scales into one
# column.  Only gaps are borrowed from another host, rescaled (see
# `_heal_hourly_gaps`); changing the primary venue outright is a deliberate
# re-baseline (PULL_UNFROZEN=1, see DATA_CONSISTENCY.md).
_BINANCE_HOSTS = ("https://api.binance.us", "https://data-api.binance.vision",
                  "https://api.binance.com")
ANCHOR_HOUR_UTC = 12  # 7am CDT / 6am CST — the daily model's bar boundary

# ─── helpers ────────────────────────────────────────────────────────────────

_HOUR_MS = 3_600_000
_DAY_MS  = 86_400_000

# ── hourly-gap healing ──────────────────────────────────────────────────────
# The hosts above are NOT interchangeable. `api.binance.us` is a SEPARATE venue
# carrying ~0.3% of Binance.com's BTC volume, and it periodically serves no
# hourly kline at all for a run of hours — observed 2026-08-31: 04:00–12:00 UTC
# absent from its 1h *and* 1m series while the .com mirror had every one of
# them.  A 12:00-UTC daily bar is only emitted when all 24 of its hours are
# present, so one such hole silently DROPS an otherwise-complete daily bar: the
# committed dataset stops a bar short, the BTC/MSTR/MSTU/ETH sleeve freezes on
# the previous bar, the publisher's freshness audit flags BTC stale and the
# day's target book is withheld (exactly what happened on 2026-08-31 — the
# 08-30 bar was missing 8 of its 24 hours).
#
# Healing rule: for a bar whose 24-hour window has already CLOSED but whose
# hours are incomplete, take the missing hours from the next host that has
# them, with the donor's volume rescaled onto the primary venue's own scale
# (calibrated on the hours both hosts serve).  Closes agree across venues to
# ~0.01%, so prices splice cleanly; raw volumes do NOT (a ~300x step), and the
# model's volume features (`vol_chg_1` = log-diff, `vol_z_20`, `vol_ma_ratio`)
# would read an unscaled venue switch as a volume shock lasting the whole
# 20-bar window.  A donor whose prices disagree, or whose volume scale cannot
# be calibrated, is REFUSED — the bar is then dropped exactly as before and the
# audit correctly reports BTC stale rather than the dataset carrying a splice.
HEAL_LOOKBACK_DAYS      = 5     # the freeze-refreshable tail only (see FREEZE_TAIL)
HEAL_MIN_PRIMARY_HOURS  = 12    # patch a hole in a bar the venue traded; never import a whole bar
HEAL_MIN_OVERLAP        = 48    # hours both hosts must share to calibrate the volume scale
HEAL_MAX_PX_DIVERGENCE  = 0.01  # 1% median |close ratio − 1| tolerated between venues


def _klines_page(host: str, symbol: str, start_ms: int, limit: int = 1000,
                 timeout: int = 30):
    """One page of hourly klines from ONE host, or ``None`` if it does not
    answer 200 with a JSON list."""
    try:
        r = requests.get(host + "/api/v3/klines",
                         params=dict(symbol=symbol, interval="1h",
                                     startTime=start_ms, limit=limit),
                         timeout=timeout)
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list):
                return data
    except Exception:
        return None
    return None


def _hourly_from_host(host: str, symbol: str, start_ms: int,
                      end_ms: int) -> dict[int, tuple]:
    """Every hourly kline in ``[start_ms, end_ms)`` from ONE host, keyed by open
    time in ms → ``(open, high, low, close, volume)``.

    One host serves the WHOLE series: paging across hosts on the first error
    (as this did before) spliced two venues' volume scales into one column
    without any trace in the data."""
    out: dict[int, tuple] = {}
    cursor = start_ms
    while cursor < end_ms:
        batch = _klines_page(host, symbol, cursor)
        if not batch or not isinstance(batch[-1], (list, tuple)):
            break
        for k in batch:
            t = int(k[0])
            if start_ms <= t < end_ms:
                out[t] = tuple(float(k[i]) for i in (1, 2, 3, 4, 5))
        cursor = int(batch[-1][0]) + _HOUR_MS
        time.sleep(0.05)
    return out


def _bar_start_ms(t_ms: int) -> int:
    """The 12:00-UTC bar (its START date, midnight-aligned ms) that an hourly
    open time belongs to.  Bar D spans ``[D 12:00 UTC, D+1 12:00 UTC)``."""
    return ((t_ms - ANCHOR_HOUR_UTC * _HOUR_MS) // _DAY_MS) * _DAY_MS


def _bar_hours(bar_ms: int) -> list[int]:
    """The 24 hourly open times a bar is made of."""
    return [bar_ms + (ANCHOR_HOUR_UTC + i) * _HOUR_MS for i in range(24)]


def _missing_hours(hours: dict[int, tuple], now_ms: int,
                   lookback_days: int = HEAL_LOOKBACK_DAYS) -> list[int]:
    """Open times absent from RECENT bars whose 24-hour window has already
    closed — exactly the hours whose absence drops a completed bar.

    Bars still in progress are skipped (they are *meant* to be incomplete), and
    so are bars older than ``lookback_days``: those rows are pinned history
    under the vintage freeze, so inserting one now would restate a committed
    vintage.  A bar the primary venue barely traded (< ``HEAL_MIN_PRIMARY_HOURS``
    hours) is skipped too — healing patches a hole in a bar the venue has,
    it does not import a whole bar from somewhere else."""
    newest_closed = ((now_ms - (ANCHOR_HOUR_UTC + 24) * _HOUR_MS) // _DAY_MS) * _DAY_MS
    missing: list[int] = []
    for i in range(lookback_days + 1):
        bar = newest_closed - i * _DAY_MS
        want = _bar_hours(bar)
        have = [t for t in want if t in hours]
        if len(have) == 24 or len(have) < HEAL_MIN_PRIMARY_HOURS:
            continue
        missing += [t for t in want if t not in hours]
    return sorted(missing)


def _volume_scale(primary: dict[int, tuple], donor: dict[int, tuple],
                  since_ms: int) -> float | None:
    """The factor that puts a donor's klines on the primary venue's volume
    scale: the median ``primary/donor`` volume ratio over the hours both serve.

    ``None`` — refuse the donor — when the two disagree on PRICE (a different
    symbol or a broken feed, not merely a thinner venue) or when too few hours
    overlap to calibrate."""
    common = [t for t in donor if t in primary and t >= since_ms]
    px = [primary[t][3] / donor[t][3] for t in common if donor[t][3] > 0]
    vol = [primary[t][4] / donor[t][4] for t in common
           if donor[t][4] > 0 and primary[t][4] > 0]
    if len(px) < HEAL_MIN_OVERLAP or len(vol) < HEAL_MIN_OVERLAP:
        return None
    if abs(float(np.median(px)) - 1.0) > HEAL_MAX_PX_DIVERGENCE:
        return None
    k = float(np.median(vol))
    return k if np.isfinite(k) and k > 0 else None


def _heal_hourly_gaps(hours: dict[int, tuple], symbol: str, primary_host: str,
                      now_ms: int) -> dict[int, tuple]:
    """Fill the hours a completed bar is missing from the next host that has
    them (see the healing rule above).  Returns ``hours``, mutated in place;
    a no-op when nothing is missing or no donor qualifies."""
    missing = _missing_hours(hours, now_ms)
    if not missing:
        return hours
    print(f"  [gap] {symbol}: {len(missing)} hour(s) missing from completed "
          f"12:00-UTC bar(s) on {primary_host} — trying the other hosts")
    since = min(missing) - 30 * _DAY_MS
    for host in _BINANCE_HOSTS:
        if host == primary_host:
            continue
        donor = _hourly_from_host(host, symbol, since, now_ms)
        if not donor:
            continue
        k = _volume_scale(hours, donor, since)
        if k is None:
            print(f"  [gap] {symbol}: {host} REFUSED — prices disagree or the "
                  f"volume scale could not be calibrated")
            continue
        filled = 0
        for t in missing:
            if t in donor and t not in hours:
                o, h, l_, c, v = donor[t]
                hours[t] = (o, h, l_, c, v * k)
                filled += 1
        print(f"  [gap] {symbol}: {filled}/{len(missing)} hour(s) filled from "
              f"{host} (volume rescaled x{k:.6g} onto {primary_host}'s scale)")
        missing = _missing_hours(hours, now_ms)
        if not missing:
            return hours
    print(f"  [gap] {symbol}: {len(missing)} hour(s) still missing — the "
          f"affected completed bar(s) stay dropped (the freshness audit will "
          f"flag the sleeve stale rather than publish a spliced bar)")
    return hours


def fetch_12utc(start_iso: str, symbol: str = "BTCUSDT") -> pd.DataFrame:
    """Daily OHLCV anchored at 12:00 UTC (7am CT), rebucketed from Binance
    hourly klines — the SAME bar boundary as the live app (_rebucket_12utc) and
    the daily H/L model. Replaces yfinance's midnight-UTC daily bars so the
    versioned dataset is consistent with the Live and Historical views.

    Used for BTC (the signal asset) and ETH (the spot-ETH sleeve): trading the
    ETH sleeve off a 12:00-UTC bar means its fill happens at the very moment the
    BTC signal bar closes — a genuine same-bar fill, which a US-hours ETF price
    could only approximate.

    The whole hourly series comes from ONE host — the first that answers — with
    only the gaps in already-closed bars healed from another (see
    ``_heal_hourly_gaps``), so a bar is never half one venue's volume scale and
    half another's.  A bar whose 24 hours are still not complete after healing
    is dropped, exactly as before.

    Volume is the summed Binance base-asset volume; every volume feature
    downstream (log-diff, z-score, MA ratio) is scale-invariant.
    """
    start_ms = int(pd.Timestamp(start_iso, tz="UTC").timestamp() * 1000)
    now_ms   = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    hours, primary_host = {}, None
    for host in _BINANCE_HOSTS:
        got = _hourly_from_host(host, symbol, start_ms, now_ms)
        if got:
            hours, primary_host = got, host
            break
    if not hours:
        raise RuntimeError(f"Binance hourly klines unavailable for {symbol} (all hosts failed)")
    hours = _heal_hourly_gaps(hours, symbol, primary_host, now_ms)
    h = pd.DataFrame.from_dict(hours, orient="index",
                               columns=["open", "high", "low", "close", "volume"])
    h.index = pd.to_datetime(pd.Index(h.index), unit="ms", utc=True).tz_convert(None)
    h = h.sort_index()
    # Rebucket into 24h bars starting at ANCHOR_HOUR_UTC (identical to the app).
    h["bucket"] = (h.index - pd.Timedelta(hours=ANCHOR_HOUR_UTC)).normalize()
    g = h.groupby("bucket").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), n_hours=("close", "size"))
    g = g[g["n_hours"] == 24].drop(columns="n_hours")
    g.index.name = "Date"
    return g


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    df.index.name = "Date"          # so mstr_daily.csv etc. keep a 'Date' header
    return df


_YH_HOSTS = ("https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com")
_YH_UA = {"User-Agent": "Mozilla/5.0"}


def _yf_requests(ticker: str, start: str) -> pd.DataFrame:
    """Daily OHLCV from Yahoo's chart API via plain ``requests``, auto-adjusted
    for splits/dividends (matching ``yfinance`` ``auto_adjust=True``).  The
    yfinance client's own HTTP stack fails behind the agent proxy, whereas this
    is the same request path the live app already uses successfully."""
    p1 = int(pd.Timestamp(start).timestamp())
    p2 = int(pd.Timestamp.now(tz="UTC").timestamp())
    params = {"interval": "1d", "period1": p1, "period2": p2, "events": "div,splits"}
    for host in _YH_HOSTS:
        try:
            r = requests.get(f"{host}/v8/finance/chart/{ticker}",
                             params=params, headers=_YH_UA, timeout=30)
            if r.status_code != 200:
                continue
            res = r.json()["chart"]["result"][0]
            ts = res.get("timestamp")
            if not ts:
                continue
            q = res["indicators"]["quote"][0]
            close = np.array(q.get("close"), dtype=float)
            df = pd.DataFrame({
                "Open":  np.array(q.get("open"),   dtype=float),
                "High":  np.array(q.get("high"),   dtype=float),
                "Low":   np.array(q.get("low"),    dtype=float),
                "Close": close,
                "Volume": np.array(q.get("volume"), dtype=float),
            }, index=pd.to_datetime(ts, unit="s"))
            # auto-adjust OHLC by the adjusted-close ratio (splits + dividends),
            # so e.g. MSTR's 2024 split matches the yfinance-built history.
            adj = (res.get("indicators", {}).get("adjclose", [{}]) or [{}])[0].get("adjclose")
            if adj is not None:
                adjc = np.array(adj, dtype=float)
                ratio = np.where(close > 0, adjc / close, 1.0)
                for c in ("Open", "High", "Low", "Close"):
                    df[c] = df[c].values * ratio
            df = _norm(df)
            df = df[~df.index.duplicated(keep="last")].sort_index().dropna(subset=["Close"])
            if not df.empty:
                return df
        except Exception as exc:
            print(f"  [yf-requests {ticker}] {exc}")
    return pd.DataFrame()


def _yf(ticker: str, start: str, retries: int = 3) -> pd.DataFrame:
    # Prefer the proxy-friendly requests path; fall back to the yfinance client.
    df = _yf_requests(ticker, start)
    if not df.empty:
        return df
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(ticker, start=start, progress=False, auto_adjust=True)
            df = _norm(df)
            if not df.empty:
                return df
        except Exception as exc:
            print(f"  [yf attempt {attempt}] {ticker}: {exc}")
            if attempt < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download {ticker} after {retries} attempts")


def _checksum(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv().encode()).hexdigest()[:16]


# ─── on-chain fetch hardening ───────────────────────────────────────────────
# blockchain.info is the only source of the 11 ``oc_*`` features and it is both
# flaky (reads time out from GitHub runners) and, at times, days behind (its
# ``sampled`` grids ended 2026-12-08 on 2026-12-16).  A single failed metric used
# to drop its column and make the validator reject the WHOLE refresh — which
# also blocked the BTC price bar, so the daily publish audit flagged BTC STALE
# although the price feed was fine.  Three layers, in order:
#   1. every call is retried with backoff inside a hard time budget;
#   2. what still cannot be fetched is restored from the committed vintage and
#      carried forward (``ONCHAIN_CARRY_LIMIT`` days) rather than dropped;
#   3. the carried tail is replaced by real values from a BACKUP source (Coin
#      Metrics' keyless community tier, or mempool.space), rescaled to
#      blockchain.info's level.
# The vintage freeze still pins history, so none of this can restate the past.
ONCHAIN_ATTEMPTS = 3
ONCHAIN_DEADLINE_S = 240            # whole on-chain phase, so 11 metrics x retries
                                    # can never eat the workflow's 20-minute budget
ONCHAIN_CARRY_LIMIT = 30            # max days a last-known value is carried
_CM_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
_MEMPOOL_URL = "https://mempool.space/api/v1/mining/"
_CM_METRICS = ("HashRate", "TxCnt", "CapMrktCurUSD", "AdrActCnt", "FeeTotNtv",
               "IssTotUSD", "PriceUSD")
# A backup is used only if, over the last real days, its ratio to blockchain.info
# is stable and not far from 1 (a different unit or quantity fails one of these).
# The median ratio is then applied, so no level step enters the features.  On
# 180 days to 2026-12-08 the std of the log ratio was 0.01-0.13 for every backup
# wired here; the rejected candidates for transaction volume ran 0.32 or more
# and for mempool size 1.55.
_BACKUP_CALIB_DAYS = 90
_BACKUP_MIN_OVERLAP = 14
_BACKUP_MAX_RATIO_SD = 0.15
_BACKUP_MAX_REL_GAP = 0.30
# No free source matches these.  Past the carry limit the last value is HELD, so
# their features read "no change" instead of blanking every new bar.
_HOLD_WITHOUT_BACKUP = frozenset({"oc_mempool_size",
                                  "oc_estimated_transaction_volume_usd"})


def _oc_col(metric: str) -> str:
    return f"oc_{metric.replace('-', '_')}"


def _fetch_onchain_metric(metric: str, deadline: float) -> pd.Series:
    """One blockchain.info chart as a daily Series, retried with backoff.
    Raises after ``ONCHAIN_ATTEMPTS`` failures or once ``deadline`` has passed."""
    col, last = _oc_col(metric), None
    for attempt in range(1, ONCHAIN_ATTEMPTS + 1):
        if time.monotonic() > deadline:
            raise RuntimeError("on-chain time budget exhausted")
        try:
            r = requests.get(
                f"https://api.blockchain.info/charts/{metric}",
                params={"timespan": "3years", "format": "json", "sampled": "true"},
                timeout=(8, 20),
            )
            r.raise_for_status()
            vals = r.json().get("values", [])
            if not vals:
                raise ValueError("empty series")
            s = pd.Series(
                {pd.Timestamp(v["x"], unit="s").normalize(): v["y"] for v in vals},
                name=col, dtype=float,
            )
            s = s[~s.index.duplicated(keep="last")].sort_index()
            s.index = pd.DatetimeIndex(s.index).tz_localize(None)
            return s
        except Exception as exc:
            last = exc
            if attempt < ONCHAIN_ATTEMPTS:
                time.sleep(2 * attempt)
    raise RuntimeError(f"{ONCHAIN_ATTEMPTS} attempts failed: {last}")


def _get_json(url: str, params: dict | None = None):
    """Two attempts, then raise."""
    for attempt in (1, 2):
        try:
            r = requests.get(url, params=params, timeout=(8, 25))
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            if attempt == 2:
                raise
            print(f"  [WARN] {url}: {exc}")
            time.sleep(2)


def _today_utc() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc).date())


def _fetch_coinmetrics(start: str) -> dict:
    """``{oc_col: daily Series}`` from Coin Metrics' community API (complete
    UTC days only).  Best-effort: ``{}`` on any failure."""
    try:
        data = _get_json(_CM_URL, {
            "assets": "btc", "metrics": ",".join(_CM_METRICS),
            "frequency": "1d", "start_time": start, "page_size": 10000,
        }).get("data", [])
        if not data:
            raise ValueError("empty response")
        cm = pd.DataFrame(data)
        cm.index = pd.to_datetime(cm["time"]).dt.tz_localize(None).dt.normalize()
        cm = cm[cm.index < _today_utc()]                # drop an in-progress day
        cm = cm.reindex(columns=list(_CM_METRICS)).apply(pd.to_numeric,
                                                         errors="coerce")
    except Exception as exc:
        print(f"  [WARN] Coin Metrics: {exc}")
        return {}
    fees = cm["FeeTotNtv"] * cm["PriceUSD"]
    revenue = cm["IssTotUSD"] + fees
    out = {"oc_hash_rate": cm["HashRate"],
           "oc_n_transactions": cm["TxCnt"],
           "oc_market_cap": cm["CapMrktCurUSD"],
           "oc_n_unique_addresses": cm["AdrActCnt"],
           "oc_transaction_fees_usd": fees,
           "oc_miners_revenue": revenue,
           "oc_cost_per_transaction": revenue / cm["TxCnt"]}
    return {k: v.dropna() for k, v in out.items() if v.notna().any()}


def _fetch_mempool_space() -> dict:
    """``{oc_col: daily Series}`` for difficulty and average block size (MB)
    from mempool.space.  Each is best-effort on its own."""
    out: dict = {}
    today = _today_utc()
    try:                       # rows are [time, height, difficulty, change]
        rows = _get_json(_MEMPOOL_URL + "difficulty-adjustments/1y")
        d = pd.Series({pd.Timestamp(r[0], unit="s").normalize(): float(r[2])
                       for r in rows}).sort_index()
        days = pd.date_range(d.index[0], today - pd.Timedelta(days=1))
        out["oc_difficulty"] = d.reindex(days, method="ffill").dropna()
    except Exception as exc:
        print(f"  [WARN] mempool.space difficulty: {exc}")
    try:
        rows = _get_json(_MEMPOOL_URL + "blocks/sizes-weights/1y")["sizes"]
        d = pd.DataFrame(rows)
        day = pd.to_datetime(d["timestamp"], unit="s").dt.normalize()
        d = d.groupby(day)["avgSize"].mean() / 1e6
        out["oc_avg_block_size"] = d[d.index < today]
    except Exception as exc:
        print(f"  [WARN] mempool.space block size: {exc}")
    return out


def _fetch_onchain_backups(start: str) -> dict:
    return {**_fetch_coinmetrics(start), **_fetch_mempool_space()}


def _calibrate(s: pd.Series, backup: pd.Series,
               last_real: pd.Timestamp) -> float | None:
    """Ratio that puts ``backup`` on ``s``'s level, or ``None`` if the two do
    not agree well enough over the last real days."""
    both = pd.concat([s.loc[:last_real], backup], axis=1, keys=["a", "b"]).dropna()
    both = both[(both > 0).all(axis=1)]
    both = both[both.index > last_real - pd.Timedelta(days=_BACKUP_CALIB_DAYS)]
    if len(both) < _BACKUP_MIN_OVERLAP:
        return None
    log_ratio = np.log(both["a"] / both["b"])
    ratio = float(np.exp(log_ratio.median()))
    if (log_ratio.std() > _BACKUP_MAX_RATIO_SD
            or abs(ratio - 1.0) > _BACKUP_MAX_REL_GAP):
        return None
    return ratio


def _stale_onchain_tail(df: pd.DataFrame, onchain_frames: dict,
                        prev: pd.DataFrame | None, backups: dict,
                        limit: int = ONCHAIN_CARRY_LIMIT):
    """Complete every ``oc_*`` column of ``df`` and report what was not fresh.

    Per metric: restore cells the pull lacks from the committed vintage ``prev``
    (this is what stops a failed metric dropping its whole column), carry the
    last known value forward up to ``limit`` days, then overwrite the carried
    cells with the metric's backup series when it passes ``_calibrate``.  Only
    cells AFTER the last real upstream point are ever touched.  Metrics in
    ``_HOLD_WITHOUT_BACKUP`` are not capped.  Returns ``(df, report)``."""
    df = df.copy()
    report: dict = {}
    for m in _ONCHAIN:
        col = _oc_col(m)
        fresh = onchain_frames.get(col)
        s = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
        if prev is not None and col in prev.columns:
            s = s.fillna(prev[col].reindex(df.index))
        s = s.ffill(limit=limit)
        if fresh is not None and len(fresh):
            last_real = pd.Timestamp(fresh.index.max()).normalize()
        else:                          # metric failed outright: start of the flat tail
            chg = s.ne(s.shift()) & s.notna()
            last_real = chg[chg].index.max() if chg.any() else None
        n_backup, backup_idx = 0, s.index[:0]
        c = backups.get(col)
        if c is not None and len(c) and last_real is not None:
            ratio = _calibrate(s, c, last_real)
            if ratio is None:
                print(f"  [WARN] backup {col}: does not agree with the last "
                      f"real values — not used")
            else:
                tail = s.index[s.index > last_real].intersection(c.dropna().index)
                s.loc[tail] = c.loc[tail].to_numpy() * ratio
                n_backup, backup_idx = len(tail), tail
        if last_real is not None:
            # The cap counts from the last REAL upstream point, not from the last
            # committed row (which may itself be a carried value), so a long
            # outage cannot be laundered into "fresh" by repeated refreshes.
            over = (s.index > last_real + pd.Timedelta(days=limit)) & \
                ~s.index.isin(backup_idx)
            if col in _HOLD_WITHOUT_BACKUP:
                s = s.ffill()
            else:
                s[over] = np.nan
        df[col] = s
        n_carried = (int(((s.index > last_real) & s.notna()).sum()) - n_backup
                     if last_real is not None else 0)
        if n_carried > 0 or n_backup > 0:
            report[col] = dict(
                last_real=str(last_real.date()) if last_real is not None else None,
                carried_rows=max(n_carried, 0), backup_rows=n_backup,
                fetched=fresh is not None)
    return df, report


# ─── vintage freeze ──────────────────────────────────────────────────────────
# Historical bars are PINNED: once a row has been committed, later pulls keep
# its values verbatim and may only (a) revise the newest FREEZE_TAIL rows (the
# legitimate correction window for late prints / ffill catch-ups) and
# (b) append genuinely new rows.  Without this, restate-prone sources rewrote
# the entire history on every pull — blockchain.info's `sampled=true` grid is
# anchored to *now*, so oc_mempool_size / oc_market_cap changed on ALL ~1,005
# rows daily (observed 2026-08-03: median 15.5% / 0.7% restatements), flipping
# historical CT gate decisions and swinging the Overall headline backtest by
# hundreds of points between vintages (the "+950% vs +1205%" incident).
#
# NOT applied to the yfinance-adjusted equity CSVs (MSTR / MSTU actual): a
# split legitimately rescales their whole history, which a freeze would
# corrupt.  Those are guarded by a scale-invariant returns-agreement check in
# scripts/validate_refreshed_data.py instead.
#
# Set PULL_UNFROZEN=1 for a deliberate full re-baseline (documented in
# DATA_CONSISTENCY.md) — the validator will reject the restatement unless it
# is bypassed too, so a re-baseline is always an explicit two-step decision.
FREEZE_TAIL = 5


def _freeze_enabled() -> bool:
    return os.environ.get("PULL_UNFROZEN", "").strip().lower() not in (
        "1", "true", "yes", "on")


def _split_factor(prev: pd.Series, fresh: pd.Series,
                  eps: float = 1e-6, flatness: float = 1e-5) -> float | None:
    """The constant that rescales a pinned series onto a fresh pull's scale, or
    ``None`` when the two are not related by one.

    A corporate action rescales EVERY price at once, so ``fresh/pinned`` is a
    flat line across the whole shared history.  Genuine data drift is not flat.
    Requiring that flatness is what separates "MSTU reverse-split 9.9:1" from
    "these rows are simply wrong", so a corrupted pull can never be waved
    through as a split."""
    both = prev.dropna().index.intersection(fresh.dropna().index)
    if len(both) < 100:
        return None
    ratio = (fresh.loc[both] / prev.loc[both]).replace(
        [np.inf, -np.inf], np.nan).dropna()
    if len(ratio) < 100:
        return None
    k = float(np.median(ratio))
    if not np.isfinite(k) or k <= 0 or abs(k - 1.0) < eps:
        return None
    if float(((ratio - k).abs() / k).max()) > flatness:
        return None                            # not a clean global rescale
    return k


def _freeze_history(name: str, new_df: pd.DataFrame, csv_path: Path,
                    tail: int = FREEZE_TAIL,
                    split_safe: bool = False) -> pd.DataFrame:
    """Merge a fresh pull onto the pinned on-disk vintage: committed rows older
    than the last ``tail`` keep their pinned values; the tail and new rows take
    the fresh values; rows the fresh pull lost entirely are restored.

    ``split_safe`` matters for any frozen file carrying SPLIT-ADJUSTED prices.
    Pinning raw values assumes the past never legitimately changes — false
    across a corporate action, where the provider restates every historical
    price onto the new scale.  Pinning then holds the OLD scale while newly
    appended rows arrive on the NEW one, splicing two scales into one column
    and fabricating a gap-sized "return" at the join.  That is exactly how
    mstu_synthetic_daily.csv came to show a +917.81% day on 2026-08-24, when
    MSTU really moved +5.71% (see scripts/restate_mstu_synthetic.py).  With
    ``split_safe`` the pinned values are rescaled onto the fresh pull's scale
    before being pinned, so the vintage keeps its RETURNS — what the freeze is
    actually protecting — and the splice cannot happen."""
    if not _freeze_enabled():
        print(f"  [freeze] {name}: DISABLED via PULL_UNFROZEN — full restatement")
        return new_df
    try:
        prev = pd.read_csv(csv_path, index_col=0, parse_dates=True,
                           float_precision="round_trip")
    except Exception:
        return new_df                              # first pull — nothing pinned
    prev = prev[~prev.index.duplicated(keep="last")].sort_index()
    if prev.empty:
        return new_df
    out = new_df.copy()
    frozen_idx = (prev.index[:-tail] if tail else prev.index).intersection(out.index)
    cols = [c for c in prev.columns if c in out.columns]
    if split_safe and len(frozen_idx) and cols:
        for c in cols:
            k = _split_factor(prev[c], new_df[c])
            if k is not None:
                prev[c] = prev[c] * k
                print(f"  [freeze] {name}: '{c}' pinned vintage rescaled "
                      f"x{k:.9f} — corporate action; returns preserved")
    if len(frozen_idx) and cols:
        out.loc[frozen_idx, cols] = prev.loc[frozen_idx, cols].to_numpy()
    lost = prev.index.difference(out.index)
    if len(lost):
        out = pd.concat([out, prev.loc[lost, cols]]).sort_index()
    n_new = len(out.index.difference(prev.index))
    print(f"  [freeze] {name}: {len(frozen_idx)} historical rows pinned, "
          f"{min(tail, len(prev))} tail rows refreshable, {n_new} appended"
          + (f", {len(lost)} lost rows restored" if len(lost) else ""))
    return out


# ─── quality checks ─────────────────────────────────────────────────────────

def validate(name: str, df: pd.DataFrame, close_col: str = "close",
             min_rows: int = 50) -> bool:
    issues = []
    if len(df) < min_rows:
        issues.append(f"only {len(df)} rows (expected ≥ {min_rows})")
    if close_col not in df.columns:
        issues.append(f"missing column '{close_col}'")
        print(f"  [QC FAIL] {name}: {'; '.join(issues)}")
        return False
    prices = df[close_col].dropna()
    if len(prices) < min_rows:
        issues.append(f"only {len(prices)} non-NaN prices")
    if (prices <= 0).any():
        issues.append(f"{(prices<=0).sum()} non-positive price(s)")
    trading = prices.loc[prices.index.dayofweek < 5]
    flat = (trading.diff().abs() < 1e-8).rolling(7).sum()
    if (flat >= 7).any():
        issues.append("suspicious flat run >7 trading days")
    log_r = np.log(prices / prices.shift(1)).dropna()
    if (log_r.abs() > np.log(1.8)).any():
        issues.append(f"{(log_r.abs()>np.log(1.8)).sum()} move(s) >80% in one day")
    today = pd.Timestamp.today().normalize()
    if (today - df.index[-1]).days > 5:
        issues.append(f"stale — last row {df.index[-1].date()} ({(today-df.index[-1]).days}d ago)")
    if issues:
        print(f"  [QC WARN] {name}: {'; '.join(issues)}")
        return False
    print(f"  [QC OK ] {name}: {len(df)} rows  {df.index[0].date()} → {df.index[-1].date()}")
    return True


def validate_raw(name: str, df: pd.DataFrame, min_rows: int = 100) -> bool:
    """Validate a raw features dataframe (multi-column, partial NaN OK)."""
    if len(df) < min_rows:
        print(f"  [QC WARN] {name}: only {len(df)} rows")
        return False
    non_null_pct = (1 - df.isnull().mean()).mean() * 100
    today = pd.Timestamp.today().normalize()
    stale = (today - df.index[-1]).days > 5
    if stale:
        print(f"  [QC WARN] {name}: stale — last row {df.index[-1].date()}")
        return False
    print(f"  [QC OK ] {name}: {len(df)} rows  {df.index[0].date()} → {df.index[-1].date()}  "
          f"avg non-null {non_null_pct:.0f}%  ({len(df.columns)} cols)")
    return True


# ─── MSTU OLS synthesis ─────────────────────────────────────────────────────

def synthesise_mstu(mstr_df: pd.DataFrame, mstu_actual: pd.DataFrame) -> pd.Series:
    common = mstr_df.index.intersection(mstu_actual.index)
    common = common[common >= INCEPTION]
    beta, alpha = 2.0, -0.0002
    if len(common) >= 10:
        ml = np.log(mstr_df.loc[common, "close"] /
                    mstr_df.loc[common, "close"].shift(1)).dropna()
        sl = np.log(mstu_actual.loc[common, "close"] /
                    mstu_actual.loc[common, "close"].shift(1)).dropna()
        al = ml.index.intersection(sl.index)
        x, y = ml.loc[al].values, sl.loc[al].values
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() >= 10:
            c = np.polyfit(x[mask], y[mask], 1)
            beta, alpha = float(c[0]), float(c[1])
            print(f"  OLS  β={beta:.4f}  α={alpha:.6f}  (n={mask.sum()} bars)")
    pre_idx = mstr_df.index[mstr_df.index < INCEPTION]
    mstr_pre = mstr_df.loc[pre_idx, "close"]
    lr_pre = np.log(mstr_pre / mstr_pre.shift(1)).fillna(0.0).values
    syn_lr = beta * lr_pre + alpha
    anchor = float(mstu_actual.loc[mstu_actual.index >= INCEPTION, "close"].iloc[0])
    cum = np.cumsum(syn_lr)
    syn_px = anchor * np.exp(cum - cum[-1])
    combined = pd.concat([
        pd.Series(syn_px, index=pre_idx, name="close"),
        mstu_actual["close"].copy().rename("close"),
    ]).sort_index()
    return combined[~combined.index.duplicated(keep="last")]


# ─── main ───────────────────────────────────────────────────────────────────

def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pull_ts   = datetime.now(timezone.utc)
    pull_date = pull_ts.strftime("%Y-%m-%d")
    print(f"=== pull_backtest_data.py  ({pull_date} UTC) ===\n")

    fetch_end = (pd.Timestamp.today() + pd.Timedelta(days=3)).strftime("%Y-%m-%d")

    # ── 1. BTC-USD OHLCV (12:00-UTC bars from Binance hourly) ─────────────────
    print("Downloading BTC-USD (Binance hourly → 12:00-UTC daily bars) …")
    btc = fetch_12utc(FETCH_FROM)[["open","high","low","close","volume"]].ffill()

    # ── 2. Macro series ───────────────────────────────────────────────────────
    print("Downloading macro series …")
    macro_frames: dict = {}
    for nm, sym in _MACRO_SYMS.items():
        try:
            d = _yf(sym, FETCH_FROM)
            macro_frames[f"{nm}_close"] = d["Close"]
            print(f"  {sym:12s}: {len(d)} rows")
        except Exception as exc:
            print(f"  [WARN] {sym}: {exc}")

    # ── 3. On-chain (blockchain.info, retried; see _stale_onchain_tail) ───────
    print("Downloading on-chain metrics …")
    onchain_frames: dict = {}
    ok_count = 0
    oc_deadline = time.monotonic() + ONCHAIN_DEADLINE_S
    for m in _ONCHAIN:
        try:
            onchain_frames[_oc_col(m)] = _fetch_onchain_metric(m, oc_deadline)
            ok_count += 1
        except Exception as exc:
            print(f"  [WARN] {m}: {exc}")
    print(f"  On-chain: {ok_count}/{len(_ONCHAIN)} OK")

    # ── 4. Coinbase premium ───────────────────────────────────────────────────
    print("Downloading Coinbase BTC premium …")
    cb_rows: list = []
    cur = pd.Timestamp(FETCH_FROM)
    end = pd.Timestamp(fetch_end)
    while cur <= end:
        chunk = min(cur + pd.Timedelta(days=299), end)
        try:
            r2 = requests.get(_CB_URL, params={
                "granularity": 86400,
                "start": cur.strftime("%Y-%m-%dT00:00:00Z"),
                "end":   (chunk + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z"),
            }, timeout=30)
            if r2.status_code == 200:
                cb_rows.extend(r2.json())
        except Exception as exc:
            print(f"  [WARN] Coinbase chunk {cur.date()}: {exc}")
        cur = chunk + pd.Timedelta(days=1)
        time.sleep(0.15)
    print(f"  Coinbase candles: {len(cb_rows)} rows received")

    # ── 5. Build merged raw_df ────────────────────────────────────────────────
    print("\nBuilding merged raw_features dataframe …")
    df = btc[["close","high","low","volume"]].copy()
    df.columns = ["btc_close","btc_high","btc_low","btc_volume"]

    for col, s in macro_frames.items():
        df[col] = s.reindex(df.index).ffill(limit=7)

    for col, s in onchain_frames.items():
        df[col] = s.reindex(df.index).ffill(limit=7)

    # Restore / carry / Coin-Metrics-fill whatever blockchain.info did not deliver.
    try:
        _prev_rf = pd.read_csv(DATA_DIR / "raw_features_daily.csv", index_col=0,
                               parse_dates=True, float_precision="round_trip")
        _prev_rf = _prev_rf[~_prev_rf.index.duplicated(keep="last")].sort_index()
    except Exception:
        _prev_rf = None
    _backups = _fetch_onchain_backups(FETCH_FROM) if ok_count < len(_ONCHAIN) or any(
        f.index.max() < df.index.max() - pd.Timedelta(days=2)
        for f in onchain_frames.values()) else {}
    df, onchain_report = _stale_onchain_tail(df, onchain_frames, _prev_rf, _backups)
    for _c, _r in onchain_report.items():
        print(f"::warning::on-chain {_c}: last real upstream value {_r['last_real']}; "
              f"{_r['carried_rows']} row(s) carried forward, "
              f"{_r['backup_rows']} filled from a backup source")

    if cb_rows:
        cb_df = pd.DataFrame(cb_rows, columns=["ts","low","high","open","close","volume"])
        cb_df["date"] = pd.to_datetime(cb_df["ts"], unit="s").dt.normalize()
        cb_df = cb_df.drop_duplicates("date").set_index("date").sort_index()
        cb_df.index = pd.DatetimeIndex(cb_df.index).tz_localize(None)
        cb_close = cb_df["close"].reindex(df.index).astype(float)
        prem = (cb_close - df["btc_close"]) / df["btc_close"] * 100
        df["cb_premium"]     = prem
        df["cb_premium_ma3"] = prem.rolling(3).mean()
        df["cb_premium_z7"]  = (prem - prem.rolling(7).mean()) / prem.rolling(7).std()
    else:
        df["cb_premium"] = df["cb_premium_ma3"] = df["cb_premium_z7"] = 0.0

    # ── 6. MSTR, MSTU, synthetic ──────────────────────────────────────────────
    print("Downloading MSTR …")
    mstr_raw = _yf("MSTR", FETCH_FROM)
    mstr = mstr_raw[["Open","High","Low","Close","Volume"]].rename(columns=str.lower).ffill()

    print("Downloading MSTU …")
    mstu_raw = _yf("MSTU", str(INCEPTION.date()))
    mstu = mstu_raw[["Open","High","Low","Close","Volume"]].rename(columns=str.lower).ffill()

    print("Synthesising MSTU pre-inception (OLS) …")
    mstu_syn = synthesise_mstu(mstr, mstu).to_frame("close")

    # ETH spot on the SAME 12:00-UTC bar boundary as BTC, so the ETH sleeve's
    # fill lands exactly when the BTC signal bar closes.  ETH is the traded
    # *signal* asset; live execution goes through the ETHA ETF (see
    # scripts/ibkr_symbols.py), exactly as the BTC sleeve executes via IBIT.
    print("Downloading ETH-USD (Binance hourly → 12:00-UTC daily bars) …")
    eth = fetch_12utc(FETCH_FROM, symbol="ETHUSDT")[["open","high","low","close","volume"]].ffill()

    # ── 6b. Vintage freeze — pinned history, append-only + tail corrections ──
    # (see _freeze_history; MSTR/MSTU actual stay unfrozen for split safety)
    print("\nApplying vintage freeze:")
    df       = _freeze_history("raw_features",   df,       DATA_DIR / "raw_features_daily.csv")
    btc      = _freeze_history("btc_usd_daily",  btc,      DATA_DIR / "btc_usd_daily.csv")
    eth      = _freeze_history("eth_usd_daily",  eth,      DATA_DIR / "eth_usd_daily.csv")
    # the OLS synthetic is pre-inception history — a re-fit rewrites the past
    # by definition, so it is fully pinned (tail=0) once committed
    # split_safe: this file's post-inception half is MSTU's own split-adjusted
    # closes, so a corporate action legitimately restates it (see _freeze_history)
    mstu_syn = _freeze_history("mstu_synthetic", mstu_syn, DATA_DIR / "mstu_synthetic_daily.csv",
                               tail=0, split_safe=True)

    # ── 7. Quality checks ─────────────────────────────────────────────────────
    print("\nQuality checks:")
    rf_ok   = validate_raw("raw_features", df)
    btc_ok  = validate("BTC-USD",           btc,      min_rows=300)
    mstr_ok = validate("MSTR",              mstr,     min_rows=200)
    mstu_ok = validate("MSTU (actual)",     mstu,     min_rows=50)
    msyn_ok = validate("MSTU (synthetic)",  mstu_syn, min_rows=100)
    eth_ok  = validate("ETH-USD",           eth,      min_rows=300)

    all_ok = all([rf_ok, btc_ok, mstr_ok, mstu_ok, msyn_ok, eth_ok])
    if not all_ok:
        print("\n⚠  One or more QC checks failed — data saved with warnings.")
    else:
        print("\n✅  All QC checks passed.")

    # ── 8. Save CSVs ─────────────────────────────────────────────────────────
    print(f"\nSaving CSVs to {DATA_DIR}/")
    df.to_csv(       DATA_DIR / "raw_features_daily.csv")
    btc.to_csv(      DATA_DIR / "btc_usd_daily.csv")
    mstr.to_csv(     DATA_DIR / "mstr_daily.csv")
    mstu.to_csv(     DATA_DIR / "mstu_daily.csv")
    mstu_syn.to_csv( DATA_DIR / "mstu_synthetic_daily.csv")
    eth.to_csv(      DATA_DIR / "eth_usd_daily.csv")

    # ── 9. Manifest ───────────────────────────────────────────────────────────
    manifest = {
        "version":       "v3",
        "pull_date":     pull_date,
        "pull_ts_utc":   pull_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_by":  "scripts/pull_backtest_data.py",
        "qc_all_passed": all_ok,
        # per on-chain column that was NOT fresh this pull: last real upstream date,
        # rows carried forward from the committed vintage, rows filled from a backup
        "onchain_stale": onchain_report,
        "btc_bar_anchor": ("12:00 UTC (7am CT) — BTC OHLCV rebucketed from Binance "
                           "hourly to match the daily model and live view. Macro/on-chain "
                           "remain calendar-date joined. Equities (MSTR/MSTU) remain "
                           "exchange-session daily."),
        "datasets": {
            "raw_features_daily": {
                "file":            "raw_features_daily.csv",
                "description":     "Full merged raw data: BTC OHLCV + 7 macro + 11 on-chain + Coinbase premium",
                "columns":         list(df.columns),
                "rows":            len(df),
                "date_from":       str(df.index[0].date()),
                "date_to":         str(df.index[-1].date()),
                "checksum_sha256": _checksum(df),
                "qc_passed":       rf_ok,
            },
            "btc_usd_daily": {
                "file":            "btc_usd_daily.csv",
                "ticker":          "BTC-USD (Binance BTCUSDT, 12:00-UTC bars)",
                "note":            "volume is in BTC (base asset); all volume features are scale-invariant",
                "rows":            len(btc),
                "date_from":       str(btc.index[0].date()),
                "date_to":         str(btc.index[-1].date()),
                "checksum_sha256": _checksum(btc),
                "qc_passed":       btc_ok,
            },
            "mstr_daily": {
                "file":            "mstr_daily.csv",
                "ticker":          "MSTR",
                "rows":            len(mstr),
                "date_from":       str(mstr.index[0].date()),
                "date_to":         str(mstr.index[-1].date()),
                "checksum_sha256": _checksum(mstr),
                "qc_passed":       mstr_ok,
            },
            "mstu_daily": {
                "file":            "mstu_daily.csv",
                "ticker":          "MSTU",
                "rows":            len(mstu),
                "date_from":       str(mstu.index[0].date()),
                "date_to":         str(mstu.index[-1].date()),
                "checksum_sha256": _checksum(mstu),
                "qc_passed":       mstu_ok,
            },
            "mstu_synthetic_daily": {
                "file":            "mstu_synthetic_daily.csv",
                "ticker":          "MSTU (OLS-synthetic)",
                "rows":            len(mstu_syn),
                "date_from":       str(mstu_syn.index[0].date()),
                "date_to":         str(mstu_syn.index[-1].date()),
                "checksum_sha256": _checksum(mstu_syn),
                "qc_passed":       msyn_ok,
            },
            "eth_usd_daily": {
                "file":            "eth_usd_daily.csv",
                "ticker":          "ETH-USD (Binance ETHUSDT, 12:00-UTC bars)",
                "note":            ("spot-ETH sleeve traded off the BTC CT signal; same bar "
                                    "anchor as BTC so the fill lands on the signal bar's close. "
                                    "Live execution is via the ETHA ETF (cf. BTC→IBIT). "
                                    "Volume is in ETH (base asset); volume features are scale-invariant."),
                "rows":            len(eth),
                "date_from":       str(eth.index[0].date()),
                "date_to":         str(eth.index[-1].date()),
                "checksum_sha256": _checksum(eth),
                "qc_passed":       eth_ok,
            },
        },
    }
    with open(DATA_DIR / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"\nmanifest.json  version={manifest['version']}  pull_date={manifest['pull_date']}")
    print(f"raw_features_daily.csv: {len(df)} rows × {len(df.columns)} cols")
    print("\nDone.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
