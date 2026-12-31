"""Overall Trading — the combined cross-asset decision cockpit.

One screen that fuses the live signals, positions and back-tests of every other
app into a single portfolio view built for one question: *where do I put money to
work today?*  Each signal app trades its 1× primary plus higher-beta / leveraged
siblings (BTC→MSTR/MSTU/ETH, Gold→GDX/UGL, XLE→XOP/ERX), all steered off the parent
signal, so the combined book spans every instrument across all apps.

  🔴 Live — Decision Cockpit   what to CLOSE / OPEN / HOLD today, the optimal %
                                allocation, and the strategy's current book.
  🕰️ Historical View            the same overall view reconstructed for any
                                calendar date — the book, positions and open/
                                close events as they stood at that day's close.
  📊 Combined Backtesting       the walk-forward replay of the daily gated,
                                priority-tilted book (look-ahead-free) vs the
                                obvious benchmarks, per-window and per-instrument.
  🧠 Strategy & Methodology     how every number here is produced.

All maths lives in ``overall_core``; this module is the (thin, cached) Streamlit
layer.  The BTC and Gold apps are never imported — this app re-runs everything
through one unified daily engine so the strategies are directly comparable and
blendable.  The sidebar app-selector is rendered before any heavy work so it can
never be blanked by a slow or failed data fetch.
"""
from __future__ import annotations

import sys
import importlib
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

_APP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _APP_DIR.parent
for _p in (str(_APP_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import sklearn._loss._loss as _sk_loss_ext
    if "_loss" not in sys.modules:
        sys.modules["_loss"] = _sk_loss_ext
except Exception:
    pass

import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

import overall_core as ov
import overall_frictions as fx
import ticker_config
import freshness as fr
import executed_book as eb          # cost-basis positions from the IBKR report
import account_pnl as acpnl         # monthly-deposit dollar P&L per IBKR account
import pnl_snapshot as pnl_snap     # precomputed P&L replays (daily CI build)
import inspect as _inspect

if not hasattr(fr, "audit_universe"):          # self-heal a stale module cache
    fr = importlib.reload(fr)
if not hasattr(pnl_snap, "run_live"):
    pnl_snap = importlib.reload(pnl_snap)


def _stale_core(mod) -> bool:
    """True if the imported overall_core is an old hot-reloaded copy that lacks a
    current capability. Streamlit reruns THIS entry script but reuses
    already-imported dependency modules, so after an overall_core update the app
    can otherwise call new code against a stale module (e.g. optimize_weights
    without the `fundamental` overlay arg) and crash until a full restart."""
    if not hasattr(mod, "run_universe") or not hasattr(mod, "optimize_weights"):
        return True
    try:
        if "fundamental" not in _inspect.signature(mod.optimize_weights).parameters:
            return True
        if "include_entries" not in _inspect.signature(mod.live_exit_keys).parameters:
            return True
        if not getattr(mod, "LIVE_EXIT_MODE_AWARE", False):
            return True
        if not hasattr(mod, "live_entry_keys"):
            return True
        if not getattr(mod, "LIVE_ENTRY_DIVERGENCE_AWARE", False):
            return True
        if not getattr(mod, "LIVE_ENTRY_ALL_SLEEVES", False):
            return True
        if not hasattr(mod, "adjust_for_selection"):
            return True
        if not hasattr(mod, "slice_metrics"):
            return True
        if not hasattr(mod, "per_asset_slice_metrics"):
            return True
        if not hasattr(mod, "overall_trade_stats"):
            return True
        if not hasattr(mod, "snapshot_asof"):
            return True
        if not hasattr(mod, "walkforward_gated_replay"):
            return True
        if not hasattr(mod, "pnl_attribution_replay"):
            return True
        if not hasattr(mod, "data_vintage"):
            return True
        return False
    except (ValueError, TypeError, AttributeError):
        return False


if _stale_core(ov):
    ov = importlib.reload(ov)

try:                                  # optional live auto-refresh (graceful if absent)
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

N_ALL = len(ov.SPOT_SYMBOLS)          # total instruments the universe spans
_AUTOREFRESH_SECS = 300               # re-run cadence so the live price column ticks
_IDLE_PAUSE_SECS = 15 * 60            # stop auto-refreshing after this long with no click
_LIVE_RECOMPUTE_MAX_SECS = 10 * 60    # "Recompute live" switches itself off after this


# ── app registry (shared with the router / other apps) ────────────────────
_ALL_APPS = (["OVERALL", "BTC", "GLDM", "GDXM"] + ticker_config.APP_KEYS
             + ["LEVERAGED", "DAILYAUDIT", "HEALTH", "TARGETBOOK",
                "EXECUTEDBOOK", "ASSISTANT", "CHANGELOG"])
_APP_LABELS = {
    "OVERALL": "🧭  Overall Trading",
    "BTC": "₿  Bitcoin (BTC)",
    "GLDM": "🥇  Gold Trend (GLDM·UGL)", "GDXM": "⛏️  Gold Miners (GDX·NUGT)",
    "LEVERAGED": "⚡  Leveraged Assets",
    "DAILYAUDIT": "🕵️  Daily Audit",
    "HEALTH": "🩺  Strategy Health",
    "TARGETBOOK": "📋  Target Book (IBKR)",
    "EXECUTEDBOOK": "✅  Executed Book",
    "ASSISTANT": "🤖  AI Assistant",
    "CHANGELOG": "📜  Strategy Change Log",
}
for _k, _c in ticker_config.CONFIGS.items():
    _APP_LABELS[_k] = f"{_c.emoji}  {_c.key} · {_c.name.split('(')[0].strip()[:22]}"

st.set_page_config(page_title="Overall Trading", page_icon="🧭",
                   layout="wide", initial_sidebar_state="expanded")

# Trim the wide-layout gutter: Streamlit's default side padding leaves a wide
# dead strip between the sidebar and the content on large screens, while wide
# tables (e.g. the action-plan table) still had no room to breathe on the
# right — hence the overflow-x:auto wrapper used on every raw <table> below.
st.markdown(
    "<style>"
    "[data-testid='stMainBlockContainer'], .main .block-container, .block-container"
    "{padding-left:2rem;padding-right:2rem;max-width:100%;}"
    # st.metric clips long labels/deltas to one line with an ellipsis — in a
    # 6-column row that hides e.g. the winning-days confidence interval.
    # Let them wrap instead.
    "[data-testid='stMetricLabel'] p, [data-testid='stMetricDelta'],"
    "[data-testid='stMetricDelta'] div"
    "{white-space:normal !important;overflow:visible !important;"
    "text-overflow:clip !important;line-height:1.25;}"
    "</style>",
    unsafe_allow_html=True)

# colour tokens
C_BUY = "#16a34a"; C_HOLD = "#0ea5e9"; C_EXIT = "#dc2626"
C_WATCH = "#d97706"; C_FLAT = "#64748b"; C_CASH = "#94a3b8"
_TONE_COL = {"buy": C_BUY, "hold": C_HOLD, "exit": C_EXIT,
             "watch": C_WATCH, "flat": C_FLAT}
_ACTION_COL = {"CLOSE": C_EXIT, "OPEN": C_BUY, "HOLD": C_HOLD,
               "WATCH": C_WATCH, "STAND ASIDE": C_FLAT}
_KIND_TAG = {"lev": ("2×", "#7c3aed"), "beta": ("β", "#0891b2"), "core": ("", "")}


# ══════════════════════════════════════════════════════════════════════════
# Sidebar — unified application selector (rendered FIRST, always).
# ══════════════════════════════════════════════════════════════════════════
if st.session_state.get("gldm_active_app") not in _ALL_APPS:
    st.session_state["gldm_active_app"] = "OVERALL"
# Risk profiles offered in the UI — Aggressive is retired from the interface
# (−38% drawdown budget: too deep to publish); its definition stays in core
# for the CLI tools. A stale session pointing at it falls back to the default.
UI_PROFILES = [p for p in ov.RISK_PROFILES if p != "Aggressive"]
if st.session_state.get("overall_risk_profile") not in UI_PROFILES:
    st.session_state["overall_risk_profile"] = ov.DEFAULT_PROFILE
with st.sidebar:
    st.radio("**Application**", options=_ALL_APPS,
             format_func=lambda x: _APP_LABELS.get(x, x), key="gldm_active_app")
    st.markdown("---")
    st.markdown(f"**Risk profile:** `{st.session_state['overall_risk_profile']}` "
                "— switch it on the 🔴 **Live** tab.")
    st.markdown("---")
    st.markdown("**Auto-refresh:** live data cached ~15 min.")
    if st.button("Refresh now", use_container_width=True):
        st.cache_data.clear(); st.cache_resource.clear(); st.rerun()
    st.caption("_Overall Trading fuses all the asset apps into one portfolio. "
               "Each app's signal trades its 1× primary plus higher-beta / "
               "leveraged siblings, all re-run through one unified daily engine._")

# Auto-rerun the page every _AUTOREFRESH_SECS so the live spot-price column
# ticks without a click.  It only re-fetches quotes when the 60-second spot cache
# expires, and the heavy strategy/optimise stays on its 30-min cache.  Streamlit
# Community Cloud throttles the whole container on sustained CPU, and every open
# tab re-executes this script on each tick — so the ticking stops after
# _IDLE_PAUSE_SECS without a click (a forgotten tab costs nothing) and resumes on
# the viewer's next interaction.  Session state (risk profile, portfolio value)
# is preserved across the rerun.
_ss = st.session_state
# "Recompute live (slow)" re-runs every replay (tens of seconds of CPU each
# cold start), so it is a short-lived cross-check: it switches itself off
# after _LIVE_RECOMPUTE_MAX_SECS, and no timer ticks run while it is on.
if _ss.get("overall_pnl_live"):
    _live_since = _ss.setdefault("overall_pnl_live_since", time.time())
    if time.time() - _live_since > _LIVE_RECOMPUTE_MAX_SECS:
        _ss["overall_pnl_live"] = False
        _ss.pop("overall_pnl_live_since", None)
else:
    _ss.pop("overall_pnl_live_since", None)
if _ss.get("overall_tick_paused"):
    # the component is unmounted while paused, so any rerun now is the viewer's
    _ss.update(overall_tick_paused=False, overall_tick_idle=0, overall_tick_seen=0)
elif _ss.get("overall_tick_idle", 0) * _AUTOREFRESH_SECS >= _IDLE_PAUSE_SECS:
    _ss["overall_tick_paused"] = True       # drop the component on this run
if (st_autorefresh is not None and not _ss.get("overall_tick_paused")
        and not _ss.get("overall_pnl_live")):
    _tick_n = st_autorefresh(interval=_AUTOREFRESH_SECS * 1000,
                             key="overall_spot_tick")
    if _tick_n != _ss.get("overall_tick_seen", 0):      # timer-driven rerun
        _ss["overall_tick_idle"] = _ss.get("overall_tick_idle", 0) + 1
    else:                                               # the viewer's own rerun
        _ss["overall_tick_idle"] = 0
    _ss["overall_tick_seen"] = _tick_n
_AUTOREFRESH_ON = (st_autorefresh is not None
                   and not _ss.get("overall_tick_paused")
                   and not _ss.get("overall_pnl_live"))


# ══════════════════════════════════════════════════════════════════════════
# Cached compute — run all instruments, then the portfolio maths
# ══════════════════════════════════════════════════════════════════════════
def _bucket() -> str:
    # 30-minute granularity: the strategy runs on daily bars (positions/signals
    # are daily-stable), and the *prices* are overlaid live from a separate
    # 60-second spot cache — so the heavy compute needn't rerun more often, and
    # switching away to another app and back stays a warm-cache (instant) hit.
    now = pd.Timestamp.utcnow()
    return f"{now.date()}-{now.hour}-{now.minute // 30}"


@st.cache_resource(show_spinner=False, max_entries=2)
def _load_pnl_snapshot(mtime: float):
    return pnl_snap.load()


def _snap_ok() -> bool:
    """Whether snapshot reuse is allowed (cache-key part for the cached packs:
    the "recompute live" toggle must change it)."""
    return not st.session_state.get("overall_pnl_live")


def get_pnl_snapshot():
    """The precomputed P&L replays and strategy results, built daily by CI and
    published to the ``data-snapshots`` branch (downloaded to
    data/overall/pnl_snapshot.pkl.xz, re-checked every 30 min), or None when
    absent / stale / built by different engine code / bypassed with the
    "recompute live" toggle — every caller then falls back to the live
    computation below.  Keyed on the file's mtime so a newly downloaded
    snapshot is picked up without a manual cache clear."""
    if st.session_state.get("overall_pnl_live"):
        return None
    try:                                # private repo: optional read-only token
        _tok = (st.secrets.get("SNAPSHOT_READ_TOKEN")
                or st.secrets.get("VAULT_READ_TOKEN"))
    except Exception:
        _tok = None
    pnl_snap.fetch_remote(token=_tok)   # no-op within the TTL; never raises
    try:
        mt = pnl_snap.SNAPSHOT_PATH.stat().st_mtime
    except OSError:
        return None
    return _load_pnl_snapshot(mt)


def get_results(bucket: str, version: str = "v2"):
    """Per-instrument strategy results for a view.  Served from the CI-built
    snapshot when it is fresh and matches the pinned data (the "recompute live"
    toggle bypasses it, and so does the freshness audit's one-shot retry —
    if the snapshot's signals were stale the retry must hit live data);
    otherwise every strategy is run in-process."""
    _retry = st.session_state.get(f"overall_audit_retry::{_bucket()}")
    return _get_results(bucket, version, _snap_ok() and not _retry)


get_results.clear = lambda: _get_results.clear()      # the audit retry's cache reset


@st.cache_data(ttl=1800, show_spinner="Running every strategy live (first load ~30–60s)…", max_entries=6)
def _get_results(bucket: str, version: str, use_snap: bool):
    # computed_at is cached alongside the results, so it records when the
    # signals were actually (re)generated — not when the page last rendered.
    if str(version).lower() == "combined":
        # splice the two cached generations instead of re-running both
        # universes — switching the V1 / V2 / Combined selectors then costs
        # one universe run per generation in total, not one per view
        v1, v2 = get_results(bucket, "v1"), get_results(bucket, "v2")
        return dict(results=ov.combine_results(v1["results"], v2["results"]),
                    computed_at=max(v1["computed_at"], v2["computed_at"]))
    if use_snap:
        # the universe run is the heaviest thing the web process does (tens of
        # seconds of CPU, repeated every 30 min); CI already did it daily
        _hit = pnl_snap.reusable_results(get_pnl_snapshot(), version)
        if _hit is not None:
            return _hit
    return pnl_snap.run_live(version)


@st.cache_data(ttl=1800, show_spinner=False, max_entries=2)
def get_price_returns(bucket: str, use_snap: bool = True):
    """Per-sleeve daily PRICE returns (the underlying's bar-to-bar move,
    ``bh_returns_matrix``) — version-independent, so the as-published record
    prices every archived book identically under the V1 / V2 / Combined
    selectors.  A published book HELD its sleeves whatever an engine's
    position was that day, so this — not a generation's strategy stream — is
    what its P&L must compound (a strategy stream goes flat on a sleeve the
    generation has exited or retired, e.g. GLDM/UGL/OIH on 2026-10-09 under
    V2, and silently dropped the move of a position the account still held)."""
    _snap = get_pnl_snapshot() if use_snap else None
    if _snap is not None:
        return _snap["price_returns"]
    # the COMBINED universe: a retired sleeve (OIH under V2) an archived book
    # or a fills record still held must price, not read as cash
    res = get_results(bucket, "combined")
    if not res or not res["results"]:
        return None
    return ov.bh_returns_matrix(res["results"])


@st.cache_data(ttl=60, show_spinner=False, max_entries=2)
def get_spot(minute_bucket: str):
    """Live spot prices, refreshed ~every minute (separate from the 15-min
    strategy cache) so the action plan shows current prices, not stale bars."""
    return ov.fetch_spot()


@st.cache_data(ttl=60, show_spinner=False, max_entries=4)
def get_extra_spot(minute_bucket: str, symbols: tuple):
    """Live quotes for held names that are not current sleeves (e.g. OIH after
    the V2 swap to XOP), so a leftover holding is still marked to market."""
    return ov.fetch_spot({s: s for s in symbols}) if symbols else {}


@st.cache_data(ttl=60, show_spinner=False, max_entries=2)
def get_sata_spot(minute_bucket: str):
    """Live SATA quote (price, day-change, P&L vs $100 par), refreshed ~1/min."""
    return ov.fetch_sata()


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=8)
def get_entry_closes(positions: tuple):
    """Real official close on each open position's entry date — the cost basis.
    Cached on the (key, symbol, entry-date) tuple so it only re-fetches when a
    position actually opens/closes, not on every price refresh."""
    from concurrent.futures import ThreadPoolExecutor
    if not positions:
        return {}
    def _one(item):
        k, sym, dt = item
        return k, ov._bar_close(sym, dt)
    with ThreadPoolExecutor(max_workers=min(13, len(positions))) as ex:
        return {k: v for k, v in ex.map(_one, positions) if v}


# display name of the combined back-test curve — the walk-forward gated replay
# (the daily gate/tilt book, look-ahead-free anchors), NOT a fixed-weight blend.
STRAT_CURVE = pnl_snap.STRAT_CURVE

# display name of the as-published record — the target books actually committed
# each day (data/overall/book_archive/), daily optimiser trims included.
STRAT_CURVE_ACTUAL = "Overall strategy (as published)"

# display name of the do-nothing alternative — an equal target weight in every
# instrument in the universe, held through every signal, never in cash.  It is
# both a benchmark line on every Growth chart AND a selectable performance
# source in the P&L section, so the name has to be one constant.
BH_CURVE = pnl_snap.BH_CURVE
SPY_CURVE = "SPY Buy & Hold"
SPY_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "spy" / "spy_daily.csv"


def load_spy_equity(path=SPY_DATA_PATH) -> pd.Series | None:
    """SPY buy-&-hold total-return equity curve (starts at 1.0) from the
    committed daily history (``scripts/fetch_spy_history.py``): each session
    compounds ``(close + dividend) / previous close - 1``.  ``None`` when the
    file is missing, so the benchmark row/line simply drops out.  Lives in the
    page module on purpose: the P&L snapshot fingerprint hashes the engine
    modules, and this benchmark is not part of any snapshotted replay."""
    try:
        df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
        df = df[~df.index.duplicated()]
        close = df["close"].astype(float)
        div = df["dividend"].astype(float).fillna(0.0) if "dividend" in df else 0.0
        tr = ((close + div) / close.shift(1) - 1.0).iloc[1:]
        tr = tr[np.isfinite(tr)]
        return (1.0 + tr).cumprod() if len(tr) >= 2 else None
    except Exception:
        return None


@st.cache_data(ttl=900, show_spinner=False, max_entries=2)
def get_published_books(bucket: str):
    """The archived as-published target books (one per signal day), re-read on
    the shared refresh bucket so a fresh publish shows up without a restart."""
    return ov.load_published_books()


@st.cache_data(ttl=900, show_spinner=False, max_entries=2)
def get_c2_books(bucket: str):
    """The books Collective2 actually received (``c2_book_archive/``) — the
    as-published record the 📈 P&L view compounds."""
    return ov.load_published_books(ov.C2_BOOK_ARCHIVE_DIR)


@st.cache_data(ttl=900, show_spinner=False, max_entries=2)
def get_book_version_map(bucket: str):
    """Backfilled strategy-version provenance for pre-stamp archived books."""
    return ov.load_book_version_map()


@st.cache_data(ttl=1800, show_spinner=False, max_entries=6)
def get_universe_pack(bucket: str, version: str = "v2"):
    """The profile-independent part of a generation's portfolio computation:
    the universe run, its returns/position matrices and the benchmarks."""
    res = get_results(bucket, version)
    results, computed_at = res["results"], res["computed_at"]
    if not results:
        return None
    rets = ov.returns_matrix(results)
    pos = ov.position_matrix(results, rets.index)
    bm = ov.benchmarks(rets, results, pos=pos,
                       sata_daily=get_sata_returns(bucket, _snap_ok()))
    return dict(results=results, computed_at=computed_at, rets=rets, pos=pos,
                bm=bm, version=version)


@st.cache_data(ttl=1800, show_spinner="Optimising the allocation and replaying the back-test…",
               max_entries=12)
def get_profile_pack(bucket: str, version: str, name: str, use_snap: bool = True):
    """ONE risk profile's optimiser + walk-forward replay + live gate for a
    generation — cached per (generation, profile) so a selector switch
    replays only the profile on screen (the comparison table assembles the
    rest on demand)."""
    up = get_universe_pack(bucket, version)
    if not up:
        return None
    results, rets, pos, bm = up["results"], up["rets"], up["pos"], up["bm"]
    _prev_w = ov.load_published_book_weights() if version == "v2" else None
    sata = get_sata_returns(bucket, use_snap)   # the leg's real returns
    base_curves = {"Equal-weight strategies": bm["strat_equal"]["equity"],
                   BH_CURVE: bm["bh_equal"]["equity"]}
    prof = ov.RISK_PROFILES[name]
    caps = ov.caps_for(name)
    # the CI-built snapshot also holds this profile's optimiser output and walk-
    # forward replay; both are reused only when computed on exactly this returns
    # matrix (never mixes data vintages), otherwise computed live
    _snap = get_pnl_snapshot() if use_snap else None
    _sp = pnl_snap.get_pack(_snap, version, name) if _snap is not None else None
    if _sp is not None and not pnl_snap.rets_match(_sp["rets"], rets):
        _sp = None
    opt = _sp["opt"] if _sp is not None else None
    if opt is None:
        # the optimiser keeps the coupon as its idle-leg expectation
        opt = ov.optimize_weights(rets, caps=caps, pos=pos, sata_daily=ov.SATA_DAILY,
                                  mdd_floor=prof["mdd_floor"],
                                  objective=prof["objective"], fundamental=False)
    w_opt = np.array([opt["optimal"]["weights"][c] for c in opt["cols"]])
    # Combined = V1's replay to the cut-over, then V2's logic continuing from
    # the book V1 last held — spliced from the two cached generations
    _gens = ((get_results(bucket, "v1")["results"], get_results(bucket, "v2")["results"])
             if str(version).lower() == "combined" else None)
    # the walk-forward replay is the slow part and only changes with a new daily
    # bar: reuse the CI-built one when it was computed on exactly this returns
    # matrix, otherwise replay live (never mixes data vintages)
    wf = _sp["wf"] if _sp is not None else None
    if wf is None:
        wf = ov.walkforward_gated_replay(results, caps=caps,
                                         mdd_floor=prof["mdd_floor"],
                                         objective=prof["objective"],
                                         sata_daily=sata, tilt=True,
                                         version=version, gens=_gens,
                                         cluster_mix=ov.cluster_mix_for(name, version),
                                         adds_only_cluster=ov.cluster_adds_band_for(name, version),
                                         sata_cap=ov.sata_cap_for(version))
    per = ov.period_metrics_from_ret(wf["ret"], ov.COMBINED_PERIODS)
    curves = {STRAT_CURVE: wf["equity"], **base_curves}
    gate = ov.signal_gated_allocation(results, opt["optimal"]["weights"], caps=caps,
                                      prev_weights=_prev_w,
                                      cluster_mix=ov.cluster_mix_for(name, version),
                                      adds_only_cluster=ov.cluster_adds_band_for(name, version),
                                      sata_cap=ov.sata_cap_for(version))
    return dict(opt=opt, per=per, curves=curves, gate=gate, w_opt=w_opt, wf=wf)


def get_all_profiles(bucket: str, version: str = "v2"):
    """The full portfolio for every UI risk profile (assembled from the
    per-profile caches, so the comparison table costs nothing extra once each
    profile has been computed).

    ``opt``/``gate`` power TODAY'S live book (full-history optimal weights —
    all data to date is legitimately known when sizing today; the mid-2026
    fundamental overlay is retired everywhere, being a hindsight-formed view).
    Every BACK-TEST number (``wf``/``per``/``curves[STRAT_CURVE]``) instead
    comes from the walk-forward gated replay: daily gate/tilt/water-fill with
    expanding-window anchor refits and as-of priority inputs — no look-ahead
    anywhere in the history."""
    # ``version``: "v2" (the live logic — what the Live tab trades), "v1" or
    # "combined" (each day under the logic in effect) — the P&L / Backtesting
    # / Historical views pick theirs; everything else reads the live one.
    up = get_universe_pack(bucket, version)
    if not up:
        return None
    profiles = {name: get_profile_pack(bucket, version, name, _snap_ok())
                for name in UI_PROFILES}
    if any(p is None for p in profiles.values()):
        return None
    return dict(results=up["results"], computed_at=up["computed_at"], rets=up["rets"],
                bm=up["bm"], profiles=profiles, version=version)


@st.cache_data(ttl=1800, show_spinner=False, max_entries=2)
def get_bh_replay(bucket: str, use_snap: bool = True):
    """Equal-weight buy & hold of the whole universe, in the same shape the
    strategy replays return (weights / SATA / returns matrices), so the P&L
    section can drive every figure off it exactly as it does off the gated
    replay or the as-published record.  Aligned to the strategy returns
    matrix's calendar, which makes its curve identical to the
    ``BH_CURVE`` benchmark line the same charts already draw."""
    _snap = get_pnl_snapshot() if use_snap else None
    if _snap is not None:
        return _snap["bh_replay"]
    allp = get_all_profiles(bucket)
    if not allp:
        return None
    return ov.equal_weight_bh_replay(allp["results"], index=allp["rets"].index)


def get_portfolio(bucket: str, profile: str, version: str = "v2"):
    """One profile's portfolio under a generation — only THAT profile is
    optimised / replayed (per-profile cache), so the P&L section's V1 / V2 /
    Combined switch costs one replay, not one per profile."""
    up = get_universe_pack(bucket, version)
    p = get_profile_pack(bucket, version, profile, _snap_ok()) if up else None
    if not up or not p:
        return None
    return dict(results=up["results"], computed_at=up["computed_at"],
                rets=up["rets"], bm=up["bm"], profile=profile,
                version=version, **p)


@st.cache_data(ttl=1800, show_spinner=False, max_entries=2)
def get_sata_returns(bucket: str, use_snap: bool = True):
    """The SATA leg's return source for every P&L path: SATA's realised
    per-session total return (``ov.load_sata_returns``) — the snapshot's copy
    when the replays come from it, so attribution and daily P&L reconcile to
    the snapshotted curves — or the coupon (``SATA_DAILY``) when no history
    is on disk."""
    _snap = get_pnl_snapshot() if use_snap else None
    if _snap is not None and "sata_returns" in _snap:
        sr = _snap["sata_returns"]
    else:
        sr = ov.load_sata_returns()
    return sr if sr is not None else ov.SATA_DAILY


@st.cache_data(ttl=1800, show_spinner=False, max_entries=2)
def get_sleeve_prices(bucket: str, use_snap: bool = True):
    """Daily close per sleeve (share-price scale for the IBKR commission
    schedule), aligned to the strategy returns calendar.  Built from the
    COMBINED universe — the superset of every generation's sleeves — so an
    archived book that holds a sleeve the live universe has retired (OIH
    under V2) still sizes its orders off that sleeve's real price, not the
    simulator's placeholder."""
    _snap = get_pnl_snapshot() if use_snap else None
    if _snap is not None and _snap.get("sleeve_prices") is not None:
        return ov.with_sata_closes(_snap["sleeve_prices"])
    res = get_results(bucket, "combined")
    results = res["results"] if res else None
    if not results:
        return None
    cols = {}
    for r in results:
        try:
            ser = ov.asset_close_series(r)
        except Exception:
            ser = None
        if ser is not None:
            cols[r["key"]] = ser[~ser.index.duplicated()]
    return ov.with_sata_closes(
        pd.DataFrame(cols).reindex(ov.returns_matrix(results).index) if cols else None)



def get_replay_closes(bucket: str, use_snap: bool = True):
    """``get_sleeve_prices`` plus the after-close overlay — for the executed-fills
    replays only (what IBKR / C2 actually held), so they reach today's close the
    evening it prints while the pinned book data stays on the previous session."""
    return ov.apply_close_overlay(get_sleeve_prices(bucket, use_snap),
                                  ov.load_close_overlay())



def _overlay_note(last_bar) -> str:
    """Caption suffix when the replay's last bar is the after-close overlay's
    session, i.e. ahead of the pinned datasets."""
    ov_doc = ov.load_close_overlay()
    if ov_doc and pd.Timestamp(ov_doc["session"]).normalize() == pd.Timestamp(last_bar).normalize():
        return " (after-close prices, provisional until tomorrow's pinned data)"
    return ""


def get_profile_comparison(bucket: str, version: str = "v2"):
    """Headline metrics for every UI risk profile (reads the shared computation)."""
    allp = get_all_profiles(bucket, version)
    if not allp:
        return []
    rows = []
    for name in UI_PROFILES:
        prof = ov.RISK_PROFILES[name]
        o = allp["profiles"][name]["opt"]["optimal"]     # live anchors → β/2× posture
        wm = allp["profiles"][name]["wf"]["metrics"]     # back-test = gated replay
        bl = sum(v for k, v in o["weights"].items()
                 if ov.ASSET_META.get(k, {}).get("kind") in ("beta", "lev"))
        rows.append(dict(name=name, blurb=prof["blurb"], betalev=bl, **{
            k: wm[k] for k in ("total_ret", "cagr", "mdd", "sharpe")}))
    return rows


st.title("🧭 Overall Trading — Combined Decision Cockpit")
import strategy_version as _sv                 # noqa: E402
if not (hasattr(_sv, "render_badge") and hasattr(_sv, "BADGE_COLOR")):
    import importlib                           # stale hot-loaded module (the
    _sv = importlib.reload(_sv)                # server kept an older import)
_sv.render_badge()                             # visible above every tab
# 📦 data-vintage stamp — every back-test figure on this page is a pure
# function of (strategy version, these dataset hashes).  If a number changed
# since your last visit, this line changed with it: same stamp ⇒ same numbers.
try:
    _dv = ov.data_vintage()
    st.caption(f"📦 **Data vintage** — BTC features `{_dv['btc_sha']}` "
               f"(through {_dv['btc_to']}) · equity/gold snapshots "
               f"`{_dv['sleeves_sha']}` ({_dv['n_sleeves']} pinned datasets). "
               "Back-tests change only when this stamp changes "
               "(🕵️ Daily Audit → Dataset audit trail has the full detail).")
except Exception:
    pass
st.caption(f"Every asset app, fused into one portfolio spanning {N_ALL} instruments "
           "(each app's 1× primary plus its higher-beta / leveraged siblings). "
           "Live entry/exit signals, current positions, the historically-optimal "
           "cross-asset allocation, and one combined back-test — built around a "
           "single question: **where should capital go today?**")

# 🩺 one-line strategy-health badge — read from the committed nightly snapshot
# (never computes anything); a red flag finds the user on the page they
# actually open daily.  Full monitor: the 🩺 Strategy Health app.
try:
    import json as _json
    _hp = _json.loads((_REPO_ROOT / "data" / "overall"
                       / "strategy_health.json").read_text())
    _hv, _hi = _hp["verdict"], {"green": "🟢", "yellow": "🟡", "red": "🔴"}
    st.caption(f"🩺 Strategy health: {_hi.get(_hv['status'], '⬜')} "
               f"{_hv['headline']} (as-of {_hp['as_of']}) — details in the "
               "**🩺 Strategy Health** app in the sidebar.")
except Exception:
    pass

_profile = st.session_state["overall_risk_profile"]
try:
    _PF = get_portfolio(_bucket(), _profile)
except Exception as exc:                       # never blank the sidebar/selector
    st.error(f"Live data fetch hit an error: {exc}. Press **Refresh now** in a moment.")
    st.stop()
if not _PF:
    st.error("Could not fetch market data for any instrument right now. "
             "Press **Refresh now** in a moment.")
    st.stop()

results = _PF["results"]
by_key = {r["key"]: r for r in results}


def _meta_of(k):
    """Result dict for a sleeve key, or a display stand-in for a key the live
    universe no longer runs (a sleeve retired by ``ov.UNIVERSE_CHANGES`` —
    e.g. OIH under V2 — can still appear in a published book, the frozen
    weekend live book or the as-published P&L)."""
    r = by_key.get(k)
    if r is not None:
        return r
    m = ov.ASSET_META.get(k, {})
    kind = m.get("kind", "core")
    return dict(key=k, name=f"{m.get('name', k)} (retired)", kind=kind,
                kemoji=ov.KIND_EMOJI.get(kind, ""), emoji="🗃️", accent="#94a3b8",
                parent=k, mode=None, last_close=None, ma_val=None, retired=True)
opt = _PF["opt"]; gate = _PF["gate"]; bm = _PF["bm"]
as_of = max(r["as_of"] for r in results)
# when the signals were last (re)generated — the cached run_universe() time,
# shown in US Central Time (CDT/CST picked automatically by the zone)
signals_updated = pd.Timestamp(_PF.get("computed_at") or pd.Timestamp.utcnow())
if signals_updated.tzinfo is None:
    signals_updated = signals_updated.tz_localize("UTC")
signals_updated = signals_updated.tz_convert("America/Chicago")
# group instruments by parent signal, preserving parent order
parents = []
for pk in ov.PARENT_KEYS:
    grp = [r for r in results if r["parent"] == pk]
    if grp:
        parents.append((pk, grp))


def _add_version_markers(fig, x0, x1, *, combined: bool, y_label_pos: float = 1.0):
    """Mark every strategy-logic transition inside [x0, x1] on a growth chart:
    a dashed vertical line at the cut-over plus a shaded, labelled band per
    generation (V1 in effect / V2 in effect).  Only the Combined view carries
    transitions — a V1-only or V2-only curve runs one logic throughout, so it
    gets a single band label instead."""
    x0, x1 = pd.Timestamp(x0), pd.Timestamp(x1)
    cuts = [pd.Timestamp(c) for c in _sv.cutover_dates()] if combined else []
    cuts = [c for c in cuts if x0 < c <= x1]
    if not combined or not cuts:
        return fig
    edges = [x0] + cuts + [x1]
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        ver = _sv.version_for_date(b - pd.Timedelta(days=1)) if i < len(edges) - 2 \
            else _sv.version_for_date(b)
        col = _sv.VERSION_COLORS.get(ver, _sv.BADGE_COLOR)
        fig.add_vrect(x0=a, x1=b, fillcolor=col, opacity=0.05, line_width=0,
                      annotation_text=f"{_sv.version_label(ver)} in effect",
                      annotation_position="top left",
                      annotation_font=dict(size=10, color=col))
    for c in cuts:
        ver = _sv.version_for_date(c)
        fig.add_vline(x=c, line_dash="dash", line_width=2,
                      line_color=_sv.VERSION_COLORS.get(ver, _sv.BADGE_COLOR),
                      annotation_text=f"▶ {_sv.version_label(ver)} from {c:%b %d, %Y}",
                      annotation_position="bottom right",
                      annotation_font=dict(size=11, color=_sv.VERSION_COLORS.get(ver)))
    return fig


def _alloc_area_fig(weights: pd.DataFrame, sata: pd.Series, title: str,
                    cash: pd.Series | None = None):
    """Stacked-area figure of the replayed book's daily % allocation, kept
    deliberately simple to read: ONE band per **signal group** (each app's
    family of instruments — e.g. BTC·MSTR·MSTU·ETH — summed and drawn in the
    parent's accent colour, so every band has a distinct colour), largest
    group first, groups that never matter folded into a single *Other* band,
    the SATA idle-cash remainder in light grey on top and — under the V2 SATA
    cap — the excess above the cap as a white-grey *Cash* band (0 % yield).
    Every day stacks to 100%; hovering a band shows its per-asset split that day.  Used below
    both Growth charts."""
    fam: dict[str, list[str]] = {}                 # parent signal → member cols
    for c in weights.columns:
        if float(weights[c].max()) > 0.0005:
            fam.setdefault(by_key.get(c, {}).get("parent", c), []).append(c)
    groups = sorted(((p, mem, weights[mem].sum(axis=1)) for p, mem in fam.items()),
                    key=lambda g: -float(g[2].mean()))
    # a group that never exceeds 5% and averages <1% is visual noise — fold it
    small = [g for g in groups if g[2].mean() < 0.01 and g[2].max() < 0.05]
    big = [g for g in groups if g not in small]

    def _split(mem):                               # per-day member breakdown
        arr = weights[mem].to_numpy()
        return [" · ".join(f"{k} {v * 100:.1f}%" for k, v in zip(mem, row)
                           if v > 0.001) or "—" for row in arr]

    fig = go.Figure()
    # two apps can share an accent (GLDM and GDXM are both gold) — give any
    # repeat a fallback colour so no two bands ever look identical
    alt = iter(["#78350f", "#db2777", "#0ea5e9", "#84cc16", "#64748b"])
    used: set = set()
    for p, mem, g in big:
        meta = by_key.get(mem[0], {})
        label = f"{meta.get('emoji', '')} {p}".strip() + \
                (f" +{len(mem) - 1}" if len(mem) > 1 else "")
        color = meta.get("accent", "#888")
        if color in used:
            color = next(alt, "#334155")
        used.add(color)
        fig.add_trace(go.Scatter(
            x=g.index, y=g.to_numpy() * 100, name=label,
            mode="lines", stackgroup="book",
            line=dict(width=0, color=color),
            customdata=_split(mem),
            hovertemplate="%{fullData.name}: <b>%{y:.1f}%</b><br>"
                          "%{customdata}<extra></extra>"))
    if small:
        gs = sum(g[2] for g in small)
        mems = [c for g in small for c in g[1]]
        fig.add_trace(go.Scatter(
            x=gs.index, y=gs.to_numpy() * 100,
            name=f"Other ({len(mems)} small sleeves)",
            mode="lines", stackgroup="book", line=dict(width=0, color="#94a3b8"),
            customdata=_split(mems),
            hovertemplate="Other: <b>%{y:.1f}%</b><br>"
                          "%{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=sata.index, y=sata.to_numpy() * 100, name="💵 SATA (idle cash)",
        mode="lines", stackgroup="book", line=dict(width=0, color="#cbd5e1"),
        hovertemplate="SATA idle cash: <b>%{y:.1f}%</b><extra></extra>"))
    if cash is not None and float(cash.max()) > 0.0005:
        fig.add_trace(go.Scatter(
            x=cash.index, y=cash.to_numpy() * 100, name="💵 Cash (over the SATA cap, 0% yield)",
            mode="lines", stackgroup="book", line=dict(width=0, color="#f1f5f9"),
            hovertemplate="Cash over the SATA cap: <b>%{y:.1f}%</b><extra></extra>"))
    fig.update_layout(height=380, margin=dict(t=30, b=10, l=10, r=10),
                      yaxis=dict(title="% of book", range=[0, 100.5]),
                      legend=dict(orientation="h", y=-0.14),
                      hovermode="x unified",
                      title=dict(text=title, font_size=13))
    return fig

# ── diagnostic: make a silently-dropped app VISIBLE ─────────────────────────
# All apps' instruments should load. If one fails in a given environment
# (e.g. a data/model file missing or a library-version mismatch), its sleeve is
# dropped and every combined number changes — so surface it loudly instead of
# showing a quietly-reduced universe.
_present = {r["parent"] for r in results}
_missing = [k for k in ov.PARENT_KEYS if k not in _present]
if _missing:
    _errs = getattr(ov, "_LAST_ERRORS", {})
    _lines = "; ".join(f"**{k}** ({_errs.get(k, 'not loaded')})" for k in _missing)
    st.warning(
        f"⚠️ Only **{len(results)}/{N_ALL}** instruments loaded — the following "
        f"app(s) failed to load, so the combined strategy & back-test below are "
        f"computed on a **reduced universe** and won't match the full-universe "
        f"figures: {_lines}. Press **Refresh now**; if it persists, the app's "
        f"data/model files may be unavailable in this environment.")

# ── SIGNAL-FRESHNESS AUDIT — validate every app's bar BEFORE trusting it ─────
# Each signal app's newest completed bar is compared against the freshest bar
# its asset class can possibly have right now (BTC: the last 12:00-UTC / 7am-CT
# bar close; equities: the last 4:00 PM ET market close).  If anything is stale
# the cached universe is thrown away ONCE and recomputed from live data — the
# "proper data/signal refresh" step — and only if the recompute is STILL stale
# does the cockpit raise the flashing stale-signals alert below.
_AUDIT = fr.audit_universe(results, parent_order=ov.PARENT_KEYS)


def _recompute_live(flag: str) -> None:
    """Drop the cached universe so the next run recomputes it from live data."""
    st.session_state[flag] = True
    get_results.clear()
    # the per-generation / per-profile caches built on the universe
    get_universe_pack.clear()
    get_profile_pack.clear()
    get_price_returns.clear()


if not _AUDIT["passed"]:
    _retry_flag = f"overall_audit_retry::{_bucket()}"
    if not st.session_state.get(_retry_flag):
        # a live recompute takes minutes and blanks everything below the header
        # while it runs, and the precomputed build is routinely a session behind
        # after the 4 PM ET close — so show it at once and let the viewer choose
        _held = get_results(_bucket())
        if _held.get("from_snapshot") or _held.get("reused"):
            st.button("🔄 Recompute live now (can take several minutes)",
                      on_click=_recompute_live, args=(_retry_flag,))
        else:
            _recompute_live(_retry_flag)
            st.rerun()
if not _AUDIT["passed"]:
    _stale_rows = [r for r in _AUDIT["rows"] if not r["fresh"]]
    _items = "".join(
        f"<li><b>{r['app']}</b> — instruments {', '.join(r['instruments'])}: "
        f"signals stuck on the <b>{r['actual_close']}</b> bar; expected the "
        f"<b>{r['expected_close']}</b> bar ({r['age_days']}d behind).</li>"
        for r in _stale_rows)
    st.markdown(
        "<style>@keyframes ovstaleflash{0%,100%{opacity:1}50%{opacity:.45}}"
        ".ov-stale-alert{animation:ovstaleflash 1.1s ease-in-out infinite;"
        "background:#dc2626;color:#fff;border:3px solid #7f1d1d;border-radius:12px;"
        "padding:16px 20px;margin:10px 0;font-size:17px;font-weight:800}"
        ".ov-stale-alert ul{margin:8px 0 0 18px;font-size:14px;font-weight:600}"
        "</style>"
        f"<div class='ov-stale-alert'>🚨 STALE SIGNALS — audit FAILED for "
        f"{len(_stale_rows)} of {len(_AUDIT['rows'])} signal apps "
        f"({', '.join(_AUDIT['stale_apps'])}). These are not current, so the combined strategy below is using "
        f"out-of-date signals for the flagged assets — treat their "
        f"recommendations with caution.<ul>{_items}</ul></div>",
        unsafe_allow_html=True)

# what the Daily Audit tab reports for the Overall view — recorded every render
fr.record_refresh("OVERALL", kind="overall",
                  as_of=str(pd.Timestamp(as_of).date()),
                  signals_generated_at_utc=str(pd.Timestamp(_PF["computed_at"])),
                  audit_passed=bool(_AUDIT["passed"]),
                  stale_apps=_AUDIT["stale_apps"],
                  audit_rows=_AUDIT["rows"],
                  profile=_profile,
                  n_instruments=len(results))

# ── live spot prices — overlay onto the display (not the signals/back-test) ──
# Signals run on completed daily bars (some cached, so a few days stale for
# BTC/MSTR/MSTU/ETH); the action-plan price and open-position P&L must show the
# current spot, so fetch each instrument's live quote and overlay it.
_spot_ts = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M")
_spot = {}
_sata = {}
try:
    # cost basis = the real official close on each open position's entry bar
    _pos_key = tuple(sorted(
        (r["key"], ov.SPOT_SYMBOLS[r["key"]],
         str(pd.Timestamp(r["pos"]["entry_date"]).date()))
        for r in results
        if r["pos"].get("in_pos") and r["pos"].get("entry_date")
        and r["key"] in ov.SPOT_SYMBOLS))
    ov.apply_entry_basis(results, get_entry_closes(_pos_key))
    _spot = get_spot(_spot_ts)
    _sata = get_sata_spot(_spot_ts)
    ov.apply_spot(results, _spot)
    for _a in gate["actions"]:            # keep the action table price/P&L in sync
        _r = by_key.get(_a["key"])
        if _r:
            # _a["last_close"] stays the close of the last completed bar (set in
            # signal_gated_allocation, before the spot overlay); expose the live
            # spot separately so the action plan shows both side by side.
            # Taken from the QUOTE, and only when one actually came back:
            # apply_spot leaves r["last_close"] on the bar close for a key whose
            # fetch failed, so copying that into live_price made "no quote"
            # indistinguishable from "price unchanged" — and the Chg % column
            # has to tell those apart (no quote → "—", never a bogus 0.00%).
            _q = _spot.get(_a["key"]) or {}
            if _q.get("price"):
                _a["live_price"] = float(_q["price"])
            _a["upnl"] = _r["pos"]["upnl"]
    _n_spot = sum(1 for v in _spot.values() if v.get("price"))
except Exception:
    _n_spot = 0


# ── small HTML helpers ─────────────────────────────────────────────────────
def _pill(text, color, bg=None):
    bg = bg or (color + "22")
    return (f"<span style='background:{bg};color:{color};font-weight:700;"
            f"padding:2px 9px;border-radius:999px;font-size:12px;white-space:nowrap'>"
            f"{text}</span>")


def _kind_badge(kind):
    tag, col = _KIND_TAG.get(kind, ("", ""))
    if not tag:
        return ""
    return (f"<span style='background:{col};color:#fff;font-size:9px;font-weight:800;"
            f"padding:1px 5px;border-radius:5px;margin-left:5px;vertical-align:middle'>{tag}</span>")


def _pct(x, digits=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{digits}f}%"


# ══════════════════════════════════════════════════════════════════════════
# CURRENT POSITIONS — what the ACCOUNT holds, at the price it really paid
# ══════════════════════════════════════════════════════════════════════════
# Every other position block on this page is the ENGINE's book: entries are
# daily closes the strategy decided on, P&L is measured from that bar.  This
# one is the BROKER's: cost basis is the IBKR average fill the executor
# reported (data/overall/executed_book[_live].json), and the mark is whatever
# price the tab has — the live spot on 🔴 Live, the chosen bar's official close
# on 🕰️ Historical.  The two can differ legitimately (a fill lands away from
# the sizing close, a top-up averages the basis up), which is exactly why the
# account's own P&L is worth showing next to the engine's.
_EB_DIR = _REPO_ROOT / "data" / "overall"
# Live first (the multi-account executor's per-account reports, then the legacy
# single live report), then paper.  Several live accounts => the first one by
# account id is shown here; the Executed Book page has the per-account picker.
_EB_PATHS = (*eb.account_report_paths(_EB_DIR),
             _EB_DIR / "executed_book_live.json", _EB_DIR / "executed_book.json")


@st.cache_resource(ttl=600, show_spinner=False)
def _reports_base(bucket: str) -> Path:
    """Folder holding ``accounts/<ACCT>/`` -- the local one, else the encrypted
    vault (``data/overall/vault`` or fetched with a read token) opened into a
    temp folder, exactly as the Executed Book page does.  The passphrase never
    leaves ``IBKR_VAULT_KEY``."""
    if eb.account_report_paths(_EB_DIR):
        return _EB_DIR
    try:
        import report_vault as rv
        pw = rv.passphrase()
        if not pw:
            return _EB_DIR
        vdir = _EB_DIR / rv.VAULT_DIRNAME
        if not (vdir / rv.MANIFEST).is_file():
            import tempfile
            vdir = Path(tempfile.mkdtemp(prefix="vaultfetch-"))
            rv.fetch_vault(st.secrets["VAULT_REPO"], st.secrets.get("VAULT_BRANCH", "main"),
                           "data/overall/vault", vdir, st.secrets.get("VAULT_READ_TOKEN"))
        return rv.open_tree(vdir, pw)
    except Exception:                    # no/wrong key: fall back to local files
        return _EB_DIR


def _eb_paths(bucket: str) -> tuple:
    return (*eb.account_report_paths(_reports_base(bucket)),
            _EB_DIR / "executed_book_live.json", _EB_DIR / "executed_book.json")


@st.cache_data(ttl=300, show_spinner=False, max_entries=2)
def get_executed_report(bucket: str, only_path: str | None = None) -> dict | None:
    """The execution report the IBKR executor commits back after a rebalance —
    the LIVE account's when one exists, else the paper account's (the same
    live-first order the published Targetbook uses).  ``only_path`` pins one
    specific account's report instead (the per-account radio).

    Dry-runs are kept: they place no orders, but the ``positions`` they report
    are still the account's real holdings and real average costs — only the
    ``trades`` in such a report are hypothetical, and this section shows none."""
    import json as _json
    for _p in ((Path(only_path),) if only_path else _eb_paths(bucket)):
        try:
            if not _p.exists():
                continue
            payload = _json.loads(_p.read_text())
        except Exception:
            continue
        if payload.get("schema") == eb.SCHEMA and (payload.get("positions") or []):
            _acct = eb.account_id_of(_p)
            payload = dict(payload, _source=(f"{_acct}/{_p.name}" if _acct
                                             else _p.name))
            return payload
    return None


_C2_SNAPSHOT_PATH = _EB_DIR / "c2_positions.json"


@st.cache_data(ttl=300, show_spinner=False, max_entries=2)
def get_c2_snapshot(bucket: str) -> dict | None:
    """What the Collective2 model account holds — committed by the C2 publish
    workflow (``scripts/publish_c2.py --snapshot``). None until it has run."""
    import json as _json
    try:
        return _json.loads(_C2_SNAPSHOT_PATH.read_text())
    except (OSError, ValueError):
        return None


@st.cache_data(ttl=300, show_spinner=False, max_entries=2)
def get_c2_archive(bucket: str) -> list[dict]:
    """Every dated C2 positions snapshot (``c2_positions_archive/``), oldest
    first — spots positions C2 closed before its trade history caught up."""
    return ov.load_c2_snapshots()


def _c2_prices() -> dict:
    """Live/last price per sleeve for marking C2's open positions — only
    where C2 trades the sleeve's own ticker (a proxy such as IBIT for BTC is
    left unmarked rather than priced off the wrong instrument)."""
    return {r["key"]: r.get("last_close") for r in results
            if r.get("last_close") is not None}


@st.cache_data(ttl=300, show_spinner=False, max_entries=2)
def get_executed_archive(bucket: str) -> list[dict]:
    """Every archived execution run (live account first, else paper), newest
    first — the 🕰️ Historical tab picks the one standing on the chosen bar."""
    for _p in _EB_PATHS:
        try:
            recs = eb.archived_records(_p)
        except Exception:
            recs = []
        if recs:
            return recs
    return []


def _money(x, digits=0) -> str:
    """A signed dollar amount as ``+$1,234`` / ``−$1,234`` (— when unknown).

    Sign before the symbol so the minus reads at a glance, and a true minus
    (U+2212) rather than a hyphen so it lines up in the tabular figures."""
    if x is None:
        return "—"
    return f"{'+' if x >= 0 else '−'}${abs(x):,.{digits}f}"


def _no_tex(text: str) -> str:
    """Escape ``$`` for a PLAIN Streamlit markdown string (caption/markdown with
    no HTML).

    Two bare dollar amounts in one such string are read as a ``$…$`` LaTeX span
    and render as upside-down maths — so every money figure that reaches
    ``st.caption`` goes through here. Text inside HTML tags
    (``unsafe_allow_html=True``) is exempt: Streamlit passes it through as raw
    HTML, and an escape there would print a literal backslash."""
    return text.replace("$", "\\$")


def _pos_meta(key: str, meta_by_key: dict) -> dict:
    """Display metadata for an executed-book key: the live/snapshot row when the
    instrument is one this app trades, else a neutral fallback so an unknown
    holding (a manual buy, a retired sleeve) still renders instead of crashing."""
    row = meta_by_key.get(key) or {}
    am = ov.ASSET_META.get(key, {})
    return dict(
        emoji=row.get("emoji") or "📄",
        name=row.get("name") or am.get("name") or key,
        kind=row.get("kind") or am.get("kind") or "core",
        parent=row.get("parent") or key,
        accent=row.get("accent") or "#94a3b8",
        known=bool(row))


def _opened_line(r: dict, m: dict) -> str:
    """The card's "opened <date>" line: the date the SOURCE recorded — the
    executed book's (C2 / IBKR) own open date, or the walk-forward replay's
    engine entry date (the replay report carries it as ``opened``).  An
    executed-book position never borrows the engine's date: when the book
    has none the line says so."""
    d = r.get("opened")
    if not d:
        return ("🗓️ opened <span style='color:#94a3b8'>not available</span><br>")
    return f"🗓️ opened <b>{pd.Timestamp(d):%b %d, %Y}</b><br>"


def _render_current_positions(cp: dict, meta_by_key: dict, *,
                              mark_label: str, broker: str = "IBKR",
                              exiting: dict | None = None) -> None:
    """The executed book's holdings as per-instrument cards, grouped by parent
    signal — the same card grammar as *Live signal & positions* above, with the
    engine's entry bar swapped for the broker's average fill.

    ``mark_label`` names the price the P&L is marked at, for the captions;
    ``broker`` names the account the rows come from (IBKR or C2)."""
    rows = cp["rows"]
    if not rows:
        st.info("The execution report lists **no open positions** — the account "
                "is flat (or fully in cash) as of that run.")
        return

    k = st.columns(5)
    k[0].metric("Positions held", f"{cp['n']}")
    k[1].metric("Cost basis", f"${cp['cost']:,.0f}",
                help="Σ shares × IBKR average cost — what the account actually paid.")
    k[2].metric("Market value", f"${cp['value']:,.0f}",
                help=f"Σ shares × {mark_label}.")
    # delta_color stays "normal" in both directions: Streamlit already paints a
    # negative delta red, so flipping to "inverse" on a loss would render the
    # loss GREEN — the one colour a losing book must never be.
    k[3].metric("Open P&L", _money(cp["pnl"]),
                delta=(None if cp["pnl_pct"] is None else f"{cp['pnl_pct']:+.2f}%"),
                help="Marked-to-price minus cost basis on what is still held.")
    if cp["realized_known"]:
        k[4].metric("Realised this run", _money(cp["realized"]),
                    delta=f"total {_money(cp['total_pnl'])}", delta_color="off",
                    help="What this rebalance BANKED — the gain/loss on shares "
                         "it sold. A trim leaves the remaining shares' average "
                         "cost untouched, so without this the sold slice's "
                         "profit would simply vanish from the section. "
                         "**total** = open P&L + realised.")
    elif broker != "IBKR":
        k[4].metric("Realised this run", "—",
                    help=f"{broker} reports holdings and average fills only — "
                         "no per-run realised figure.")
    else:
        k[4].metric("Realised this run", "—",
                    help="Not recorded: this execution report predates the "
                         "`realized_pnl` field (or IBKR withheld it). Shown as "
                         "“—” rather than $0 — nobody asked, so nothing is "
                         "known either way. Runs from the next rebalance "
                         "onward carry it.")

    # group by parent signal, in the cockpit's canonical parent order, so the
    # cards line up with the section above; anything unknown trails at the end
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(_pos_meta(r["key"], meta_by_key)["parent"], []).append(r)
    order = [p for p in ov.PARENT_KEYS if p in groups]
    order += [p for p in groups if p not in order]

    for pk in order:
        grp = groups[pk]
        g_cost = sum(r["cost_basis"] for r in grp)
        g_pnl = sum(r["pnl"] for r in grp)
        g_pct = (g_pnl / abs(g_cost) * 100) if g_cost else None
        g_real = [r["realized"] for r in grp if r["realized"]]
        head = _pos_meta(grp[0]["key"], meta_by_key)
        gcol = C_BUY if g_pnl >= 0 else C_EXIT
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:10px;margin:10px 0 4px 0'>"
            f"<span style='font-size:16px;font-weight:800'>{head['emoji']} {pk}</span>"
            f"{_pill(_money(g_pnl) + ' open', gcol)}"
            + (_pill(_money(sum(g_real)) + " banked",
                     C_BUY if sum(g_real) >= 0 else C_EXIT) if g_real else "")
            + f"<span style='font-size:11px;color:#94a3b8'>"
            f"{len(grp)} holding{'s' if len(grp) != 1 else ''} · cost "
            f"${g_cost:,.0f} · P&amp;L {'—' if g_pct is None else f'{g_pct:+.2f}%'}"
            f"</span></div>", unsafe_allow_html=True)
        cards = st.columns(max(3, len(grp)))
        for i, r in enumerate(grp):
            m = _pos_meta(r["key"], meta_by_key)
            with cards[i % max(3, len(grp))]:
                rc = C_BUY if r["pnl"] >= 0 else C_EXIT
                px_s = f"${r['price']:,.2f}" if r["price"] else "—"
                d_s = ("" if r["dchg"] is None else
                       f" <b style='color:{C_BUY if r['dchg'] >= 0 else C_EXIT}'>"
                       f"{r['dchg']:+.1f}%</b>")
                body = [
                    f"<div style='border:1px solid #e2e8f0;border-left:5px solid {m['accent']};"
                    f"border-radius:9px;padding:9px 11px;margin-bottom:8px;background:#fff'>",
                    f"<div style='display:flex;justify-content:space-between;align-items:center'>"
                    f"<span style='font-weight:800;font-size:14px'>{r['key']}"
                    f"{_kind_badge(m['kind'])}</span>"
                    f"<span style='font-size:12px;color:#64748b'>{px_s}{d_s}</span></div>",
                    f"<div style='font-size:10px;color:#94a3b8;margin-bottom:4px'>"
                    f"{m['name']}{'' if r['symbol'] == r['key'] else f' · {broker} ' + str(r['symbol'])}"
                    f"</div>",
                    f"<div style='font-size:11.5px;line-height:1.5'>"
                    f"📍 <b>LONG</b> {r['shares']:,.0f} sh @ ${r['avg_cost']:,.2f} "
                    f"<span style='color:#94a3b8'>cost</span> · "
                    f"${r['cost_basis']:,.0f}<br>"
                    f"{_opened_line(r, m)}"
                    f"P&amp;L <b style='color:{rc}'>{_pct(r['pnl_pct'], 2)}</b> "
                    f"<b style='color:{rc}'>({_money(r['pnl'])})</b> · value "
                    f"${r['market_value']:,.0f}</div>",
                ]
                # a trim leaves avg_cost alone, so the line above is unchanged
                # by it — this is the only place the sold slice's profit shows
                if r["realized"]:
                    _rlc = C_BUY if r["realized"] >= 0 else C_EXIT
                    body.append(
                        f"<div style='font-size:11px;line-height:1.5;"
                        f"margin-top:2px'>💰 banked this run "
                        f"<b style='color:{_rlc}'>{_money(r['realized'], 2)}</b>"
                        f"<span style='color:#94a3b8'> · total "
                        f"{_money(r['pnl'] + r['realized'])}</span></div>")
                _ex = (exiting or {}).get(r["key"])
                if _ex:
                    body.append(
                        f"<div style='font-size:10.5px;font-weight:700;color:{C_EXIT};"
                        f"margin-top:2px'>🚪 EXITING — book {_ex['as_of']}: "
                        f"{_ex['decision']}; awaiting execution</div>")
                if r["price_src"] == "report":
                    body.append(
                        "<div style='font-size:10.5px;color:#d97706;margin-top:2px'>"
                        "⚠️ no live quote — marked at the price the execution "
                        "report carried.</div>")
                elif r["price_src"] == "none":
                    body.append(
                        "<div style='font-size:10.5px;color:#dc2626;margin-top:2px'>"
                        "⚠️ no price available — P&amp;L cannot be marked.</div>")
                if not m["known"]:
                    body.append(
                        "<div style='font-size:10.5px;color:#94a3b8;margin-top:2px'>"
                        "held in the account but not traded by any current "
                        "sleeve.</div>")
                body.append("</div>")
                st.markdown("".join(body), unsafe_allow_html=True)

    if cp["realized_known"]:
        _gap = (cp["realized_account"] or 0.0) - (cp["realized_positions"] or 0.0)
        st.caption(_no_tex(
            f"💰 **Realised this run {_money(cp['realized'], 2)}** — booked by "
            "the shares this rebalance SOLD. A tilt-driven trim sells part of a "
            "name and keeps the rest; IBKR leaves the remaining shares' average "
            "cost untouched, so the cards above just scale down with the share "
            "count and would otherwise lose the sold slice's profit entirely. "
            f"Open {_money(cp['pnl'])} + realised {_money(cp['realized'])} = "
            f"**{_money(cp['total_pnl'])}** total. Per trading session, not "
            "since inception — the executor reads it straight after its own "
            "rebalance, so it is that rebalance's result."
            + (f" Of it, {_money(_gap, 2)} came from names closed out entirely "
               "(no card above — IBKR drops a position the moment it hits zero "
               "shares); the rest is the trims you can see."
               if cp["realized_account"] is not None
               and cp["realized_positions"] is not None
               and abs(_gap) > 0.005 else "")))
    if cp["n_stale"]:
        st.caption(f"⚠️ {cp['n_stale']} of {cp['n']} holdings had no {mark_label} — "
                   "they are marked at the price the execution report itself "
                   "carried, so their P&L is as of that run, not now.")


# Lazy tabs: st.tabs normally builds all four bodies on every run, so each
# auto-refresh tick re-rendered ~1,000 lines of Historical / Backtesting /
# Methodology charts nobody was looking at.  With ``on_change="rerun"`` only
# the selected tab's body runs (``tab.open``); older Streamlit builds without
# the argument fall back to rendering every tab, as before.
_TAB_LABELS = ["🔴 Live — Decision Cockpit", "🕰️ Historical View",
               "📊 Combined Backtesting", "🧠 Strategy & Methodology"]
try:
    tab_live, tab_hist, tab_bt, tab_explain = st.tabs(
        _TAB_LABELS, on_change="rerun", key="overall_tabs")
except TypeError:
    tab_live, tab_hist, tab_bt, tab_explain = st.tabs(_TAB_LABELS)


def _tab_open(tab) -> bool:
    """False only for a tab known to be hidden (``.open`` is None when the
    tabs don't track state, so that renders as before)."""
    return getattr(tab, "open", None) is not False


# ══════════════════════════════════════════════════════════════════════════
# TAB 1 — LIVE DECISION COCKPIT
# ══════════════════════════════════════════════════════════════════════════
with tab_live:
    _auto = (f" · auto-refreshing every {_AUTOREFRESH_SECS}s"
             if (_AUTOREFRESH_ON and _n_spot) else
             (" · auto-refresh paused (idle) — click anything to resume"
              if (st_autorefresh is not None and _n_spot) else ""))
    # quotes the PRIMARY feed could not serve, filled by a backup provider —
    # named here (and under the price itself) so a fallback price is never
    # mistaken for Yahoo's, and a quietly-degraded feed stays visible
    _bk = ov.backup_quote_keys(_spot)
    _bk_note = (" · <span style='color:#d97706'>⚠️ "
                + ", ".join(f"{k} via {s}" for k, s in _bk)
                + " (primary quote feed unavailable for "
                + ("that name" if len(_bk) == 1 else "those names") + ")</span>"
                ) if _bk else ""
    _px_note = ((f" · <span style='color:#16a34a'>● prices live (spot, {_n_spot}/{N_ALL})</span>"
                 f"{_auto}{_bk_note}")
                if _n_spot else " · <span style='color:#dc2626'>spot quote unavailable — showing last bar</span>")
    st.markdown(f"#### Signals as of **{as_of.strftime('%b %d, %Y')}** (daily close) · "
                f"generated **{signals_updated.strftime('%b %d, %Y %I:%M %p %Z')}** · "
                f"{len(results)} instruments across {len(parents)} signals{_px_note}",
                unsafe_allow_html=True)
    st.caption(f"🕒 Signals last updated **{signals_updated.strftime('%b %d, %Y at %I:%M:%S %p %Z')}** — "
               f"loaded from the daily precomputed build when it is current, else recomputed "
               f"live (~30 min cache) — **Refresh now** in the sidebar forces a refetch.")

    # per-asset-class signal closes + the audit verdict, matching 🕵️ Daily Audit
    _btc_row = next((r for r in _AUDIT["rows"] if r["asset_class"] == "crypto"), None)
    _eq_row = next((r for r in _AUDIT["rows"] if r["asset_class"] == "us_equity"), None)
    _aud_ico = "✅ audit PASSED — all signals fresh" if _AUDIT["passed"] else \
               f"🚨 audit FAILED — stale: {', '.join(_AUDIT['stale_apps'])}"
    st.caption(
        ("₿ Bitcoin signals from the close of "
         f"**{_btc_row['actual_close']}**" if _btc_row else "") +
        (" · " if _btc_row and _eq_row else "") +
        ("📈 Equity-app signals from the close of "
         f"**{_eq_row['actual_close']}**" if _eq_row else "") +
        f" · {_aud_ico} (checked {_AUDIT['checked_at_ct']})")
    with st.expander("🕵️ Signal-freshness audit — per-app closing bars", expanded=not _AUDIT["passed"]):
        _adf = pd.DataFrame([
            dict(App=r["app"],
                 Instruments=", ".join(r["instruments"]),
                 **{"Signals from close of": r["actual_close"],
                    "Freshest possible close": r["expected_close"],
                    "Status": "✅ Fresh" if r["fresh"] else f"🚨 STALE ({r['age_days']}d behind)"})
            for r in _AUDIT["rows"]])
        st.dataframe(_adf, use_container_width=True, hide_index=True)
        st.caption("The same audit gates the scheduled once-daily publish "
                   "(≈7:15 AM CT): the audit runs ONCE, the Overall strategy "
                   "recomputes only after every app's signals pass this check, "
                   "and the Target Book is then published immediately — and "
                   "stays frozen until the next morning. See the 🕵️ **Daily "
                   "Audit** app for the full trail.")

    # ── risk-profile switch — decide and trade accordingly ──────────────
    pcomp = {r["name"]: r for r in get_profile_comparison(_bucket())}
    rp = st.columns([1.15, 2])
    with rp[0]:
        st.radio("⚙️ **Risk profile**", UI_PROFILES,
                 key="overall_risk_profile", horizontal=True)
        st.caption(ov.RISK_PROFILES[_profile]["blurb"])
    with rp[1]:
        cells = []
        for name in UI_PROFILES:
            r = pcomp.get(name)
            if not r:
                continue
            on = name == _profile
            cells.append(
                f"<div style='flex:1;border:2px solid {'#2563eb' if on else '#e2e8f0'};"
                f"background:{'#eff6ff' if on else '#fff'};border-radius:9px;"
                f"padding:7px 10px;min-width:120px'>"
                f"<div style='font-size:12px;font-weight:800;color:#1e293b'>{name}"
                f"{' ◄ active' if on else ''}</div>"
                f"<div style='font-size:12px;margin-top:2px'>ret "
                f"<b style='color:{C_BUY}'>{r['total_ret']*100:,.0f}%</b> · "
                f"CAGR <b style='color:{C_BUY}'>{r['cagr']*100:.0f}%</b> · "
                f"dd <b style='color:{C_EXIT}'>{r['mdd']*100:.0f}%</b> · "
                f"Sharpe <b>{r['sharpe']:.2f}</b></div></div>")
        st.markdown(
            "<div style='display:flex;gap:8px;align-items:stretch'>" + "".join(cells) + "</div>",
            unsafe_allow_html=True)
        # period behind the ret/CAGR/dd/Sharpe figures above — the end date rolls
        # forward automatically as each new daily close lands in the data
        _per0, _per1 = _PF["rets"].index[0], _PF["rets"].index[-1]
        st.caption(f"📅 Figures computed over **{_per0.strftime('%b %d, %Y')} → "
                   f"{_per1.strftime('%b %d, %Y')}** — end date advances daily "
                   f"with each new close.")
    st.markdown("")

    invested = 1.0 - gate.get("idle", gate["sata"])
    k = st.columns(6)
    k[0].metric("Positions open", f"{gate['n_active']}")
    k[1].metric("Open today", f"{gate['n_open']}",
                delta="new entries" if gate["n_open"] else None)
    k[2].metric("Close today", f"{gate['n_close']}",
                delta="exit signal" if gate["n_close"] else None, delta_color="inverse")
    k[3].metric("Target in risk assets", f"{invested*100:.0f}%")
    k[4].metric("Target in SATA", f"{gate['sata']*100:.0f}%",
                help=f"{gate['sata_info']['name']} — idle cash parked at "
                     f"~{gate['sata_info']['annual_rate']*100:.0f}% yield"
                     + (f", capped at {gate['sata_cap']*100:.0f}% of the book "
                        "(Strategy Logic V2)." if gate.get("sata_cap") is not None
                        else "."))
    k[5].metric("Target in cash", f"{gate.get('cash', 0.0)*100:.0f}%",
                help="Idle capital above the SATA cap stays in cash earning 0% "
                     "(Strategy Logic V2)." if gate.get("sata_cap") is not None
                else "No SATA cap under this strategy generation — idle capital "
                     "is all SATA.")

    # live-adjusted allocation (drops MA instruments whose live price is below the
    # trend filter → they exit next bar) — used by the action table's Live target
    # columns and by the "Recommended Live Possible Targetbook" pie below.
    # include_entries flags fresh
    # buys that would open into an already-broken trend as well as current holds.
    _live_exits = ov.live_exit_keys(results, _spot, include_entries=True)
    # mirror set for likely ENTRIES: flat names with no committed buy whose live
    # price now satisfies the trend's real long condition — if it holds into the
    # close they signal today and open next bar. Flags rows green in the action
    # table AND is force-funded into the Recommended Live Possible Targetbook
    # (force_entry below), so the live book reflects the possible target book
    # the live prices point to — entries and exits alike. The published Current
    # Targetbook still never carries a signal before it commits at the close.
    _live_entries = ov.live_entry_keys(results, _spot)

    def _load_published_book(*paths: Path) -> dict | None:
        """First readable published-book payload among *paths* (None if none)."""
        import json as _json
        for _p in paths:
            try:
                if _p.exists():
                    return _json.loads(_p.read_text())
            except Exception:
                continue
        return None

    def _book_alloc(payload: dict) -> tuple[dict, float]:
        """(risk_weights, idle_weight) from a published book — paper and live books park
        idle capital as a SATA weight (older paper books as cash_weight)."""
        w = {k: float(v) for k, v in (payload.get("weights") or {}).items()}
        idle = w.pop("SATA", 0.0) + float(payload.get("cash_weight") or 0.0)
        return w, idle

    def _book_idle_split(payload: dict, idle: float) -> tuple[float, float]:
        """``(sata, cash)`` of a published book's idle capital: SATA up to the
        book's own stamped ``sata_cap`` (V2), the excess cash; a book published
        before the cap carries none, so all of it is SATA."""
        return ov.split_idle(idle, (payload or {}).get("sata_cap"))

    # published books loaded BEFORE the live gate: the closed-market freeze
    # below pins the weekend/holiday live recommendation to the current book
    _TB_DIR = _REPO_ROOT / "data" / "overall"
    _prev_book = _load_published_book(_TB_DIR / "target_book_live_prev.json",
                                      _TB_DIR / "target_book_prev.json")
    _cur_book = _load_published_book(_TB_DIR / "target_book_live.json",
                                     _TB_DIR / "target_book.json")

    try:
        gate_live = ov.signal_gated_allocation(
            results, opt["optimal"]["weights"], caps=ov.caps_for(_profile),
            force_exit=_live_exits, force_entry=_live_entries,
            prev_weights=ov.load_published_book_weights(),
            cluster_mix=ov.cluster_mix_for(_profile),
            adds_only_cluster=ov.cluster_adds_band_for(_profile),
            sata_cap=ov.sata_cap_for())
        # weekend / holiday guard: on days the US market is closed, the daily
        # tilt must not re-size sleeves whose signal apps got no new bar (the
        # cross-set priority normalisation would let the crypto sleeves' fresh
        # weekend bars move every stale sleeve's weight).  Pin the live book
        # to the published Current Targetbook — only committed signal changes
        # (the BTC/ETH apps' bars close every day) can move it.
        if _cur_book:
            gate_live = ov.apply_closed_market_freeze(
                gate_live, _book_alloc(_cur_book)[0])
    except Exception:
        gate_live = gate

    # ── 1. TARGETBOOKS — previous & current (as published) vs live view ──
    st.markdown("### 📐 Targetbooks — published vs live recommendation")
    st.caption("**Previously Traded Targetbook** = the book published on "
               "the **last US trading day** before today (the one the IBKR "
               "executor last traded) — normally yesterday's, but after a "
               "weekend or market holiday it is **Friday's** (or the "
               "pre-holiday day's): books published on non-trading days are "
               "never traded, so they never enter this slot. Its BTC · MSTR · "
               "MSTU · ETH come from that day's 7:00 AM CT bar close, all "
               "other tickers from the market close before it. An intraday "
               "re-publish never replaces it: the prev slot only rolls "
               "forward at the first publish of a new day. "
               "**Current Targetbook** = the *officially published* book the "
               "IBKR executor trades — its data basis is pinned to the "
               "morning **7:15 AM CT anchor**: all tickers as of the market "
               "close **before** that anchor (yesterday's 4:00 PM ET close) "
               "and BTC · MSTR · MSTU · ETH as of the day's **7:00 AM CT bar "
               "close** (each donut's caption shows the exact dates). Signal "
               "changes after today's market close appear ONLY in the "
               "Recommended Live Possible Targetbook until tomorrow's "
               "7:15 AM CT publish — the Current Targetbook never moves on "
               "them, even on a manual 🚀 re-publish. It is published **once** daily at "
               "≈7:15 AM CT (right after the daily audit) and does **not** "
               "change during the day — only the 🚀 **Publish new target "
               "book** button in the 📋 Target Book app (or a manual workflow "
               "run) replaces it. **Recommended Live Possible Targetbook** = "
               "the possible target book **today's live prices point to**: "
               "committed signals re-run with each asset's live price as the "
               "provisional close — a held name whose live price breaks its "
               "trend is dropped, and a flat name whose live price satisfies "
               "its entry condition is funded as a likely entry. It can drift "
               "through the day because today's market bar and BTC bar have "
               "not closed yet.")
    # (_live_exits / gate_live computed above, before the action table)

    def _alloc_donut(alloc: dict, sata: float, title: str, cash: float = 0.0):
        labels, vals, colors = [], [], []
        for kk, vv in sorted(alloc.items(), key=lambda x: -x[1]):
            if vv <= 0.0005:
                continue
            meta = by_key.get(kk) or ov.ASSET_META.get(kk, {})
            tag = {"lev": " 2×", "beta": " β"}.get(meta.get("kind"), "")
            labels.append(f"{kk}{tag}"); vals.append(vv * 100)
            colors.append(meta.get("accent") or "#94a3b8")
        if sata > 0.005:
            labels.append("SATA"); vals.append(sata * 100); colors.append("#334155")
        if cash > 0.005:                      # V2: idle capital above the SATA cap
            labels.append("Cash"); vals.append(cash * 100); colors.append("#cbd5e1")
        if not vals:
            labels, vals, colors = ["SATA"], [100.0], ["#334155"]
        fig = go.Figure(go.Pie(labels=labels, values=vals, hole=0.58,
                               marker=dict(colors=colors,
                                           line=dict(color="#fff", width=1)),
                               sort=False, textinfo="label+percent", textfont_size=11,
                               hovertemplate="%{label}: %{value:.1f}%<extra></extra>"))
        fig.update_layout(title=dict(text=title, font_size=14), showlegend=False,
                          height=320, margin=dict(t=40, b=10, l=10, r=10))
        return fig

    def _book_close_caption(payload: dict) -> str:
        """Explicit close DATES a published book is built from.  Prefers the
        book's own signature-covered ``signal_basis`` stamp (written by the
        publisher); legacy books fall back to deriving the basis from their
        publish day's 7:15-AM-CT anchor — NOT from the wall-clock publish
        moment, since the basis is pinned to the anchor even for a late or
        manual publish."""
        try:
            basis = payload.get("signal_basis") or {}
            if basis.get("equity_close") and basis.get("btc_bar_close_utc"):
                eq_d = pd.Timestamp(basis["equity_close"])
                btc_cm = pd.Timestamp(basis["btc_bar_close_utc"])
            else:
                gen = payload.get("generated_at_utc")
                if not gen:
                    return ""
                anchor = fr.publish_anchor_ct(gen)
                eq_d = fr.expected_equity_asof(anchor)
                btc_cm = fr.close_moment("crypto", fr.expected_crypto_asof(anchor))
            eq = eq_d.strftime("%b %d, %Y")
            btc = (btc_cm.tz_convert("America/Chicago")
                   .strftime("%b %d, %Y, %I:%M %p %Z").replace(" 0", " "))
        except Exception:
            return ""
        return (f"Other tickers as of market close **{eq}** · BTC · MSTR · "
                f"MSTU · ETH as of bar close **{btc}**")

    # (_prev_book / _cur_book loaded above, before the live gate)
    # Today's-publish-pending notice: past the 7:15-AM-CT anchor but the newest
    # published book still predates it (GitHub cron fires routinely arrive
    # late), the donuts below are necessarily YESTERDAY's books — say so
    # instead of letting them read as silently stuck.
    if _cur_book and fr.publish_pending(_cur_book.get("generated_at_utc")):
        st.warning(
            "⏳ **Today's ≈7:15 AM CT publish hasn't landed yet** — the "
            "Previously Traded / Current Targetbooks below are still **yesterday's** "
            "books. GitHub's scheduler often delivers the publish cycle late; "
            "the donuts roll forward automatically once today's book commits. "
            "To publish right now, use the 🚀 button in the 📋 Target Book "
            "app (or run the *Publish target book* workflow manually).")

    ac = st.columns([1, 1, 1])
    with ac[0]:
        if _prev_book:
            _pw, _pidle = _book_alloc(_prev_book)
            _ps, _pc = _book_idle_split(_prev_book, _pidle)
            st.plotly_chart(_alloc_donut(_pw, _ps, "Previously Traded Targetbook",
                                         cash=_pc),
                            use_container_width=True)
            st.caption(f"Last trading day's published book, as traded — "
                       f"{_book_close_caption(_prev_book)} · profile "
                       f"**{_prev_book.get('profile', '—')}** · published "
                       f"**{fr.fmt_ct(_prev_book.get('generated_at_utc'))}**")
        else:
            st.info("**Previously Traded Targetbook** — none recorded yet. "
                    "It appears "
                    "after the next publish rotates the current book out "
                    "(`target_book*_prev.json`).")
    with ac[1]:
        if _cur_book:
            _cw, _cidle = _book_alloc(_cur_book)
            _cs, _cc_ = _book_idle_split(_cur_book, _cidle)
            st.plotly_chart(_alloc_donut(_cw, _cs, "Current Targetbook", cash=_cc_),
                            use_container_width=True)
            st.caption(f"{_book_close_caption(_cur_book)} — committed closes "
                       f"only · "
                       f"profile **{_cur_book.get('profile', '—')}** · published "
                       f"**{fr.fmt_ct(_cur_book.get('generated_at_utc'))}** · "
                       f"frozen until the next 7:15 AM CT publish (or a manual "
                       f"🚀 publish).")
        else:
            st.info("**Current Targetbook** — no published book found "
                    "(`data/overall/target_book*.json`). Run the **Publish "
                    "target book** workflow or the 🚀 button in the 📋 Target "
                    "Book app.")
    with ac[2]:
        st.plotly_chart(_alloc_donut(gate_live["target"], gate_live["sata"],
                                     "Recommended Live Possible Targetbook",
                                     cash=gate_live.get("cash", 0.0)),
                        use_container_width=True)
        st.caption("⚡ Live recommendation — the possible Targetbook **today's "
                   "live prices point to**; **could change** until today's "
                   "market-day bar (4:00 PM ET) and BTC bar (7:00 AM CT "
                   "tomorrow) close; it becomes official only when published "
                   "as a Targetbook."
                   + (" **Live-adjusted:** pending exits removed." if _live_exits
                      else " No pending live exits.")
                   + (" **Likely live entries funded:** "
                      + ", ".join(sorted(_live_entries)) + "."
                      if _live_entries else ""))
    _cc = float(gate_live.get("cluster_cap") or 0.0)
    if _cc:
        _clw = sorted(((c, w) for c, w in (gate_live.get("clusters") or {}).items()
                       if w > 0.0005), key=lambda x: -x[1])
        st.caption(f"⚙️ **Strategy Logic V2 parent-cluster cap {_cc*100:.0f}%** — "
                   "sleeves that trade one parent signal (XLE → XOP/ERX, GLDM → UGL, "
                   "SOXX → SOXL, GDX → NUGT, BTC → MSTR/MSTU/ETH) never exceed it "
                   "combined, so one signal's exit can never be most of the book. "
                   "Live book by cluster: "
                   + (" · ".join(f"**{c}** {w*100:.0f}%" for c, w in _clw) if _clw
                      else "all SATA") + ".")
    _cmix = (gate_live.get("cluster_mix") or {}).get("BTC")
    if _cmix:
        st.caption("🪙 **Balanced crypto-cluster split** — the BTC cluster's weight is "
                   "divided by a fixed split instead of the tilt's: "
                   + " · ".join(f"**{k}** {v*100:.0f}%" for k, v in
                                sorted(_cmix.items(), key=lambda kv: -kv[1]))
                   + " of the cluster (at the 30% cap: "
                   + " · ".join(f"{k} {v*ov.CLUSTER_CAP*100:.1f}%" for k, v in
                                sorted(_cmix.items(), key=lambda kv: -kv[1]))
                   + " of the book). Entries are sized at the split. "
                   + ("The crypto cluster may **add** after entry (adds-only band 0 — it "
                      "grows whenever its target rises and is never trimmed by the tilt; the "
                      "30% cap still binds)." if gate_live.get("adds_only_cluster")
                      else "Held names keep their weight (adds-only)."))
    _frz = gate_live.get("freeze")
    if _frz:
        st.info("🧊 **US market closed today** (weekend/holiday) — the "
                "Recommended Live book is **pinned to the published Current "
                "Targetbook**. Sleeves whose signal apps got no new bar keep "
                "their published weight exactly; only **committed signal "
                "changes and live-price signals** from apps whose asset still "
                "trades today (the ₿ BTC and ⟠ ETH apps — 7:00 AM CT bar, "
                "every day) can move the book. No daily-tilt re-sizing of "
                "positions that cannot trade. "
                + (f"Dropped on signal: **{', '.join(_frz['closed'])}**. "
                   if _frz["closed"] else "")
                + (f"Opened on signal: **{', '.join(_frz['opened'])}**. "
                   if _frz["opened"] else "")
                + ("Today: no signal changes — the live book equals the "
                   "published book." if not (_frz["closed"] or _frz["opened"])
                   else ""))
    if _live_exits:
        st.warning("⚠️ **Live-adjusted:** " + ", ".join(sorted(_live_exits)) +
                   " " + ("is" if len(_live_exits) == 1 else "are") +
                   " signalling long off the last close but the **live price is now "
                   "below the trend filter**, so " +
                   ("it" if len(_live_exits) == 1 else "they") +
                   " won't hold — " + ("it exits" if len(_live_exits) == 1
                                        else "they exit") +
                   " on the next bar. The **Recommended Live Possible "
                   "Targetbook** pie removes "
                   + ("it" if len(_live_exits) == 1 else "them") +
                   " and reallocates to the survivors and SATA.")
    else:
        st.caption("No held position's live price is below its trend filter — "
                   + ("aside from the likely live entries it funds (below), the "
                      if _live_entries else "the ")
                   + "**Recommended Live Possible Targetbook** matches the book "
                   "today's committed signals would publish.")
    if _live_entries:
        st.success("🟢 **Likely entries:** " + ", ".join(sorted(_live_entries)) +
                   " " + ("is" if len(_live_entries) == 1 else "are") +
                   " flat off the last close but the **live price now satisfies "
                   "the entry condition** (trend filter crossed, or a divergence "
                   "app's entry gate firing on the live bar) — if it holds into "
                   "the close, the signal fires today and " +
                   ("it enters" if len(_live_entries) == 1 else "they enter") +
                   " on the next bar. Flagged green in the action plan below and "
                   "**funded in the Recommended Live Possible Targetbook** at " +
                   ("its" if len(_live_entries) == 1 else "their") +
                   " priority-tilted size, so the pie shows the possible book "
                   "today's live prices point to. The **published Current "
                   "Targetbook never pre-funds** a signal before it commits at "
                   "the close.")
    # The published book's per-key rows — the source of every book-vs-engine
    # reconciliation from here down (the action plan pins its Action / Signal /
    # Priority cells to them, and the callouts below name where book and engine
    # part company in either direction).
    _book_actions = {a["key"]: a
                     for a in ((_cur_book.get("actions") or []) if _cur_book else [])
                     if a.get("key")}
    _book_act_now = {k: x.get("action") for k, x in _book_actions.items()}
    # committed entries the frozen morning book predates: the ENGINE's latest
    # close fired the buy (action OPEN) but the published book still records a
    # different action — the signal committed after the morning publish (e.g. a
    # divergence pure-regime buy at today's close). The action table flags the
    # row green; say it here too so it isn't lost behind the book-pinned pill.
    # A sleeve the book already HOLDS is not a new entry: the engine exited it
    # at today's close (typically its fixed stop) with the buy signal still
    # live, so it re-enters next bar — net, the position is kept.
    _held_reentries = ov.book_held_reentries(_cur_book, gate)
    _new_commits = sorted(
        a["key"] for a in gate["actions"]
        if a["action"] == "OPEN" and not a["in_pos"]
        and _book_act_now.get(a["key"]) not in (None, "OPEN")
        and a["key"] not in _held_reentries)
    if _new_commits:
        st.success("🟢 **New committed " +
                   ("entry" if len(_new_commits) == 1 else "entries") +
                   ":** " + ", ".join(_new_commits) + " — the buy signal "
                   "**fired at today's close**, after the morning publish, so "
                   "the frozen Current Targetbook doesn't carry it yet. " +
                   ("It enters" if len(_new_commits) == 1 else "They enter") +
                   " on the **next bar** and " +
                   ("gets" if len(_new_commits) == 1 else "get") +
                   " funded at the next ≈7:15 AM CT publish (or a manual 🚀 "
                   "publish).")
    if _held_reentries:
        _one = len(_held_reentries) == 1
        st.info("🔁 **Exit + re-entry:** " + ", ".join(_held_reentries) +
                " — the Current Targetbook holds " + ("it" if _one else "them") +
                ", but the strategy exited at today's close (typically its "
                "fixed stop) while the buy signal is still live, so " +
                ("it re-enters" if _one else "they re-enter") +
                " on the **next bar**. Net: the position is **kept** — no "
                "trade — and the strategy's entry price and stop level reset.")

    # …and the mismatch that is NOT a lifecycle lag: an instruction the frozen
    # book carries that today's engine cannot derive from the same as-of bar,
    # because the publish ran on a different data vintage (a provider session
    # served at publish time and dropped from the pinned snapshot afterwards
    # flips a hair-trigger signature — see overall_core.book_phantom_actions).
    # The book-pinned pill stays as published (it is what the executor traded),
    # so this has to be called out or the plan silently contradicts the source
    # app's banner. The action table flags the row amber; say it here too, since
    # the plan expander is collapsed by default.
    _phantom = ov.book_phantom_actions(_cur_book, gate, _live_exits, _live_entries)
    _phantom_keys = _phantom["exits"] + _phantom["entries"]
    if _phantom_keys:
        _pw = []
        if _phantom["exits"]:
            _pw.append("**" + ", ".join(_phantom["exits"]) + "** — the book says "
                       "**close**, but the position is still held and no exit "
                       "signal (committed or live) is active today")
        if _phantom["entries"]:
            _pw.append("**" + ", ".join(_phantom["entries"]) + "** — the book says "
                       "**open**, but the sleeve is flat with no entry signal today")
        st.warning(
            "⚠️ **Published book disagrees with today's signals:** " +
            "; ".join(_pw) + ". Both books cover the same last completed bar, so "
            "this is not the usual publish-lag — the ≈7:15 AM CT publish ran on a "
            "different data vintage than the pinned snapshot the apps read now "
            "(a provider dropping a completed session re-links a break streak and "
            "can flip a signature such as D3 exhaustion). **Trust the source "
            "app's banner**, not the pinned pill: the affected rows below keep "
            "their published Action / Signal cells but carry an amber flag with "
            "today's engine read. The next publish re-derives the book from the "
            "current dataset.")

    # ── 1b. USER INCLUDE / EXCLUDE overlay on the live-adjusted book ─────
    # Same control as the 📋 Target Book viewer: untick a position and its weight
    # moves to SATA (idle cash), NOT to the other names. The rebalancing-moves and
    # target below then reflect the user's selection; with nothing excluded the
    # result is identical to the pure live-adjusted book.
    _lt = dict(gate_live["target"])
    _sel_included = set(_lt)
    if _lt:
        with st.expander("🎛️ Adjust the recommended book — include / exclude positions"):
            st.caption("Untick a position to drop it; its weight moves to **SATA** "
                       "(idle cash), not to the other names.")
            _sel_df = pd.DataFrame([
                dict(Include=True, Signal=kk, Instrument=_meta_of(kk)["name"],
                     Weight=_lt[kk] * 100)
                for kk in sorted(_lt, key=lambda x: -_lt[x])])
            _edited = st.data_editor(
                _sel_df, hide_index=True, use_container_width=True,
                key="overall_live_include",
                disabled=["Signal", "Instrument", "Weight"],
                column_config={
                    "Include": st.column_config.CheckboxColumn("Include", default=True),
                    "Weight": st.column_config.NumberColumn("Weight %", format="%.1f%%")})
            _sel_included = set(_edited.loc[_edited["Include"], "Signal"])

    # apply the selection (excluded weight → SATA); identity when nothing excluded
    _adj_target, _adj_sata, _excluded, _adj_dep, _adj_moved = ov.adjust_for_selection(
        _lt, gate_live["sata"], _sel_included)
    if _excluded:
        _pv_sel = st.session_state.get("overall_portfolio_value", 100000.0)
        st.info(f"Excluded **{', '.join(sorted(_excluded))}** → moved "
                f"**{_adj_moved*100:.1f}%** (${_adj_moved*_pv_sel:,.0f}) to SATA. "
                f"Deployed {_adj_dep*100:.0f}% · SATA {_adj_sata*100:.0f}%.")
        ac2 = st.columns([1, 1, 1])
        _adj_s, _adj_c = ov.split_idle(_adj_sata, gate_live.get("sata_cap"))
        ac2[1].plotly_chart(_alloc_donut(_adj_target, _adj_s,
                            "Recommended Live (your selection)", cash=_adj_c),
                            use_container_width=True)

    # ── BASELINE — the book actually in force ────────────────────────────
    # These moves must be the trades that take you from what you HOLD to the
    # recommended target, so the "from" side has to be the *published* Current
    # Targetbook — the artifact the IBKR executor trades and the middle donut
    # draws.  It used to be ``gate["current"]``, which is a different thing: the
    # engine's synthetic "what we hold now" (optimal base weights over the
    # in-position names, water-filled to caps, with NO priority tilt).  That
    # construct is neither what was published nor what is held, so the line
    # contradicted the donut right above it — e.g. it showed REMX 17% and OIH 15%
    # while the published book held REMX 0.3% and OIH 18.0%.
    # Fall back to the synthetic book only when nothing has been published yet.
    if _cur_book:
        _base_w, _base_idle = _book_alloc(_cur_book)
        _base_src = "published Current Targetbook"
    else:
        _base_w, _base_idle = dict(gate["current"]), gate["sata_now"]
        _base_src = "current holdings (nothing published yet)"
    _moves_label = (f"{_base_src} → your selection" if _excluded
                    else f"{_base_src} → live-adjusted target")

    # One collapsible box holds both rebalancing views: the trades that take the
    # book in force to the recommended target, and the prev → current published
    # comparison with the optimizer's rationale.
    with st.expander("🔁 **Rebalancing moves**", expanded=False):
        st.markdown(f"**{_moves_label}**")
        moves = []

        # Rounding-consistent deltas + retired-key handling live in the core so
        # they are unit-tested; this loop only renders them.
        for _mv in ov.rebalancing_moves(_base_w, _base_idle, _adj_target, _adj_sata):
            _kk, _d = _mv["key"], _mv["delta_pct"]
            if _kk == "SATA":
                _label, _badge = "💵 <b>SATA</b>", ""
                _col = C_EXIT if _d > 0 else C_BUY  # more idle cash = de-risking
            else:
                # A book published before a universe change can name an
                # instrument the live universe no longer trades (an ETHA-era
                # book after the ETH swap); it still belongs here, since the
                # action is to sell it to 0.
                _meta = by_key.get(_kk)
                _badge = _kind_badge(_meta["kind"]) if _meta else ""
                _label = (f"<b>{_kk}</b>" if _meta else
                          f"<b>{_kk}</b><span style='font-size:10px;color:#94a3b8'>"
                          f" (retired)</span>")
                _col = C_BUY if _d > 0 else C_EXIT
            moves.append(
                f"<span style='font-size:13px;margin-right:16px;white-space:nowrap'>"
                f"{_label}{_badge} {_mv['from_pct']:.0f}% → {_mv['to_pct']:.0f}% "
                f"<span style='color:{_col};font-weight:700'>"
                f"{'▲' if _d > 0 else '▼'}{abs(_d):.0f}pt</span></span>")
        st.markdown("".join(moves) if moves
                    else "_Book already at target — no rebalancing needed._",
                    unsafe_allow_html=True)

        # ── prev → current published books: what changed at the last publish &
        # why. Same donut-to-donut comparison the two left pies invite, with the
        # optimizer's rationale spelled out per move. Reasons come from the two
        # published payloads themselves (recorded decisions + priority scores),
        # not a live recomputation — see ov.book_move_reasons.
        if _prev_book and _cur_book:
            st.markdown("---")
            st.markdown(f"**Previously Traded → Current Targetbook** "
                        f"(as-of {_prev_book.get('as_of', '—')} → "
                        f"{_cur_book.get('as_of', '—')}: why the optimizer moved)")
            st.caption("Each published book's weights are the optimal base "
                       "blend tilted by that morning's **entry-priority** score "
                       "(live momentum · macro sentiment · back-tested win-rate "
                       "· risk-adjusted edge), then **water-filled** to the "
                       "per-instrument caps — under Strategy Logic V2 a held "
                       "sleeve is never trimmed by that tilt (adds-only) and "
                       "the sleeves sharing one parent signal never exceed "
                       f"**{ov.CLUSTER_CAP*100:.0f}%** of the book combined "
                       "(parent-cluster cap) — with the undeployable residual "
                       "parked in **SATA**. So a weight only moves between two "
                       "publishes because a **signal fired** (fresh entry), a "
                       "**signal died** (exit / trend break / retired from the "
                       "universe), or the **priority tilt drifted** and the "
                       "water-fill re-spread the difference across the uncapped "
                       "names. Sub-point moves are omitted, matching the moves "
                       "line above.")
            _bm_rows = []
            for _mv in ov.book_move_reasons(_prev_book, _cur_book):
                _kk, _d = _mv["key"], _mv["delta_pct"]
                if _kk == "SATA":
                    _label, _badge = "💵 <b>SATA</b>", ""
                    _col = C_EXIT if _d > 0 else C_BUY
                else:
                    _meta = by_key.get(_kk)
                    _badge = _kind_badge(_meta["kind"]) if _meta else ""
                    _label = (f"<b>{_kk}</b>" if _meta else
                              f"<b>{_kk}</b><span style='font-size:10px;"
                              f"color:#94a3b8'> (retired)</span>")
                    _col = C_BUY if _d > 0 else C_EXIT
                _bm_rows.append(
                    f"<div style='font-size:13px;margin:4px 0'>"
                    f"{_label}{_badge} {_mv['from_pct']:.0f}% → "
                    f"{_mv['to_pct']:.0f}% "
                    f"<span style='color:{_col};font-weight:700'>"
                    f"{'▲' if _d > 0 else '▼'}{abs(_d):.0f}pt</span>"
                    f"<span style='color:#64748b'> — {_mv['reason']}</span>"
                    f"</div>")
            st.markdown("".join(_bm_rows) if _bm_rows else
                        "_No whole-point moves — the optimizer kept the "
                        "current book essentially unchanged from the previous "
                        "one (signals and priority tilts barely drifted)._",
                        unsafe_allow_html=True)

    st.markdown("---")

    # ── 2. TODAY'S ACTION PLAN ──────────────────────────────────────────
    # The "Target % / $ (Last bar)" columns show the book the IBKR executor
    # actually TRADED on the previous business day — the *Previously Traded
    # Targetbook* donut (``target_book*_prev.json``, rotated in only from a
    # US trading day, so on a Monday it is Friday's book).  They must be a
    # published, frozen book, never ``gate["target"]`` (the engine's re-run,
    # whose priority tilt blends live momentum/sentiment and drifts through
    # the day).  Fall back to the Current Targetbook when no previous book has
    # been rotated in yet, and to the engine's committed target only when
    # nothing has been published at all.
    if _prev_book:
        _committed_w, _committed_idle = _book_alloc(_prev_book)
    elif _cur_book:
        _committed_w, _committed_idle = _book_alloc(_cur_book)
    else:
        _committed_w, _committed_idle = None, None
    # Action / Signal / Priority must be pinned to the published book for the
    # same reason: ``gate["actions"]`` is the cockpit's ~30-min engine re-run,
    # whose entry-priority tilt blends LIVE momentum and sentiment — so those
    # cells (and the priority ranking) drifted through the day alongside the
    # Recommended Live Possible Targetbook and contradicted the frozen book.
    # The published payload records each instrument's action, decision and
    # priority at publish time; keys the book doesn't carry (an instrument
    # added since the last publish) fall back to the live engine's cells.
    # (``_book_actions`` is built with the other book-vs-engine reconciliations,
    # above the live gate's callouts.)
    _plan_actions = gate["actions"]
    if _book_actions:
        _book_rank = {k: i for i, k in enumerate(_book_actions)}
        _plan_actions = sorted(gate["actions"],
                               key=lambda a: _book_rank.get(a["key"], len(_book_rank)))
    with st.expander("🎯 **Today's action plan**", expanded=False):
        _pv_cols = st.columns([1, 2])
        with _pv_cols[0]:
            portfolio_value = st.number_input(
                "💼 Portfolio value ($)", min_value=0.0, value=100000.0, step=1000.0,
                format="%.0f", key="overall_portfolio_value",
                help="Target $ per instrument = target % × this value.")
        def _expected_bar(anchor):
            """The newest bar this INSTRUMENT's own market can have closed — the
            same expectation the freshness audit judges signals against, reused
            here to date-check the price basis itself.  Keyed on the bar's
            anchor rather than the parent app, so the BTC app's equity siblings
            (MSTR/MSTU, which close with the NYSE) are judged against the equity
            calendar and not against Bitcoin's weekend bars."""
            try:
                return (fr.expected_crypto_asof() if anchor == "ct-12utc"
                        else fr.expected_equity_asof())
            except Exception:
                return None

        hdr = ("<tr style='background:#f1f5f9;font-size:12px;text-align:left'>"
               "<th style='padding:7px 10px'>Action</th><th>Instrument</th>"
               "<th>Signal</th><th style='text-align:center'>Priority</th>"
               "<th style='text-align:right'>Price (Close of Last Bar)</th>"
               "<th style='text-align:right'>Live Price</th>"
               "<th style='text-align:right'>Chg %"
               "<div style='font-size:9px;font-weight:400;color:#64748b'>"
               "Live Price vs Close of Last Bar</div></th>"
               "<th style='text-align:right'>Unreal. P&amp;L</th>"
               "<th style='text-align:right'>Target % (Last bar)</th>"
               "<th style='text-align:right'>Target $ (Last bar)</th>"
               "<th style='text-align:right'>Target % (Live)</th>"
               "<th style='text-align:right'>Target $ (Live)</th></tr>")
        rows = []
        for a in _plan_actions:
            # published-book cells (frozen at publish) with live-engine fallback
            _ba = _book_actions.get(a["key"])
            _act = (_ba.get("action") or a["action"]) if _ba else a["action"]
            # decode legacy book rows recorded before the pending-exit action
            # fix: a held sleeve the book itself zero-weighted with
            # exits_next_bar recorded IS a close instruction — the engine now
            # emits action CLOSE for that state, but books published under the
            # old logic stored HOLD next to a 0% target, rendering a HOLD pill
            # on a row the book had already dropped from the allocation.
            if (_ba and _act == "HOLD" and _ba.get("in_pos")
                    and _ba.get("exits_next_bar")
                    and not (_ba.get("target") or 0) > 0.0005):
                _act = "CLOSE"
            _dec = (_ba.get("decision") or a["decision"]) if _ba else a["decision"]
            _prio = _ba["priority"] if _ba else a["priority"]
            # colour the decision by the (possibly book-sourced) action so the
            # two cells never contradict; the action→colour map mirrors the
            # live tone map state for state.
            _dec_col = (_ACTION_COL.get(_act, C_FLAT) if _ba
                        else _TONE_COL.get(a["tone"], C_FLAT))
            ac = _ACTION_COL.get(_act, C_FLAT)
            # last-bar — the previous business day's traded book's weight, so
            # the column matches the Previously Traded Targetbook donut
            tgt = (_committed_w.get(a["key"], 0.0) if _committed_w is not None
                   else a["target"])
            # live-adjusted target, further reduced by the user's include/exclude
            # selection (an excluded position shows 0 here, its weight in SATA).
            tgt_live = _adj_target.get(a["key"], 0.0)
            tgt_s = f"{tgt*100:.1f}%" if tgt > 0.0005 else "—"
            pnl = _pct(a["upnl"]) if a["in_pos"] else "—"
            pnl_col = (C_BUY if (a["upnl"] or 0) >= 0 else C_EXIT) if a["in_pos"] else "#94a3b8"
            _r = _meta_of(a["key"])
            off = "" if a["kind"] == "core" else f" · off {a['parent']} signal"
            if _r.get("mode") in ("ma", "dual_ma", "ma_vol") and _r.get("ma_val"):
                dist = (_r["last_close"] / _r["ma_val"] - 1) * 100
                sub = f"{a['parent']} close {dist:+.1f}% vs {_r.get('engine_label', 'trend')}{off}"
            else:
                sub = f"{a['parent']} alert: {a['alert']}{off}"
            if _prio is not None:
                p = _prio; pcolor = C_BUY if p >= 0.6 else C_WATCH if p >= 0.4 else C_FLAT
                prio_cell = (f"<span style='font-weight:700;color:{pcolor}'>{p:.2f}</span>"
                             f"<div style='height:5px;background:#e2e8f0;border-radius:3px;margin-top:2px'>"
                             f"<div style='height:5px;width:{p*100:.0f}%;background:{pcolor};border-radius:3px'></div></div>")
            else:
                prio_cell = "<span style='color:#cbd5e1'>—</span>"
            def _tgt_bar(t):
                return (f"<div style='height:7px;background:#e2e8f0;border-radius:4px;overflow:hidden;"
                        f"margin-top:3px'><div style='height:7px;width:{min(t*100,100):.0f}%;"
                        f"background:{_r['accent']}'></div></div>" if t > 0.0005 else "")
            bar = _tgt_bar(tgt)
            amt_s = f"${tgt * portfolio_value:,.0f}" if tgt > 0.0005 else "—"
            # live-adjusted target (accounts for positions exiting next bar on live px)
            tgt_live_s = f"{tgt_live*100:.1f}%" if tgt_live > 0.0005 else "—"
            bar_live = _tgt_bar(tgt_live)
            amt_live_s = f"${tgt_live * portfolio_value:,.0f}" if tgt_live > 0.0005 else "—"
            # highlight a live target that has diverged from the last-bar target
            _live_moved = abs(tgt_live - tgt) > 0.005
            _live_col = (C_EXIT if tgt_live < tgt else C_BUY) if _live_moved else "inherit"
            # ── the two prices Chg % is measured from, CHECKED before it is
            # computed ────────────────────────────────────────────────────
            # The basis is the instrument's own last COMPLETED session close
            # (``bar_close``, dated ``bar_date``) — never ``last_close``, which
            # is the display price and, during market hours, the in-progress
            # bar's running price.  That was the defect this block was rebuilt
            # for: with the Sep 10 session open, every equity sleeve showed
            # today's live price in the "Close of Last Bar" column (SOXL
            # $117.14 where Sep 9 actually closed at $125.87 — 6.9% out), so
            # the column equalled the live quote and Chg % read 0.00% all
            # session. A column that cannot show a move is worse than no
            # column.  ``verify_price_pair`` then checks both halves against
            # the feed — is the basis the official close for the session it
            # claims, and is the quote still ticking — and anything it cannot
            # confirm is said out loud rather than silently differenced.
            _q = _spot.get(a["key"]) or {}
            _bar_px = a.get("bar_close")
            _bar_dt = a.get("bar_date")
            if _bar_px is None or not np.isfinite(_bar_px or np.nan):
                _bar_px, _bar_dt = a["last_close"], None   # pre-basis fallback
            _anchor = a.get("bar_anchor", "session")
            _vfy = ov.verify_price_pair(
                _bar_px, _bar_dt, _q, expected_bar=_expected_bar(_anchor),
                # a 12:00-UTC CT bar is a different bar from the daily feed's
                # close for the same date, so it is dated, not cross-checked
                cross_check=(_anchor == "session"))
            _live_px = a.get("live_price")          # set only when a quote arrived
            _has_live = _live_px is not None and _vfy["quote_ok"]
            if not _has_live:
                _live_px = _bar_px
            _live_px_s = f"${_live_px:,.2f}"
            _live_px_col = (C_BUY if _live_px > _bar_px
                            else C_EXIT if _live_px < _bar_px else "inherit")
            # the basis cell says WHICH session it closed, so a price can never
            # be read as "now" — and carries the verifier's complaint when the
            # session, the tape and the engine disagree
            _bar_px_s = f"${_bar_px:,.2f}"
            if _bar_dt is not None:
                _bar_px_s += (f"<div style='font-size:10px;color:#94a3b8'>"
                              f"{pd.Timestamp(_bar_dt):%b %-d} close</div>")
            _basis_note = "; ".join(n for n, f in zip(_vfy["notes"], _vfy["flags"])
                                    if f not in ("no_quote", "stale_quote"))
            if _basis_note:
                _bar_px_s += (f"<div style='font-size:10px;color:#d97706;"
                              f"font-weight:600'>⚠️ {_basis_note}</div>")
            # Chg % — ONE number, and only ever this one: the move between the
            # two columns it sits between, Live Price vs Price (Close of Last
            # Bar), for that instrument's own bar.  It used to print the spot
            # feed's SESSION day-change (live vs the previous calendar session's
            # close), a different interval from the one the two price cells
            # show, so the three columns contradicted each other in nearly every
            # row: after the 4 PM close, once a sleeve's app has ingested
            # today's bar both price cells hold today's close while Chg % still
            # showed the day's move (observed 2026-09-04: SOXL $117.54 →
            # $117.54 with +10.12%, NUGT $191.94 → $191.94 with −4.30%), and a
            # sleeve whose bar is anchored elsewhere (the BTC app's 12:00-UTC
            # bars, a cached vintage) was compared against a close the row never
            # displays (MSTR: +0.51% shown as −1.39%).  A second number in the
            # cell — the session change carried as a sub-line — only moved the
            # ambiguity rather than removing it, so the column now shows the
            # bar-relative move alone.
            _chg = ov.live_change_pct(_bar_px, _live_px if _has_live else None)
            # after the regular session ends, once the sleeve has ingested
            # today's bar both price cells hold today's close and the move
            # above collapses to 0.00%. The fixed after-hours number is today's
            # close vs the previous trading day's close. Crypto never closes,
            # so it keeps tracking the live price against its bar.
            _is_crypto = str(ov.SPOT_SYMBOLS.get(a["key"], "")).endswith("-USD")
            if (_has_live and not _is_crypto and _q.get("session_closed")
                    and _q.get("prev")):
                _chg = ov.live_change_pct(_q["prev"], _live_px)
            if _chg is None:
                chg_s, chg_col = "—", "#94a3b8"
            elif abs(_chg) < 0.005:      # rounds to nothing — don't tint "-0.00%" red
                chg_s, chg_col = "0.00%", "#64748b"
            else:
                chg_s = f"{_chg:+.2f}%"
                chg_col = C_BUY if _chg >= 0 else C_EXIT
            # an unverified basis still gets its number — the move is real
            # arithmetic on the prices shown — but it is marked, so it is never
            # read with the same confidence as a reconciled one
            if _chg is not None and not _vfy["basis_ok"]:
                chg_s += ("<div style='font-size:10px;color:#d97706;"
                          "font-weight:400'>unverified basis</div>")
            # the live cell says where its price came from and whether it is
            # still moving: a backup feed (Yahoo could not quote this name) and
            # a quote that has stopped printing are both worth knowing before
            # trusting the change measured off it
            _src = _q.get("src")
            if _has_live and _src and _src != ov.PRIMARY_QUOTE_SRC:
                _live_px_s += (f"<div style='font-size:10px;color:#d97706;"
                               f"font-weight:400'>via {_src}</div>")
            if not _vfy["quote_ok"]:
                _stale = next((n for n, f in zip(_vfy["notes"], _vfy["flags"])
                               if f in ("stale_quote", "no_quote")), "no live quote")
                _live_px_s += (f"<div style='font-size:10px;color:#d97706;"
                               f"font-weight:600'>⚠️ {_stale}</div>")
            # cost basis = the real close on the entry bar
            _cb = _r["pos"].get("entry_px")
            cb_sub = (f"<div style='font-size:10px;color:#94a3b8'>@ ${_cb:,.2f} cost</div>"
                      if a["in_pos"] and _cb else "")
            # a hold/entry whose trend has broken drops out on the NEXT bar — flag the
            # whole row red so it's clear the position is about to be closed out. This
            # covers two cases: the committed last-close exit — the exits_next_bar
            # flag (trend break or a divergence/CT exit signal, all decided at the
            # close and executed next bar) or the ENGINE's CLOSE action on a held
            # position (deliberately NOT the book-pinned _act: an exit that commits
            # at today's close AFTER the morning publish — e.g. a GDX/NUGT D2 fade —
            # is exactly what this flag must surface; the pill is the book, the flag
            # is today's signal, mirroring _committed_entry below) — and the
            # live-price exit — a row that still holds/opens today but whose live price
            # has fallen below the trend filter (in _live_exits, incl. fresh entries).
            _committed_exit = bool(a.get("exits_next_bar")) or (
                a["in_pos"] and a["action"] == "CLOSE")
            # a committed exit the frozen morning book predates (its recorded
            # action/flag shows no exit) gets called out — pill and flag disagree
            # on purpose, exactly like _book_masked_entry.
            _book_masked_exit = _committed_exit and _ba and _act != "CLOSE" \
                and not _ba.get("exits_next_bar")
            _live_exit = a["key"] in _live_exits
            exit_next = _committed_exit or _live_exit
            # …and the green mirror: a row that opens on the NEXT bar. Two cases,
            # exactly like the exits: the committed entry (the ENGINE's action is
            # OPEN — the latest close fired the buy signal; deliberately NOT the
            # book-pinned _act, since a signal that commits at today's close
            # AFTER the morning publish — e.g. ARTY's pure-regime buy — is
            # exactly what this flag must surface, like exits_next_bar it drifts
            # with the engine), and the live-driven likely entry — a flat row
            # with no committed buy whose live price now satisfies the entry
            # condition (in _live_entries), so if it holds into the close it
            # signals today and enters next bar. A pending exit always wins the
            # row colour (an OPEN into a re-broken trend stays red).
            _committed_entry = (not a["in_pos"]) and a["action"] == "OPEN"
            # a committed entry the frozen morning book predates (its recorded
            # action isn't OPEN) gets called out — the pill and flag disagree
            # on purpose: the pill is the book, the flag is today's signal.
            _book_held_reentry = _committed_entry and a["key"] in _held_reentries
            _book_masked_entry = (_committed_entry and _ba and _act != "OPEN"
                                  and not _book_held_reentry)
            # …and the flat-side mask: a FLAT sleeve whose committed signal
            # flipped to AVOID (an active exit signal / D1 downtrend — entry
            # blocked) at a close the frozen morning book predates, so the
            # book pill still reads WATCH while the source app's banner says
            # EXIT / STAND ASIDE (observed: PBW — a D2/D3 fired after the
            # publish).  Same convention as _book_masked_exit /
            # _book_masked_entry: the pill is the book, the flag is today's
            # signal.  The live state comes off the engine's action row —
            # never parsed out of the decision label.
            _flat_avoid = (not a["in_pos"]) and a.get("state") == "AVOID"
            _book_masked_avoid = (_flat_avoid and _ba
                                  and _act not in ("STAND ASIDE", "CLOSE"))
            # …and the opposite direction to all three masks: the book carries
            # an instruction today's engine cannot derive from the same as-of
            # bar (a publish-time data vintage the pinned snapshot no longer
            # matches — see overall_core.book_phantom_actions). The pill stays
            # the book, the flag is today's signal, exactly like the masks; the
            # row is NOT shaded, because there is nothing committed to act on.
            _book_phantom = a["key"] in _phantom_keys
            _live_entry = a["key"] in _live_entries
            # an exit-active flat sleeve never renders a green likely-enters
            # row — entries are blocked while an exit signal is live, so the
            # avoid flag wins, mirroring "a pending exit always wins".
            enter_next = (not exit_next) and (not _flat_avoid) and (
                _committed_entry or _live_entry)
            if exit_next:
                row_style = ("border-bottom:1px solid #fecaca;background:#fef2f2;"
                             "box-shadow:inset 3px 0 0 #dc2626")
            elif enter_next:
                row_style = ("border-bottom:1px solid #bbf7d0;background:#f0fdf4;"
                             "box-shadow:inset 3px 0 0 #16a34a")
            else:
                row_style = "border-bottom:1px solid #eef2f7"
            # say WHEN the pending bar closes — "next bar" alone reads as
            # "tomorrow", but for a signal committed at yesterday's close the
            # next bar is the session already underway: the position is still
            # held right now and the strategy sells at ITS close (today
            # 4:00 PM ET), matching the backtest's next-bar-close execution.
            _sell_at = ""
            if exit_next:
                try:
                    _sell_at = " — " + fr.exit_execution_note(
                        fr.PARENT_CLASS.get(a["parent"], "us_equity"), _r["as_of"])
                except Exception:
                    _sell_at = ""
            if _book_masked_exit:                      # fired after the morning publish
                warn = ("<div style='font-size:10px;color:#dc2626;font-weight:700'>"
                        f"⚠️ signal exited at today's close — exits next bar{_sell_at}</div>")
            elif _committed_exit:                      # last close already signalled the exit
                warn = ("<div style='font-size:10px;color:#dc2626;font-weight:700'>"
                        f"⚠️ exits next bar{_sell_at}</div>")
            elif _live_exit:                           # live-driven (hold or fresh entry)
                warn = ("<div style='font-size:10px;color:#dc2626;font-weight:700'>"
                        f"⚠️ live px below trend — exits next bar{_sell_at}</div>")
            elif _book_masked_avoid:                   # flipped after the morning publish
                warn = ("<div style='font-size:10px;color:#d97706;font-weight:700'>"
                        f"⚠️ signal flipped at a later close — now {a['decision']};"
                        " entry blocked</div>")
            elif _book_held_reentry:                   # book holds; sim exited + re-enters
                warn = ("<div style='font-size:10px;color:#16a34a;font-weight:700'>"
                        "🔁 exited at today's close, signal still long — "
                        "re-enters next bar (position kept)</div>")
            elif _book_masked_entry:                   # fired after the morning publish
                warn = ("<div style='font-size:10px;color:#16a34a;font-weight:700'>"
                        "🟢 signal fired at today's close — enters next bar</div>")
            elif _committed_entry:                     # last close already fired the buy
                warn = ("<div style='font-size:10px;color:#16a34a;font-weight:700'>"
                        "🟢 enters next bar</div>")
            elif _live_entry:                          # live-driven likely entry
                _why = ("live px above trend" if _r["mode"] in ("ma", "dual_ma", "ma_vol")
                        else "live px fires entry signal")   # divergence apps (e.g. ARTY)
                warn = ("<div style='font-size:10px;color:#16a34a;font-weight:700'>"
                        f"🟢 {_why} — likely enters next bar</div>")
            elif _book_phantom:                        # book ≠ engine on the SAME bar
                warn = ("<div style='font-size:10px;color:#d97706;font-weight:700'>"
                        "⚠️ published on a different data vintage — today's "
                        f"signal reads {a['decision']}</div>")
            else:
                warn = ""
            rows.append(
                f"<tr style='{row_style}'>"
                f"<td style='padding:8px 10px'>{_pill(_act, ac)}{warn}</td>"
                f"<td style='font-weight:700'>{a['emoji']} {a['key']}{_kind_badge(a['kind'])}"
                f"<div style='font-size:11px;color:#64748b;font-weight:400'>{a['name']}</div></td>"
                f"<td style='font-size:12px;color:{_dec_col}'>{_dec}"
                f"<div style='font-size:10px;color:#94a3b8'>{sub}</div></td>"
                f"<td style='text-align:center;font-size:12px;min-width:56px'>{prio_cell}</td>"
                f"<td style='text-align:right;font-variant-numeric:tabular-nums'>{_bar_px_s}</td>"
                f"<td style='text-align:right;font-weight:600;font-variant-numeric:tabular-nums;color:{_live_px_col}'>{_live_px_s}</td>"
                f"<td style='text-align:right;font-weight:600;font-variant-numeric:tabular-nums;color:{chg_col}'>{chg_s}</td>"
                f"<td style='text-align:right;color:{pnl_col};font-weight:600'>{pnl}{cb_sub}</td>"
                f"<td style='text-align:right;font-weight:700'>{tgt_s}{bar}</td>"
                f"<td style='text-align:right;font-weight:700;font-variant-numeric:tabular-nums'>{amt_s}</td>"
                f"<td style='text-align:right;font-weight:700;color:{_live_col}'>{tgt_live_s}{bar_live}</td>"
                f"<td style='text-align:right;font-weight:700;font-variant-numeric:tabular-nums;color:{_live_col}'>{amt_live_s}</td></tr>")
        # SATA row — the idle-cash park absorbing whatever risk assets can't hold;
        # the last-bar cell shows the previously traded book's idle weight (its
        # donut's SATA slice), falling back as the risk rows do.
        si = gate["sata_info"]
        # idle capital → SATA up to the book's cap (V2), the excess cash; the
        # committed side splits the published book's idle by that book's own
        # stamped cap (legacy books carry none → all SATA)
        if _committed_idle is not None:
            sata_pct, cash_pct = _book_idle_split(_prev_book or _cur_book, _committed_idle)
        else:
            sata_pct, cash_pct = gate["sata"], gate.get("cash", 0.0)
        sata_live, cash_live = gate_live["sata"], gate_live.get("cash", 0.0)

        def _sata_bar(t):
            return (f"<div style='height:7px;background:#e2e8f0;border-radius:4px;overflow:hidden;"
                    f"margin-top:3px'><div style='height:7px;width:{min(t*100,100):.0f}%;"
                    f"background:#334155'></div></div>" if t > 0.0005 else "")
        sbar = _sata_bar(sata_pct); sbar_live = _sata_bar(sata_live)
        _sata_col = (C_BUY if sata_live > sata_pct else C_EXIT) if abs(sata_live - sata_pct) > 0.005 else "inherit"
        # live SATA quote — price, previous close, and P&L vs the $100 par basis.
        # The last-bar cell used to print the $100 par (a cost basis, not a bar
        # close) next to a day-change Chg %, so the SATA row was inconsistent
        # the same way the instrument rows were. It now shows the quote's
        # previous-session close, which makes Chg % = live vs that close — the
        # same rule (and, for SATA, the same number) as every row above it.
        # Par is not lost: it is the P&L cell's sub-line right beside it.
        _sa_px = _sata.get("price"); _sa_prev = _sata.get("prev")
        _sa_pnl = _sata.get("upnl")
        sa_px_s = f"${_sa_px:,.2f}" if _sa_px else f"${si['par']:,.0f}"
        _sa_src = _sata.get("src")               # backup feed, labelled as above
        if _sa_px and _sa_src and _sa_src != ov.PRIMARY_QUOTE_SRC:
            sa_px_s += (f"<div style='font-size:10px;color:#d97706;"
                        f"font-weight:400'>via {_sa_src}</div>")
        sa_prev_s = f"${_sa_prev:,.2f}" if _sa_prev else f"${si['par']:,.2f}"
        _sa_dc = ov.live_change_pct(_sa_prev, _sa_px)
        if _sa_dc is None:
            sa_dc_s, sa_dc_col = "—", "#94a3b8"
        else:
            sa_dc_s, sa_dc_col = f"{_sa_dc:+.2f}%", (C_BUY if _sa_dc >= 0 else C_EXIT)
        if _sa_pnl is None:
            sa_pnl_s, sa_pnl_col = "—", "#94a3b8"
        else:
            sa_pnl_s, sa_pnl_col = f"{_sa_pnl:+.2f}%", (C_BUY if _sa_pnl >= 0 else C_EXIT)
        sa_pnl_sub = "<div style='font-size:10px;color:#94a3b8'>@ $100.00 par</div>"
        rows.append(
            f"<tr style='border-top:2px solid #cbd5e1;background:#f8fafc'>"
            f"<td style='padding:8px 10px'>{_pill('PARK', '#334155')}</td>"
            f"<td style='font-weight:700'>💵 SATA"
            f"<div style='font-size:11px;color:#64748b;font-weight:400'>{si['name']}</div></td>"
            f"<td style='font-size:12px;color:#334155'>Idle cash → SATA preferred"
            f"<div style='font-size:10px;color:#94a3b8'>~{si['annual_rate']*100:.0f}% daily-dividend yield · $100 par · +{si['annual_rate']*100:.0f}%/yr coupon</div></td>"
            f"<td style='text-align:center;color:#cbd5e1'>—</td>"
            f"<td style='text-align:right;font-variant-numeric:tabular-nums'>{sa_prev_s}</td>"
            f"<td style='text-align:right;font-weight:600;font-variant-numeric:tabular-nums'>{sa_px_s}</td>"
            f"<td style='text-align:right;font-weight:600;font-variant-numeric:tabular-nums;color:{sa_dc_col}'>{sa_dc_s}</td>"
            f"<td style='text-align:right;font-weight:600;color:{sa_pnl_col}'>{sa_pnl_s}{sa_pnl_sub}</td>"
            f"<td style='text-align:right;font-weight:800'>{sata_pct*100:.1f}%{sbar}</td>"
            f"<td style='text-align:right;font-weight:800;font-variant-numeric:tabular-nums'>"
            f"${sata_pct*portfolio_value:,.0f}</td>"
            f"<td style='text-align:right;font-weight:800;color:{_sata_col}'>{sata_live*100:.1f}%{sbar_live}</td>"
            f"<td style='text-align:right;font-weight:800;font-variant-numeric:tabular-nums;color:{_sata_col}'>"
            f"${sata_live*portfolio_value:,.0f}</td></tr>")
        if cash_pct > 0.0005 or cash_live > 0.0005:
            # V2 SATA cap: idle capital above the cap is held in cash (0% yield)
            _cash_col = (C_BUY if cash_live > cash_pct else C_EXIT) if abs(cash_live - cash_pct) > 0.005 else "inherit"
            rows.append(
                f"<tr style='background:#f8fafc'>"
                f"<td style='padding:8px 10px'>{_pill('CASH', '#94a3b8')}</td>"
                f"<td style='font-weight:700'>💵 Cash"
                f"<div style='font-size:11px;color:#64748b;font-weight:400'>over the SATA cap</div></td>"
                f"<td style='font-size:12px;color:#334155'>Idle above the SATA cap → cash"
                f"<div style='font-size:10px;color:#94a3b8'>SATA is capped at {(gate.get('sata_cap') or 0)*100:.0f}% of the book (Strategy Logic V2) · cash earns 0%</div></td>"
                f"<td style='text-align:center;color:#cbd5e1'>—</td>"
                f"<td style='text-align:right;color:#cbd5e1'>—</td>"
                f"<td style='text-align:right;color:#cbd5e1'>—</td>"
                f"<td style='text-align:right;color:#cbd5e1'>—</td>"
                f"<td style='text-align:right;color:#cbd5e1'>—</td>"
                f"<td style='text-align:right;font-weight:800'>{cash_pct*100:.1f}%</td>"
                f"<td style='text-align:right;font-weight:800;font-variant-numeric:tabular-nums'>"
                f"${cash_pct*portfolio_value:,.0f}</td>"
                f"<td style='text-align:right;font-weight:800;color:{_cash_col}'>{cash_live*100:.1f}%</td>"
                f"<td style='text-align:right;font-weight:800;font-variant-numeric:tabular-nums;color:{_cash_col}'>"
                f"${cash_live*portfolio_value:,.0f}</td></tr>")
        st.markdown(f"<div style='overflow-x:auto;margin:8px 0;'>"
                    f"<table style='width:100%;border-collapse:collapse'>{hdr}{''.join(rows)}</table></div>",
                    unsafe_allow_html=True)
        st.caption("**Chg %** is one number and one only: the move from the "
                   "close of the instrument's last bar to the live price — the "
                   "two price columns it sits between — never the feed's "
                   "separate session day-change.")
        if gate["n_active"] == 0:
            st.warning("**No open positions today** — no instrument is signalling long, "
                       "so the entire book sits idle: up to the SATA cap in **SATA** "
                       "earning its idle-cash yield, the rest in cash, until a signal "
                       "fires.")

        closes = [a for a in gate["actions"] if a["action"] == "CLOSE"]
        opens = [a for a in gate["actions"] if a["action"] == "OPEN"]
        cc = st.columns(2)
        with cc[0]:
            if closes:
                st.error("**Close now:** " + ", ".join(
                    f"{a['key']} ({_pct(a['upnl'])})" for a in closes))
            else:
                st.success("**No exits triggered today** — nothing to close.")
        with cc[1]:
            if opens:
                st.success("**Open now:** " + ", ".join(
                    f"{a['key']} → {a['target']*100:.0f}%" for a in opens))
            else:
                st.info("**No fresh entries today** — no flat instrument is signalling a buy.")

    st.markdown("---")

    # ── 3. PER-SIGNAL LIVE CARDS (grouped by parent) ────────────────────
    with st.expander("🛰️ **Live signal & positions — by app**", expanded=False):
        st.caption("Each app fires one signal; its 1× primary and higher-beta / "
                   "leveraged siblings are all traded off it. Green = long/buy, "
                   "red = exit, amber = watch, grey = stand aside.")
        for pk, grp in parents:
            head = grp[0]
            dec = head["decision"]; col = _TONE_COL.get(dec["tone"], C_FLAT)
            sent = head["sentiment"]
            sent_s = f"{sent:.0f}/100" if sent == sent else "—"
            eng = ("CT-Divergence" if head["mode"] == "ct-divergence"
                   else head.get("engine_label")
                   or (f"MA{head['ma_window']}" if head["mode"] == "ma" else "Divergence"))
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:10px;margin:10px 0 4px 0'>"
                f"<span style='font-size:16px;font-weight:800'>{head['emoji']} {pk}</span>"
                f"{_pill(dec['ico'] + ' ' + dec['label'], col)}"
                f"<span style='font-size:11px;color:#94a3b8'>{eng} · "
                f"{'🐂 bull' if head['bull_regime'] else '🐻 bear'} regime · sentiment {sent_s}</span></div>",
                unsafe_allow_html=True)
            cards = st.columns(max(3, len(grp)))
            for i, res in enumerate(grp):
                pos = res["pos"]
                with cards[i % max(3, len(grp))]:
                    body = [
                        f"<div style='border:1px solid #e2e8f0;border-left:5px solid {res['accent']};"
                        f"border-radius:9px;padding:9px 11px;margin-bottom:8px;background:#fff'>",
                        f"<div style='display:flex;justify-content:space-between;align-items:center'>"
                        f"<span style='font-weight:800;font-size:14px'>{res['key']}"
                        f"{_kind_badge(res['kind'])}</span>"
                        f"<span style='font-size:12px;color:#64748b'>${res['last_close']:,.2f} "
                        f"<b style='color:{C_BUY if res['dchg']>=0 else C_EXIT}'>{res['dchg']:+.1f}%</b></span></div>",
                        f"<div style='font-size:10px;color:#94a3b8;margin-bottom:4px'>{res['name']}</div>",
                    ]
                    if pos["in_pos"] and pos["entry_px"]:
                        pcol = C_BUY if (pos["upnl"] or 0) >= 0 else C_EXIT
                        # Per-asset exit: leveraged / no-stop sleeves (e.g. SOXL 3× and
                        # WGMI) trade the SAME signal with NO fixed stop, so there is no
                        # stop price to show — say "signal exit · no fixed stop" instead
                        # of rendering a misleading "$0.00" (or crashing on a None
                        # stop_px, which the old unconditional format did).
                        _stop = res.get("stop") or 1.0
                        if _stop < 0.999 and pos.get("stop_px"):
                            exit_txt = (f"stop ${pos['stop_px']:,.2f} "
                                        f"<span style='color:#94a3b8'>({_pct(pos.get('dist_stop'))})</span>")
                        else:
                            exit_txt = "<span style='color:#94a3b8'>signal exit · no fixed stop</span>"
                        body.append(
                            f"<div style='font-size:11.5px;line-height:1.5'>"
                            f"📍 <b>LONG</b> {pd.Timestamp(pos['entry_date']).strftime('%b %d')} "
                            f"@ ${float(pos['entry_px']):,.2f} · {pos['days']}d<br>"
                            f"P&amp;L <b style='color:{pcol}'>{_pct(pos['upnl'])}</b> · "
                            f"{exit_txt}</div>")
                        # a committed pending exit: the position IS still long
                        # (the strategy decides at a close and sells at the
                        # NEXT close), so say so — and say when it sells —
                        # instead of leaving a bare LONG that looks like it
                        # contradicts the parent's EXIT / exits-next-bar pill.
                        _pdec = res.get("decision") or {}
                        if _pdec.get("exits_next_bar") or _pdec.get("tone") == "exit":
                            try:
                                _sell_lbl = fr.exit_execution_note(
                                    fr.PARENT_CLASS.get(res.get("parent"), "us_equity"),
                                    res["as_of"])
                            except Exception:
                                _sell_lbl = "sells on the next bar"
                            body.append(
                                "<div style='font-size:10.5px;color:#dc2626;"
                                "font-weight:700;margin-top:2px'>⚠️ exit signal "
                                f"committed — {_sell_lbl}. The LONG above is the "
                                "engine's book (runs to the close); the live "
                                "account is out after the rebalance.</div>")
                    elif res["last_trade"]:
                        lt = res["last_trade"]; r_ = lt["ret"] * 100
                        rc = C_BUY if r_ >= 0 else C_EXIT
                        body.append(
                            f"<div style='font-size:11.5px;line-height:1.45;color:#475569'>"
                            f"⚪ FLAT · last {r_:+.1f}% "
                            f"<span style='color:{rc}'></span>"
                            f"({pd.Timestamp(lt['exit_date']).strftime('%b %d')}, {lt.get('reason','—')})</div>")
                    else:
                        body.append("<div style='font-size:11.5px;color:#475569'>⚪ FLAT · no position</div>")
                    body.append("</div>")
                    st.markdown("".join(body), unsafe_allow_html=True)

        st.info("Unified **daily** reads. For the canonical hourly Pure-Regime view of "
                "BTC (BTC/MSTR/MSTU/ETH) or Gold (GDX/UGL), open the **₿ Bitcoin** or "
                "**🥇 Gold** app in the sidebar.")

    # ── 3b. CURRENT POSITIONS (account cost basis × live price) ──────────
    # The section above is the ENGINE's book — entries at the daily closes the
    # strategy decided on. This one is an ACCOUNT's: either the Collective2
    # model account (snapshot the C2 publish workflow commits from Actions —
    # no local executor involved) or the IBKR account (the execution report
    # the executor commits back), both marked at the live spot that already
    # drives every other price on this tab.
    _cp_ibkr = get_executed_report(_bucket())
    # one radio entry per IBKR account the multi-account executor trades
    _cp_accts = {}
    for _ap in eb.account_report_paths(_reports_base(_bucket())):
        _ar = get_executed_report(_bucket(), str(_ap))
        if _ar:
            _cp_accts[f"🏦 IBKR Account #{eb.account_id_of(_ap)}"] = _ar
    _cp_c2 =eb.from_c2_snapshot(get_c2_snapshot(_bucket()))
    _CP_C2, _CP_IBKR = "📡 Collective2 model account", "🏦 IBKR account"
    _CP_WF = "🧪 Walk-forward replay"
    _cp_opts = [_CP_C2, _CP_IBKR, _CP_WF]
    # C2 is the default; with no C2 snapshot the replay is (it always exists)
    _cp_default = 0 if _cp_c2 else _cp_opts.index(_CP_WF)
    _cp_marks = {r["key"]: {"price": r["last_close"], "dchg": r["dchg"]}
                 for r in results}
    # an account can still hold a name no current sleeve trades (retired
    # sleeve, not yet sold) — quote it too rather than leave it unpriced
    _cp_extra = sorted({(p.get("symbol") or p.get("key") or "")
                        for _rep in (_cp_ibkr, _cp_c2, *_cp_accts.values()) if _rep
                        for p in (_rep.get("positions") or [])}
                       - set(_cp_marks) - {""})
    try:
        for _k, _q in get_extra_spot(_spot_ts, tuple(_cp_extra)).items():
            if _q.get("price"):
                _cp_marks[_k] = {"price": float(_q["price"]), "dchg": _q.get("dchg")}
    except Exception:
        pass
    _cp_books = get_published_books(_bucket())

    def _replay_positions_report():
        """The walk-forward replay's latest book as an execution-report-like
        payload: each funded sleeve's weight × the portfolio value, bought at
        the engine's entry price for the open position."""
        _wf = (_PF or {}).get("wf") if _PF else None
        if not _wf or _wf.get("weights") is None or not len(_wf["weights"]):
            return None
        _w = _wf["weights"].iloc[-1]
        _poss = []
        for _k, _wt in _w.items():
            _wt = float(_wt or 0.0)
            _r = by_key.get(_k)
            _p = (_r or {}).get("pos") or {}
            _ep = _p.get("entry_px")
            if _wt <= 0.0005 or not _ep or not _p.get("in_pos"):
                continue
            _poss.append({"key": _k, "symbol": _k,
                          "shares": _wt * portfolio_value / float(_ep),
                          "avg_cost": float(_ep), "market_price": 0.0,
                          "opened": _p.get("entry_date")})
        return {"schema": eb.SCHEMA, "as_of": str(_wf["weights"].index[-1].date()),
                "generated_at_utc": "", "account_mode": "replay",
                "mode": "simulated", "positions": _poss}

    with st.expander("💼 **Current Positions** — account cost basis × live price",
                     expanded=False):
        if st.session_state.get("overall_cp_source") not in _cp_opts:
            st.session_state.pop("overall_cp_source", None)
        _cp_src = st.radio("Source", _cp_opts, index=_cp_default,
                           horizontal=True, key="overall_cp_source",
                           help="**Collective2** is refreshed by a GitHub "
                                "Actions workflow after every book it "
                                "mirrors, so it never waits on a local "
                                "executor. **IBKR** is the last execution "
                                "report the executor pushed back. "
                                "**Walk-forward replay** is the "
                                "simulated book from the back-test, at "
                                "the engine's entry prices.")
        _cp_is_c2 = _cp_src == _CP_C2
        _cp_is_wf = _cp_src == _CP_WF
        _cp_ibkr_sel = _cp_ibkr
        if _cp_src == _CP_IBKR and len(_cp_accts) > 1:
            _cp_acct_opts = list(_cp_accts)
            if st.session_state.get("overall_cp_ibkr_acct") not in _cp_acct_opts:
                st.session_state.pop("overall_cp_ibkr_acct", None)
            _cp_acct_pick = st.radio(
                "IBKR account", _cp_acct_opts, horizontal=True,
                key="overall_cp_ibkr_acct",
                help="Each IBKR account the executor trades has its own "
                     "execution report and cost basis.")
            _cp_ibkr_sel = _cp_accts[_cp_acct_pick]
        elif _cp_src == _CP_IBKR and len(_cp_accts) == 1:
            _cp_ibkr_sel = next(iter(_cp_accts.values()))
        _cp_report = (_cp_c2 if _cp_is_c2 else
                      _replay_positions_report() if _cp_is_wf else _cp_ibkr_sel)
        _cp_broker = "C2" if _cp_is_c2 else ("Replay" if _cp_is_wf else "IBKR")
        if not _cp_report:
            st.info({
                _CP_C2: "No Collective2 snapshot yet "
                        "(`data/overall/c2_positions.json`, written by the "
                        "**Publish book to Collective2** workflow).",
                _CP_IBKR: "No IBKR execution report yet "
                          "(`data/overall/executed_book.json`).",
                _CP_WF: "The walk-forward replay has no book to show.",
            }[_cp_src])
        else:
            # a rebalance whose record never landed leaves names the account
            # has since SOLD in it — drop what a newer, already-traded book
            # took flat, and say so below
            # An exit stays VISIBLE until the account record shows it
            # executed: a name the Targetbook no longer holds is still held.
            _cp_exited = ({} if _cp_is_wf
                          else eb.exiting_positions(_cp_report, _cp_books))
            _cp = eb.current_positions(_cp_report, _cp_marks)
            if _cp_is_c2:
                st.caption(
                    "What the **Collective2 model account holds**, at the "
                    "price C2 actually filled it — C2's average entry price per "
                    "name, marked at the same **live spot** the cards above "
                    "use. C2 sizes the book against its own model-account "
                    "value, so share counts differ from any other account. "
                    + (f"Last book mirrored: signal bar **{_cp_report.get('as_of')}**; "
                       if _cp_report.get("as_of") else "")
                    + f"holdings read **{fr.fmt_ct(_cp_report.get('generated_at_utc'))}**.")
            elif _cp_is_wf:
                st.caption(
                    "The **walk-forward replay's book** — a simulation, not an "
                    "account. Each funded sleeve is sized at its replayed weight "
                    "× the portfolio value and held from the engine's entry "
                    "price, marked at the same **live spot**. "
                    f"Replay bar **{_cp_report.get('as_of')}**.")
            else:
                _cp_live = (_cp_report.get("account_mode") or "paper").lower() == "live"
                _cp_dry = (_cp_report.get("mode") or "").lower() == "dry-run"
                st.caption(
                    "What the **IBKR account holds**, at the price it actually "
                    "paid. Cost basis is the IBKR average fill from the execution "
                    "report; the mark is the same **live spot** the cards above "
                    "use, so the P&L here is the account's real open profit right "
                    "now — not the engine's bar-to-bar P&L. "
                    + ("🔴 **LIVE account** — real money. " if _cp_live
                       else "🧪 **Paper account.** ")
                    + (f"Report for signal bar **{_cp_report.get('as_of')}**, run "
                       f"**{fr.fmt_ct(_cp_report.get('generated_at_utc'))}** "
                       f"(`{_cp_report.get('_source')}`).")
                    + ("  ⚠️ The last run was a **dry-run** — no orders were sent, "
                       "but the holdings below are the account's real ones."
                       if _cp_dry else ""))
            # the marks are whatever the tab's price overlay produced: the
            # live spot when the quote fetch worked, otherwise each sleeve's
            # last completed bar close — say which, so the P&L is never read
            # as "right now" when the quotes are down
            _cp_mark_lbl = ("the live spot price" if _n_spot
                            else "the last completed bar close")
            if not _n_spot:
                st.caption("⚠️ No live spot quotes this refresh — the marks "
                           "below are each sleeve's **last completed bar "
                           "close**, so the P&L is as of that bar, not now.")
            if _cp_exited:
                st.warning(
                    "🚪 Exit pending — "
                    + "; ".join(
                        f"**{k}** (book {v['as_of']}: {v['decision']})"
                        for k, v in sorted(_cp_exited.items()))
                    + ". The published book takes "
                    + ("this name" if len(_cp_exited) == 1 else "these names")
                    + " flat, but the "
                    + f"{_cp_broker} record still shows "
                    + ("it" if len(_cp_exited) == 1 else "them")
                    + " held, so "
                    + ("it stays" if len(_cp_exited) == 1 else "they stay")
                    + " below (flagged) until the sale is recorded.")
            _render_current_positions(_cp, by_key, mark_label=_cp_mark_lbl,
                                      broker=_cp_broker, exiting=_cp_exited)
            if _cp_is_c2 and _cp_report.get("net_liq"):
                st.caption(_no_tex(
                    f"💵 C2 model-account value "
                    f"**${float(_cp_report['net_liq']):,.0f}** (as read with the "
                    "holdings)."))
            elif not _cp_is_c2 and not _cp_is_wf and _cp_report.get("cash"):
                st.caption(_no_tex(
                    f"💵 Uninvested cash in the account: "
                    f"**${float(_cp_report['cash']):,.0f}**"
                    + (f" · net liquidation "
                       f"**${float(_cp_report['net_liq']):,.0f}**"
                       if _cp_report.get("net_liq") else "")
                    + ". Full fills, drift-vs-target and the raw report "
                      "are in the **✅ Executed Book** app."))

    st.markdown("---")

    def _c2_snapshot_with_prices():
        _snap = get_c2_snapshot(_bucket())
        if not _snap or _snap.get("schema") != "c2-positions/v1":
            return None, [], {}
        _arch = get_c2_archive(_bucket())
        _px = {k: v for k, v in _c2_prices().items()
               if any(p["key"] == k and p["symbol"] == k
                      for p in _snap.get("positions") or [])}
        return _snap, _arch, _px

    _DEPOSITS_PATH = _EB_DIR / "account_deposits.json"

    _dep_since: dict = {}

    def _render_ibkr_deposits(info, pv):
        """Per-account monthly deposit inputs for an IBKR as-published record.

        Defaults come from ``data/overall/account_deposits.json`` (committed),
        so a saved schedule is the starting point on every load; the fields
        override it for this session.  Returns (monthly $, day of month,
        starting account value $)."""
        acct = info["account"]
        saved = acpnl.load_deposit_defaults(_DEPOSITS_PATH).get(acct, {})
        st.markdown(f"<div style='font-size:13.5px;font-weight:700;margin:8px 0 2px'>"
                    f"🏦 IBKR account #{acct} — deposits</div>", unsafe_allow_html=True)
        dc = st.columns(4)
        monthly = dc[0].number_input(
            "💵 Monthly deposit ($)", min_value=0.0, step=100.0, format="%.0f",
            value=float(saved.get("monthly", 0.0)), key=f"overall_dep_amt_{acct}",
            help="Cash you add to this account every month. It is taken OUT "
                 "of the P&L (money you put in is not profit) and invested "
                 "from the next bar. 0 = no deposits.")
        day = dc[1].number_input(
            "📆 Day of month", min_value=1, max_value=acpnl.MAX_DEPOSIT_DAY,
            step=1, value=int(saved.get("day", 1)), key=f"overall_dep_day_{acct}",
            help="The day the deposit arrives (1–28). A weekend or holiday "
                 "rolls to the next trading day. The first month has none: "
                 "the account's starting balance already includes it.")
        start_nl = float(info.get("first_net_liq") or 0.0)
        initial = dc[2].number_input(
            "🏁 Account value on its first executed day ($)", min_value=1.0,
            step=1000.0, format="%.0f",
            value=float(start_nl if start_nl > 0 else max(pv, 1.0)),
            key=f"overall_dep_init_{acct}",
            help="Defaults to the net liquidation IBKR reported after the "
                 f"account's first executed run ({info['start']:%b %d, %Y}).")
        st.caption("To make a deposit schedule permanent, add "
                   f"`\"{acct}\": {{\"monthly\": {monthly:.0f}, \"day\": {int(day)}, \"from\": \"YYYY-MM\"}}` "
                   "to `data/overall/account_deposits.json` and commit it; the "
                   "fields above only change this session.")
        since = dc[3].text_input(
            "🗓️ Effective from (YYYY-MM)",
            value=(saved["since"].strftime("%Y-%m") if saved.get("since") is not None else ""),
            key=f"overall_dep_since_{acct}",
            help="First month the deposit applies. Blank = the month after the "
                 "account's first executed day.")
        _dep_since[acct] = acpnl.parse_since(since)
        return float(monthly), int(day), float(initial)

    def _render_ibkr_summary(info, sm_, sm, monthly, day, sim):
        """The deposit-adjusted dollar picture for an IBKR account's window."""
        def _sd(x):
            return f"{'-' if x < 0 else '+'}${abs(x):,.0f}"
        c = st.columns(5)
        c[0].metric("Balance at start", f"${sm_['start_value']:,.0f}",
                    delta=f"{sm_['start']:%b %d, %Y}", delta_color="off")
        c[1].metric("Deposits in window", f"${sm_['deposits']:,.0f}",
                    delta=(f"{sm_['n_deposits']} × ${monthly:,.0f} on day {day}"
                           if sm_["n_deposits"] else "none yet"), delta_color="off")
        c[2].metric("Money put in", f"${sm_['contributed']:,.0f}",
                    help="Balance at the start of the window plus every deposit made in it.")
        c[3].metric("Strategy P&L (deposits excluded)", _sd(sm_["pnl"]),
                    delta=f"{sm_['pnl_pct_contributed']*100:+.1f}% of money put in",
                    delta_color="normal")
        mwr = sm_.get("mwr")
        c[4].metric("Money-weighted return (ann.)",
                    "—" if mwr is None else f"{mwr*100:+.1f}%",
                    delta=f"time-weighted {sm['total_ret']*100:+.1f}%", delta_color="off",
                    help="The account's own return counting WHEN each deposit "
                         "arrived (an internal rate of return). The "
                         "time-weighted figure is the strategy's, unaffected by "
                         "deposits. Shows — for windows under 30 days.")
        if info.get("last_net_liq") and sim is not None and len(sim):
            at = sim.loc[:info["last_executed_on"]]
            if len(at):
                rep_v, mod_v = float(info["last_net_liq"]), float(at["value"].iloc[-1])
                gap = (mod_v / rep_v - 1.0) * 100 if rep_v else 0.0
                st.caption(
                    f"🔎 Check: IBKR reported net liquidation **${rep_v:,.0f}** after "
                    f"the {info['last_executed_on']:%b %d, %Y} run; this replay "
                    f"has the account at **${mod_v:,.0f}** that day ({gap:+.1f}%). "
                    "The replay follows the shares the account held, so a gap is "
                    "the cost of trading (commissions, fees, fill-vs-close "
                    "slippage — pick **With IBKR Pro costs**) or deposits and "
                    "withdrawals that differ from the schedule above.")

    def _sd_usd(x):                      # signed dollars: +$1,234 / −$1,234
        return f"{'-' if x < 0 else '+'}${abs(x):,.0f}"

    def _render_c2_account(pv, exec_ret=None):
        """📡 The Collective2 model account — C2's own account value, fills
        and P&L — re-scaled from its starting cash to the 💼 portfolio value
        (default $100,000), so every dollar reads as that account size."""
        _snap, _arch, _px = _c2_snapshot_with_prices()
        acct = ov.c2_account_summary(_snap, _arch, _px)
        if acct is None:
            return

        def _sd(x):                      # signed dollars: +$1,234 / −$1,234
            return f"{'-' if x < 0 else '+'}${abs(x):,.0f}"
        _k = pv / acct["start_cash"]
        st.markdown(
            f"<div style='font-size:13.5px;font-weight:700;margin:8px 0 2px'>"
            f"📡 Collective2 account — calibrated to "
            f"${pv:,.0f} initial capital</div>", unsafe_allow_html=True)
        cm = st.columns(6)
        # C2's OWN reported Total Portfolio value (GetStrategyDetails
        # ModelAccountValue), scaled from C2's starting cash to the 💼 value
        _c2_v = acct["value_ret"] + 1.0
        _c2_pl = acct["value_ret"] * pv
        cm[0].metric("Total portfolio value", f"${_c2_v * pv:,.0f}",
                     delta=f"{_sd(_c2_pl)} ({acct['value_ret']*100:+.2f}%)",
                     help="C2's own reported **Total Portfolio Value** "
                          "(its model-account value at the latest sync), "
                          "scaled from C2's starting cash to the 💼 portfolio "
                          "value. The published record, as C2 shows it.")
        cm[1].metric("Initial capital", f"${pv:,.0f}",
                     delta=(f"since {acct['start_date']:%b %d, %Y}"
                            if acct["start_date"] is not None else None),
                     delta_color="off")
        cm[2].metric("Realized P&L", _sd(acct['realized'] * pv),
                     delta=f"{acct['n_closed']} closed trade"
                           f"{'s' if acct['n_closed'] != 1 else ''}",
                     delta_color="off",
                     help="Sum of C2's net P&L (commission included) on every "
                          "closed round trip.")
        cm[3].metric("Unrealized P&L",
                     "—" if acct["unrealized"] is None
                     else _sd(acct['unrealized'] * pv),
                     delta=f"{acct['n_open']} open position"
                           f"{'s' if acct['n_open'] != 1 else ''}",
                     delta_color="off",
                     help="Open positions at C2's average fill, marked at the "
                          "live / last price.")
        cm[4].metric("Max drawdown", f"{acct['mdd']*100:.2f}%",
                     help="Deepest peak-to-trough fall of C2's daily "
                          "model-account value since the first fill.")
        cm[5].metric("Win rate",
                     "—" if acct["win_rate"] is None
                     else f"{acct['win_rate']*100:.0f}%",
                     delta=f"{acct['wins']}/{acct['n_closed']} winners",
                     delta_color="off")
        _notes = [f"C2 account started with **\\${acct['start_cash']:,.0f}**"
                  + ("" if acct["starting_cash_known"] else
                     " (assumed until the next C2 sync records its starting cash)")
                  + f" — every \\$ figure is × {_k:.4g} to read as \\${pv:,.0f}",
                  f"as of {acct['value_asof'].tz_convert('America/New_York'):%b %d, %Y %-I:%M %p} ET"]
        if acct["c2_return"] is not None:
            _notes.append(f"C2-reported return {acct['c2_return']*100:+.2f}%"
                          f" · account value ÷ starting cash "
                          f"{acct['value_ret']*100:+.2f}%")
        if acct["ledger_ret"] is not None:
            _notes.append(f"rebuilt from C2's fills "
                          f"{acct['ledger_ret']*100:+.2f}%")
        if acct["invested"] is not None:
            _notes.append(f"invested ≈ \\${acct['invested'] * pv:,.0f} at live prices")
        if acct["cash"] is not None:
            _notes.append(f"cash \\${acct['cash'] * pv:,.0f}")
        if acct["n_pending"]:
            _notes.append(f"{acct['n_pending']} exit"
                          f"{'s' if acct['n_pending'] != 1 else ''} awaiting "
                          "C2's fill in the next sync")
        if acct["c2_mismatch"]:
            st.warning(
                "⚠️ C2's reported account value "
                f"(\\${acct['value_ret'] * pv + pv:,.0f}, "
                f"{(acct['c2_return'] if acct['c2_return'] is not None else acct['value_ret'])*100:+.2f}%) "
                "does not match its own fills — the same holdings marked at "
                f"market give {acct['ledger_ret']*100:+.2f}%. The figures above "
                "use the fills; C2's figure is usually a missing mark on its "
                "side and corrects itself at the next sync.")
        st.caption(" · ".join(_notes) + ". The strategy figures below compound "
                   "the books C2 received at official closes; these are C2's "
                   "own fills.")

    # ── 4. OVERALL STRATEGY P&L SINCE A USER-CHOSEN START DATE ──────────
    # What has the combined strategy actually delivered for someone who put
    # capital in on a given date?  Two selectable sources feed one identical
    # pipeline: the AS-PUBLISHED record (the target books Collective2
    # actually received each day — data/overall/c2_book_archive/ — so every
    # daily optimiser trim/re-size is in every figure) or the WALK-FORWARD GATED REPLAY
    # simulation of the same rules over the full back-test history.  Either
    # curve is re-based at the chosen date so drawdown, Sharpe etc. are
    # measured from the entry point, not from inception.
    _pv_user = portfolio_value          # the IBKR source rebinds it; restored below
    with st.expander("📈 **Overall strategy P&L — pick your start & end dates**", expanded=False):
        # The as-published record FOLLOWS COLLECTIVE2: the books C2 actually
        # received (c2_book_archive/), from the record reset
        # (C2_RECORD_START), current strategy version only. C2 holds idle
        # capital as plain cash (earning nothing) and the SATA the book buys (coupon).
        # ⚡ the heavy replays come from the snapshot CI rebuilds every day
        # (published by CI to the data-snapshots branch) — instant; the toggle recomputes
        # them live (30–60 s) and is also the automatic fallback whenever the
        # snapshot is missing, stale or built by different engine code
        _live_cols = st.columns([3, 2])
        with _live_cols[1]:
            st.toggle("🔄 Recompute live (slow)", key="overall_pnl_live",
                      help="Ignore the precomputed daily snapshot and re-run "
                           "every replay from the engine right now (~30–60 s "
                           "on a cold start). Same code, so the figures match; "
                           "use it to cross-check the snapshot. Heavy on the "
                           "shared server, so it switches itself off after "
                           "10 minutes and pauses the price auto-refresh.")
        _snap_info = get_pnl_snapshot()
        _use_snap = _snap_info is not None
        with _live_cols[0]:
            if _snap_info is not None:
                st.caption(f"⚡ Replays served from the precomputed snapshot "
                           f"(last bar **{_snap_info['last_bar']}**, built "
                           f"{str(_snap_info['built_at'])[:16].replace('T', ' ')} UTC).")
            else:
                st.caption("🧮 Computing replays live (no fresh precomputed "
                           "snapshot available).")
        _books = get_c2_books(_bucket())
        _vmap = get_book_version_map(_bucket())
        # ── strategy-logic selector — drives BOTH sources below: the
        # as-published record admits only books stamped with the chosen
        # generation(s); the walk-forward replay re-runs the universe and the
        # allocator under that generation (Combined = V1 before the cut-over,
        # V2 from it, with the transition marked on the growth chart)
        _pnl_view = _sv.render_view_radio(
            "overall_pnl_strategy_view", default=_sv.VIEW_COMBINED, what="P&L figures")
        _pnl_ver = _sv.VIEW_TO_VERSION[_pnl_view]
        try:
            _snap = get_pnl_snapshot()
            _PFV = ((pnl_snap.get_pack(_snap, _pnl_ver, _profile)
                     if _snap is not None else None)
                    or get_portfolio(_bucket(), _profile, _pnl_ver) or _PF)
        except Exception as _exc:
            st.warning(f"Could not build the {_pnl_view} replay ({_exc}); showing "
                       "the live-logic replay instead.")
            _PFV = _PF
        # The per-instrument results of the SELECTED generation.  The CI snapshot
        # pack carries only wf / curves / rets (no ``results``), and the page-level
        # ``results`` is always the live (V2) universe — so the per-asset breakdown,
        # trade log and realized-P&L tables must read these, or they would show V2
        # numbers (and the V2 universe, XOP not OIH) whatever the selector says.
        _results_v = results
        if _PFV is not _PF:
            try:
                _results_v = (_PFV.get("results")
                              or (get_results(_bucket(), _pnl_ver) or {}).get("results")
                              or results)
            except Exception:
                _results_v = results
        _parents_v = []
        for _pk in ov.PARENT_KEYS:
            _grp_v = [r for r in _results_v if r["parent"] == _pk]
            if _grp_v:
                _parents_v.append((_pk, _grp_v))
        _c2_start = pd.Timestamp(ov.C2_RECORD_START).strftime("%b %d, %Y")
        # the record is priced on the sleeves' PRICE returns (version-
        # independent): a published book held its sleeves whatever a
        # generation's engine did that day — see get_price_returns
        _px_rets = get_price_returns(_bucket(), _use_snap)
        _bookrep = (ov.published_book_replay(
                        _px_rets if _px_rets is not None else _PFV["rets"],
                        _books, sata_daily=get_sata_returns(_bucket(), _use_snap), version_map=_vmap,
                        only_version=_sv.versions_for_view(_pnl_ver),
                        min_as_of=ov.C2_RECORD_START,
                        fill_on_sessions=True,   # C2 trades US sessions only
                        fill_on_publish=True,    # …and the session AFTER as_of
                        sata_held_only=True)     # coupon only on a held SATA leg
                    if _books else None)
        _n_c2 = sum(1 for b in _books
                    if str(b.get("as_of")) >= ov.C2_RECORD_START)
        _ver_up = _pnl_view.upper()
        _SRC_ACTUAL = "🎯 As-published record"
        _SRC_REPLAY = "🧪 Walk-forward replay (simulated)"
        # The as-published record can be measured on Collective2's model
        # account or on any IBKR account that has really EXECUTED the book
        # (an archived execution report exists — previews do not count).  The
        # per-account reports live in the encrypted vault on the deployed app,
        # so they are found the same way 💼 Current Positions finds them.
        _ACCT_C2 = "📡 Collective2 model account"
        _ibkr_src = {}
        try:
            _pnl_rep_base = _reports_base(_bucket())
        except Exception:
            _pnl_rep_base = _EB_DIR
        for _rp in eb.account_report_paths(_pnl_rep_base):
            try:
                _ri = acpnl.record_info(_rp)
            except Exception:
                _ri = None
            if _ri:
                _ibkr_src[f"🏦 IBKR #{_ri['account']}"] = _ri
        _SRC_BH = "⚖️ Equal-weight buy & hold"
        _bhrep = get_bh_replay(_bucket(), _use_snap)
        # the buy-&-hold source is the "do nothing" alternative measured over
        # the identical window — always offered, since it needs no archive and
        # no profile.
        _src_opts = ([_SRC_ACTUAL, _SRC_REPLAY]
                     + ([_SRC_BH] if _bhrep is not None else []))
        # a remembered choice can vanish from the list — clear it rather than
        # let the widget error
        if st.session_state.get("overall_pnl_source") not in _src_opts:
            st.session_state.pop("overall_pnl_source", None)
        _pnl_src = st.radio(
            "Performance source", _src_opts,
            index=_src_opts.index(_SRC_ACTUAL),
            horizontal=True, key="overall_pnl_source",
            help="**As-published record** — compounds the target books "
                 "actually published each signal day (one archived JSON per "
                 "day, `data/overall/c2_book_archive/`), so the daily "
                 "optimizer's trims and re-sizes are exactly the ones traded. "
                 "Pick the account it is measured on below. "
                 "**Walk-forward replay** — a look-ahead-free simulation "
                 "of the current rules over the full back-test "
                 "history (longer window, but a reconstruction, not the "
                 "record). "
                 "**Equal-weight buy & hold** — the do-nothing alternative: "
                 "an equal slice of every instrument in the universe, bought "
                 "at the start date and held through every signal, never in "
                 "cash. Same dates, same instruments, no strategy — the "
                 "sections below switch to the ones that mean something "
                 "for a book that never trades.")
        _ibkr = None
        if _pnl_src == _SRC_ACTUAL:
            _acct_opts = [_ACCT_C2, *_ibkr_src]
            if st.session_state.get("overall_pnl_account") not in _acct_opts:
                st.session_state.pop("overall_pnl_account", None)
            _acct_pick = st.radio(
                "Account", _acct_opts, index=0, horizontal=True,
                key="overall_pnl_account",
                help="**Collective2 model account** — the books C2 received, "
                     f"from the record reset (**{_c2_start}**, the first book "
                     "sent after C2 became the account of record); earlier "
                     "books are not counted, and a day C2 missed keeps the "
                     "previous book, just like the account. The SATA leg the "
                     "books hold earns SATA's real daily return (price and "
                     "dividends; the coupon before its listing); idle cash "
                     "earns nothing. "
                     "**IBKR #…** — the same published books, measured from "
                     "the day that IBKR account first executed them, with the "
                     "account's own **monthly deposit** (amount and day of "
                     "month, set below) taken out of the dollar P&L. An IBKR "
                     "account is listed once it has an executed run.")
            _ibkr = _ibkr_src.get(_acct_pick)
            if not _ibkr_src:
                st.caption("No IBKR account has an executed run on record yet "
                           "— only the Collective2 record is available.")
        _actual = _pnl_src == _SRC_ACTUAL
        _bh_src = _pnl_src == _SRC_BH
        # the C2 record hasn't covered 2 bars yet: stay on this source (its
        # own start date, no figures) rather than quietly showing the replay
        # under the as-published label — the replay's series only sizes the
        # date widgets below, and every figure is withheld
        _c2_pending = _actual and _bookrep is None
        # the account the as-published record is measured on, kept for the
        # wording even while the record is still pending (never mix the C2
        # account's story into an IBKR account's view)
        _rec_ibkr = _ibkr
        if _c2_pending:
            _actual = False
            _ibkr = None        # no books to measure an account against yet
        _exec_on = False        # C2 figures rebuilt from executed fills
        _fx_costs, _fx_taxes, _fx_income = False, False, fx.INCOME_DEFAULT
        def _cost_controls() -> bool:
            """Brokerage-costs radio shared by the replay and as-published
            views — on the as-published record every order is a real
            publish-to-publish trim of the C2 book."""
            return st.radio(
                "🏦 Brokerage costs", ["Without brokerage costs",
                                      "With IBKR Pro costs"],
                index=0, horizontal=True, key="overall_pnl_costs",
                help="**IBKR Pro Fixed** pricing for US stocks/ETFs on "
                     "every order the book places: $0.005/share, $1.00 "
                     "minimum, capped at 1% of trade value, plus the SEC "
                     "fee and FINRA TAF on sales. Shares are sized off "
                     "each sleeve's own price. Resizes under 0.25% of the "
                     "portfolio are skipped. All metrics, the growth "
                     "curve and portfolio value below become net of these "
                     "costs. On the as-published record the orders are the "
                     "actual publish-to-publish changes of each archived "
                     "book.") == "With IBKR Pro costs"
        def _tax_controls():
            """Taxes radio (+ income) shared by the replay and as-published views."""
            _t = st.radio(
                "🧾 Taxes", ["Without taxes", "With capital-gains taxes"],
                index=0, horizontal=True, key="overall_pnl_taxes",
                help="Federal tax on realized gains for a married-filing-"
                     "jointly household with $300–350k of other income "
                     "(2025 brackets): short-term gains (held ≤ 1 year) "
                     "at ordinary rates (24%, rising to 32% on large "
                     "gains) and long-term gains at 15%, plus the 3.8% "
                     "NIIT on both. Lots are sold FIFO; a running "
                     "short/long-term tally is kept per calendar year, "
                     "with netting, the $3,000 ordinary-income loss "
                     "offset and loss carry-forwards. Tax is accrued "
                     "when gains are realized and paid from the cash leg "
                     "at each year-end.") == "With capital-gains taxes"
            _inc = fx.INCOME_DEFAULT
            if _t:
                _inc = st.number_input(
                    "Household income (other than this portfolio)",
                    min_value=fx.INCOME_MIN, max_value=fx.INCOME_MAX,
                    value=fx.INCOME_DEFAULT, step=5_000, key="overall_pnl_income",
                    help="Between $300k and $350k. Strategy gains are stacked "
                         "on top of this income to find the bracket.")
            return _t, _inc

        if _bh_src:
            # buy & hold in the replay's shape: an equal target weight in every
            # instrument every day (renormalised over the sleeves that have
            # data), earning the UNDERLYINGS' own returns rather than the
            # sleeves' strategy returns, and never a dollar in cash.  Feeding
            # that triple through the same pipeline makes every figure below
            # the honest buy-&-hold read of the identical window.
            st.caption("P&L, performance and risk of **equal-weight buy & "
                       "hold** — an equal slice of each of the "
                       f"**{_bhrep['n_assets']} instruments** the strategy "
                       "trades, bought at the start date and **held through "
                       "every signal**, with no exits and no idle cash. This "
                       "is the *do-nothing* alternative measured over exactly "
                       "the same window, on exactly the same instruments, so "
                       "the comparison table and Growth chart below say what "
                       "the strategy's trading actually added or cost. The "
                       "book is held at equal target weight (re-balanced back "
                       "to equal daily, gross of costs), it never touches "
                       "SATA, and it is **independent of the risk profile "
                       "selected above** — changing the profile leaves every "
                       "figure in this view unchanged. Sections that only "
                       "describe a *trading* book (trade logs, realized P&L, "
                       "win rates per trade, turnover) are hidden here, "
                       "because buy & hold has exactly one position per "
                       "sleeve and never sells it. Dollar figures scale the "
                       "💼 portfolio value entered above.")
            _wf = {"weights": _bhrep["weights"], "sata": _bhrep["sata"],
                   "cash": _bhrep.get("cash"), "active": None}
            _strat_label = BH_CURVE
            # keep the as-published record alongside the strategy curves so
            # "what did trading actually add?" is one glance
            _curves_view = ({STRAT_CURVE_ACTUAL: _bookrep["equity"],
                             **_PFV["curves"]} if _bookrep is not None
                            else dict(_PFV["curves"]))
            _curve_all = _PFV["curves"][BH_CURVE]
        elif _actual and _ibkr is not None:
            _n_books = len(_bookrep["books"])
            st.caption(f"P&L, performance and risk of the **as-published "
                       f"Overall strategy book as IBKR account "
                       f"#{_ibkr['account']} executed it** — the {_n_books} "
                       f"dated target book{'s' if _n_books != 1 else ''} of "
                       f"strategy version {_ver_up}, compounded at official "
                       f"closes from the day the account first traded the "
                       f"book (**{_ibkr['start']:%b %d, %Y}**). Percentages "
                       "and risk figures are time-weighted, so deposits never "
                       "move them; **dollar figures replay the account with "
                       "the monthly deposit you set below**. Idle capital "
                       "is held as SATA/cash exactly as the book says.")
            _wf = {"weights": _bookrep["weights"], "sata": _bookrep["sata"],
                   "cash": _bookrep.get("cash"), "active": None}
            _strat_label = STRAT_CURVE_ACTUAL
            _curves_view = {STRAT_CURVE_ACTUAL: _bookrep["equity"],
                            **_PFV["curves"]}
            _curve_all = _bookrep["equity"]
            # The figures follow what the account HELD: the shares in each
            # executed run's report, marked daily at official closes, replace
            # the target-book curve (as for C2 above).  Portfolio value then
            # differs from the Executed Book's net liquidation only by the
            # cost of trading, which the IBKR Pro costs toggle takes out.
            _ix = ov.ibkr_executed_replay(
                _ibkr.get("holdings"), get_replay_closes(_bucket(), _use_snap),
                columns=(list(_px_rets.columns) if _px_rets is not None else None),
                sata_div=ov.load_sata_dividends())
            _ix_on = _ix is not None and len(_ix["equity"]) >= 2
            if _ix_on:
                _curve_all = _ix["equity"]
                _curves_view = {STRAT_CURVE_ACTUAL: _ix["equity"], **_PFV["curves"]}
                _wf = {"weights": _ix["weights"], "sata": _ix["sata"],
                       "cash": _ix["cash"], "active": None}
                st.caption(
                    f"🧾 **Figures below follow what IBKR #{_ibkr['account']} "
                    "actually held** — the shares in each executed run, marked "
                    f"at official closes through **{_ix['equity'].index[-1]:%b %d, %Y}**"
                    f"{_overlay_note(_ix['equity'].index[-1])}"
                    " — not the target books. Portfolio value therefore matches "
                    "the Executed Book's net liquidation apart from brokerage "
                    "costs: pick **With IBKR Pro costs** to take them out.")
            _dep_monthly, _dep_day, _dep_initial = _render_ibkr_deposits(_ibkr, portfolio_value)
            _fx_cols = st.columns(2)
            with _fx_cols[0]:
                _fx_costs = _cost_controls()
            with _fx_cols[1]:
                _fx_taxes, _fx_income = _tax_controls()
            _ix_drop = _ix["dropped"] if _ix_on else _bookrep["dropped"]
            if _ix_drop:
                st.caption("⚠️ Book keys not in today's universe (weight "
                           "earns nothing): "
                           + ", ".join(f"`{k}`" for k in _ix_drop))
        elif _actual:
            _n_books = len(_bookrep["books"])
            st.caption(f"P&L, performance and risk of the **as-published "
                       f"Overall strategy book, as Collective2 received it** — "
                       f"the {_n_books} dated target "
                       f"book{'s' if _n_books != 1 else ''} sent to C2 "
                       f"(`data/overall/c2_book_archive/`) since the record "
                       f"reset on **{_c2_start}**, strategy version "
                       f"{_ver_up}, compounded at official closes. The SATA "
                       "leg earns SATA's real daily return (price and "
                       "dividends; the coupon before its listing); idle cash "
                       "earns nothing, as on C2. The optimizer re-sizes the book "
                       "every morning, so **every daily trim/re-size that "
                       "really happened flows through every figure and "
                       "toggled section below** (the 🔁 toggle lists each "
                       "book and its trims). This view follows the profile "
                       "each book was *actually published under* (shown per "
                       "book below) — the risk-profile selector above does "
                       "not rewrite history. "
                       + "Dollar figures scale the 💼 portfolio value entered "
                         "above.")
            # no separate signal record exists for archived books — the trade
            # log falls back to weight-inferred signal-vs-tilt classification
            _wf = {"weights": _bookrep["weights"], "sata": _bookrep["sata"],
                   "cash": _bookrep.get("cash"), "active": None}
            _strat_label = STRAT_CURVE_ACTUAL
            _curves_view = {STRAT_CURVE_ACTUAL: _bookrep["equity"],
                            **_PFV["curves"]}
            _curve_all = _bookrep["equity"]
            # The figures follow what C2 EXECUTED: its fills, marked daily at
            # official closes, replace the target-book curve for every metric
            # (portfolio value, CAGR, drawdown, Sharpe…).  The books remain the
            # fallback while no fills can be marked, and the reconciliation
            # line below shows the gap between the two.
            _exec = ov.c2_executed_replay(
                get_c2_snapshot(_bucket()), get_c2_archive(_bucket()),
                get_replay_closes(_bucket(), _use_snap),
                columns=(list(_px_rets.columns) if _px_rets is not None
                         else None),
                marks=acpnl.executed_marks(
                    eb.account_report_paths(_pnl_rep_base) + [_EB_DIR / "executed_book.json"]),
                sata_div=ov.load_sata_dividends())
            _exec_eq = _exec["equity"] if _exec is not None else None
            _exec_on = _exec_eq is not None and len(_exec_eq) >= 2
            if _exec_on:
                _bk = _bookrep["equity"].reindex(_exec_eq.index).ffill().dropna()
                _book_end = (float(_bk.iloc[-1] / _bk.iloc[0])
                             if len(_bk) else float("nan"))
                _curve_all = _exec_eq
                _curves_view = {STRAT_CURVE_ACTUAL: _exec_eq, **_PFV["curves"]}
                # weights, SATA and cash are what C2 actually HELD each day, so
                # the trade log, win rates, attribution and sleeve tables below
                # follow the fills too
                _wf = {"weights": _exec["weights"], "sata": _exec["sata"],
                       "cash": _exec["cash"], "active": None}
                st.caption(
                    "🧾 **Figures below follow C2's executed fills** (entry and "
                    "exit prices, share counts, commissions), marked at official "
                    f"closes through **{_exec_eq.index[-1]:%b %d, %Y}**"
                    f"{_overlay_note(_exec_eq.index[-1])} — not the "
                    "target books. For reference, compounding the books alone over "
                    f"the same bars gives {(_book_end - 1) * 100:+.2f}% vs "
                    f"{(float(_exec_eq.iloc[-1]) - 1) * 100:+.2f}% executed; the "
                    "gap is fill timing/prices, commissions and share rounding. "
                    "Commissions are already inside the fills, so there is no "
                    "separate brokerage-cost option for this record.")
            else:
                st.caption("⚠️ No marked C2 fills yet — figures fall back to the "
                           "target books (modelled, not executed).")
            _render_c2_account(portfolio_value,
                               exec_ret=(float(_exec_eq.iloc[-1]) - 1.0
                                         if _exec_on else None))
            # ── realism toggles: capital-gains taxes (and IBKR costs, which
            # the executed fills already include) ──
            _fx_cols = st.columns(2)
            with _fx_cols[0]:
                _fx_costs = False       # C2's fills already carry commissions
            with _fx_cols[1]:
                _fx_taxes, _fx_income = _tax_controls()
            _drop = (_exec["dropped"] if _exec_eq is not None and len(_exec_eq) >= 2
                     else _bookrep["dropped"])
            if _drop:
                st.caption("⚠️ Keys not in today's universe (weight "
                           "earns nothing): "
                           + ", ".join(f"`{k}`" for k in _drop))
        else:
            if not _c2_pending:
                st.caption(f"P&L, performance and risk of the **daily-gated Overall "
                           f"strategy** (walk-forward replay — the same gate/tilt "
                           f"logic the live book runs, anchors re-fit each quarter on "
                           f"prior data only) measured from the start date below, "
                           f"under the risk profile selected above (currently "
                           f"**`{_profile}`**). Change the profile or the date and "
                           "every figure recomputes. Dollar figures scale the 💼 "
                           "portfolio value entered above.")
            _wf = _PFV["wf"]
            _strat_label = STRAT_CURVE
            _curves_view = _PFV["curves"]
            _curve_all = _PFV["curves"][STRAT_CURVE]
            # ── realism toggles: IBKR Pro costs and capital-gains taxes ──
            _fx_cols = st.columns(2)
            with _fx_cols[0]:
                _fx_costs = _cost_controls()
            with _fx_cols[1]:
                _fx_taxes, _fx_income = _tax_controls()
        _d0, _d1 = _curve_all.index[0].date(), _curve_all.index[-1].date()
        # the as-published (C2) record opens on the day C2 first traded it;
        # the replay and buy & hold keep their long look-back
        _c2_src = _actual or _c2_pending
        _default_start = pd.Timestamp(ov.C2_PNL_DEFAULT_START if _c2_src
                                      else "2026-03-01").date()
        if _exec_on:
            # the executed curve opens at the account's starting capital (the
            # bar before C2's first fill), but the P&L defaults to the
            # as-published start (Oct 7, 2026); earlier dates stay selectable
            _default_start = pd.Timestamp(ov.C2_PNL_DEFAULT_START).date()
        if _ibkr is not None:
            # an IBKR account's record starts the day IT first traded the
            # book — Collective2's start date plays no part
            _d0 = min(max(_d0, _ibkr["start"].date()), _d1)
            _default_start = _d0
        # a record still waiting on its first close may start after the
        # data's last bar — let the start field hold that date
        _d1_start = max(_d1, _default_start) if _c2_pending else _d1
        _today = pd.Timestamp.now(tz="America/New_York").date()
        _end_max = max(_d1, _today)
        # a new source brings its own default start — a date remembered from
        # the replay (months back) would otherwise pin the C2 record to its
        # very first bar
        _src_key = ((f"ibkr:{_ibkr['account']}" if _ibkr is not None else "actual")
                    if _c2_src else ("bh" if _bh_src else "replay"))
        # The start date is driven through Session State, never the widget's
        # ``value=``: with a key, Streamlit keeps a date_input's identity (and
        # the browser keeps showing its old date) when only ``value`` changes,
        # so clearing the key or passing a new default does NOT move the
        # field. Assigning the key before the widget is created does.
        _start_default = min(max(_default_start, _d0), _d1_start)
        if (st.session_state.get("_overall_pnl_start_src") != _src_key
                or "overall_pnl_start" not in st.session_state):
            st.session_state["overall_pnl_start"] = _start_default
            st.session_state["_overall_pnl_start_src"] = _src_key
        else:
            # switching source narrows the valid range (the as-published
            # record is younger than the replay) — clamp or the widget errors
            _remember = st.session_state["overall_pnl_start"]
            if _remember < _d0 or _remember > _d1_start:
                st.session_state["overall_pnl_start"] = min(max(_remember, _d0),
                                                            _d1_start)
        if "overall_pnl_end" in st.session_state:
            _remember_e = st.session_state["overall_pnl_end"]
            if _remember_e < _d0 or _remember_e > _end_max:
                st.session_state["overall_pnl_end"] = min(max(_remember_e, _d0),
                                                          _end_max)
        pnl_cols = st.columns([1, 1, 2])
        with pnl_cols[0]:
            _start_sel = st.date_input(
                "📅 Start date",
                min_value=_d0, max_value=_d1_start, key="overall_pnl_start",
                help="First strategy bar on/after this date becomes the cost-basis "
                     "anchor (weekends/holidays roll forward). Defaults to "
                     + ((f"{_ibkr['start']:%B %-d, %Y} — the day IBKR "
                         f"#{_ibkr['account']} first executed the book — for "
                         "this account's as-published record, ")
                        if _ibkr is not None else
                        (f"{pd.Timestamp(ov.C2_PNL_DEFAULT_START):%B %-d, %Y} — "
                         "the day Collective2 first traded the record — for the "
                         "as-published record, ")
                        if _c2_src else "")
                     + "March 1, 2026"
                     + (" for the other sources." if _c2_src else "."))
        with pnl_cols[1]:
            _end_sel = st.date_input(
                "📅 End date", value=min(max(_today, _d0), _end_max),
                min_value=_d0, max_value=_end_max, key="overall_pnl_end",
                help="Last strategy bar on/before this date closes the "
                     "measurement window (weekends/holidays roll back). "
                     "Defaults to today on every load, so the section keeps "
                     "measuring through the latest bar unless you pick an "
                     "earlier cut-off.")
        # everything below measures the [start, end] window — truncate the
        # curves / weight matrices / returns once here and every downstream
        # figure, chart and toggle follows.  _end_arg stays None while the end
        # date covers the latest bar so open positions keep counting as today.
        _end_ts = pd.Timestamp(_end_sel)
        _end_arg = None if _end_sel >= _d1 else _end_sel
        _curve_all = _curve_all.loc[:_end_ts]
        _curves_view = {k: v.loc[:_end_ts] for k, v in _curves_view.items()}
        # passive SPY buy & hold (total return) as an extra benchmark row/line
        _spy_eq = load_spy_equity()
        if _spy_eq is not None and SPY_CURVE not in _curves_view:
            _spy_eq = _spy_eq.loc[:_end_ts]
            if len(_spy_eq) >= 2:
                _curves_view[SPY_CURVE] = _spy_eq
        _wf = {"weights": _wf["weights"].loc[:_end_ts],
               "sata": _wf["sata"].loc[:_end_ts],
               # V2 SATA cap: idle capital above the cap, in cash at 0 %
               "cash": (_wf.get("cash").loc[:_end_ts]
                        if _wf.get("cash") is not None else None),
               # replay source: per-day signal truth (funded set); absent on
               # older cached replays and the as-published record
               "active": (_wf.get("active").loc[:_end_ts]
                          if _wf.get("active") is not None else None)}
        # buy & hold earns the UNDERLYINGS' returns, not the sleeves' strategy
        # returns — the attribution/daily-P&L helpers must be fed that matrix
        # or the parts stop summing to the curve
        # … and the as-published record earns its sleeves' price returns (the
        # matrix it was compounded on), so its attribution sums to its curve
        _src_rets = (_bhrep["rets"] if _bh_src
                     else (_px_rets if (_actual and _px_rets is not None) else _PFV["rets"]))
        _rets_win = _src_rets.loc[:_end_ts]
        # sleeve-inclusion gate + per-trade notionals under a daily-weight book
        _wmax = {k: float(_wf["weights"][k].max()) for k in _wf["weights"].columns}
        # buy & hold reads the share each name actually carried INSIDE the
        # window: _wmax is a peak over all history, and early on — when only a
        # few sleeves had price data — the equal split handed those few much
        # larger slices than they carry today
        _bh_w = ({k: float(_wf["weights"][k]
                           .loc[pd.Timestamp(_start_sel):].mean())
                  for k in _wf["weights"].columns} if _bh_src else {})
        # IBKR account: every $ figure below is read off the account's value on
        # the start date (not a typed constant), so a deposit made before the
        # window is in the base and one made inside it is not counted as profit.
        # Restored after this section.
        _ibkr_sim, _ibkr_sum = None, None
        if _ibkr is not None:
            _g_sim = acpnl.simulate_account(_curve_all, _ibkr["start"],
                                            _dep_initial, _dep_monthly, _dep_day,
                                            _dep_since.get(_ibkr['account']))
            _g_sum = acpnl.window_summary(_g_sim, _start_sel, _end_ts)
            if _g_sum is not None:
                portfolio_value = float(_g_sum["start_value"])
        # replay only: re-play the book in dollars with IBKR costs / taxes and
        # swap the net curve in, so every metric downstream is net of them
        _fx_sim = None
        _fx_on = (not _bh_src and not _c2_pending
                  and (_fx_costs or _fx_taxes))
        if _fx_on:
            _fx_sim = fx.simulate_frictions(
                _src_rets, _wf["weights"], _wf["sata"],
                get_sleeve_prices(_bucket(), _use_snap), _start_sel, end=_end_arg,
                portfolio_value=float(portfolio_value), costs=_fx_costs,
                taxes=_fx_taxes, income=float(_fx_income),
                sata_daily=get_sata_returns(_bucket(), _use_snap),
                cash_w=_wf.get("cash"))
            if _fx_sim is not None:
                _a0 = _fx_sim["net"].index[0]
                # apply the friction drag (net ÷ gross of the same dollar
                # re-play) to the displayed curve, so the as-published book's
                # own fill timing is kept and only costs/taxes are layered on
                _drag = (_fx_sim["net"] / _fx_sim["gross"])
                _net_curve = _curve_all.copy()
                _tail = _curve_all.loc[_a0:]
                _net_curve.loc[_a0:] = _tail * _drag.reindex(_tail.index).ffill()
                _curve_all = _net_curve
                _curves_view = {**_curves_view,
                                (STRAT_CURVE_ACTUAL if _actual else STRAT_CURVE):
                                _net_curve}
        _sm = None if _c2_pending else ov.slice_metrics(_curve_all, _start_sel)
        if _ibkr is not None and _sm is not None:
            _ibkr_sim = acpnl.simulate_account(_curve_all, _ibkr["start"],
                                               _dep_initial, _dep_monthly, _dep_day,
                                            _dep_since.get(_ibkr['account']))
            _ibkr_sum = acpnl.window_summary(_ibkr_sim, _start_sel, _end_ts)
        if _c2_pending and _rec_ibkr is not None:
            st.info(f"🎯 IBKR #{_rec_ibkr['account']}'s as-published record "
                    f"is measured from the day the account first executed the "
                    f"book (**{_rec_ibkr['start']:%b %d, %Y}**), but no "
                    f"published book of strategy version {_ver_up} is on "
                    "record for it yet — P&L, performance and risk appear "
                    "here once one is. Pick **🧪 Walk-forward replay** above "
                    "for the full-history back-test meanwhile.")
        elif _c2_pending:
            st.info(f"🎯 The as-published record **follows the books "
                    f"Collective2 receives** and was reset to start on "
                    f"**{_c2_start}**; it is measured from the "
                    f"**{_start_sel:%b %d, %Y}** close. So far {_n_c2} "
                    f"book{'s' if _n_c2 != 1 else ''} "
                    f"{'has' if _n_c2 == 1 else 'have'} been sent to C2 — "
                    "P&L, performance and risk appear here once a completed "
                    "close after the start is in the data (normally the next "
                    "morning's refresh). Pick **🧪 Walk-forward replay** above "
                    "for the full-history back-test meanwhile.")
        elif _sm is None and _ibkr is not None and _start_sel >= _d1:
            st.info(f"🎯 IBKR #{_ibkr['account']}'s as-published record is "
                    f"measured from the **{_start_sel:%b %d, %Y}** close, when "
                    "the account first executed the book, so there is no P&L "
                    "until the next completed close is in the data. Pick an "
                    f"earlier start (from {_d0}) to include the record's "
                    "opening bar.")
        elif _sm is None and _actual and _start_sel >= _d1:
            st.info("🎯 The as-published record is measured from the "
                    f"**{_start_sel:%b %d, %Y}** close, when Collective2 "
                    "first held the book, so there is no P&L until the next "
                    "completed close is in the data. Pick an earlier start "
                    f"(from {_d0}) to include the record's opening bar.")
        elif _sm is None:
            st.warning("Not enough strategy history between those dates — pick "
                       "an earlier start or a later end "
                       f"(data runs {_d0} → {_d1}).")
        else:
            # window label for every toggle/chart below: "since <start>" while
            # the end date covers the latest bar, "<start> → <end>" otherwise
            _win_lbl = (f"since {_sm['start'].strftime('%b %d, %Y')}"
                        if _end_arg is None else
                        f"{_sm['start'].strftime('%b %d, %Y')} → "
                        f"{_sm['end'].strftime('%b %d, %Y')}")
            _pnl_d = _sm["total_ret"] * portfolio_value
            _end_v = portfolio_value * (1 + _sm["total_ret"])
            if _ibkr_sum is not None:
                _pnl_d, _end_v = _ibkr_sum["pnl"], _ibkr_sum["end_value"]
            _src_note = (f"as-published <b style='color:{_sv.BADGE_COLOR}'>"
                         f"{_ver_up}</b> record"
                         + (f" · IBKR #{_ibkr['account']}" if _ibkr is not None else "")
                         + f" · {_n_books} "
                         f"book{'s' if _n_books != 1 else ''}" if _actual
                         else (f"equal-weight buy &amp; hold · "
                               f"{_bhrep['n_assets']} instruments" if _bh_src
                               else f"profile <code>{_profile}</code>"))
            with pnl_cols[2]:
                st.markdown(
                    f"<div style='font-size:13px;color:#64748b;padding-top:30px'>"
                    f"Measured <b>{_sm['start'].strftime('%b %d, %Y')} → "
                    f"{_sm['end'].strftime('%b %d, %Y')}</b> · {_sm['days']} trading "
                    f"days · {_src_note}</div>",
                    unsafe_allow_html=True)
            # The walk-forward replay has been invested for years; the C2
            # as-published record opened in cash and only became comparable
            # at its first fill.  A window that starts before that close
            # compares an invested book with a cash one — say so, and give
            # both figures from the first fill so the like-for-like read is
            # one glance, not a second date pick.
            if not _actual and not _bh_src:
                try:
                    _c2s, _c2a, _ = _c2_snapshot_with_prices()
                    _c2log = ov.c2_trade_log(_c2s, _c2a) if _c2s else []
                    _c2_first = min((r["entry_date"] for r in _c2log
                                     if r["entry_date"] is not None), default=None)
                    if _c2_first is not None and _sm["start"] < _c2_first <= _sm["end"]:
                        _c2eq = ov.c2_executed_equity(
                            _c2s, _c2a, get_replay_closes(_bucket(), _use_snap))
                        _c2eq = (_c2eq.loc[_c2_first:_sm["end"]]
                                 if _c2eq is not None else None)
                        _rp = _curve_all.loc[_c2_first:_sm["end"]]
                        if _c2eq is not None and len(_c2eq) > 1 and len(_rp) > 1:
                            st.caption(
                                f"ℹ️ The Collective2 as-published record opened in "
                                f"cash and first filled at the "
                                f"**{_c2_first:%b %d, %Y}** close, so this window "
                                "compares an invested replay with a cash account "
                                "until then. From that close: replay "
                                f"**{(_rp.iloc[-1] / _rp.iloc[0] - 1) * 100:+.2f}%**, "
                                f"C2 record **{(_c2eq.iloc[-1] / _c2eq.iloc[0] - 1) * 100:+.2f}%** "
                                f"(to {_sm['end']:%b %d}). Start both there for a "
                                "like-for-like comparison.")
                except Exception:
                    pass
            if _fx_on and _fx_sim is not None:
                _fx_gross_end = portfolio_value * float(_fx_sim["gross"].iloc[-1])
                _fx_bits = [f"gross ${_fx_gross_end:,.0f}"]
                if _fx_costs:
                    _fx_bits.append(f"IBKR commissions & fees "
                                    f"**${_fx_sim['commissions']:,.0f}** "
                                    f"({_fx_sim['orders']:,} orders)")
                if _fx_taxes:
                    _fx_bits.append(f"capital-gains tax (paid + accrued) "
                                    f"**${_fx_sim['taxes']:,.0f}**")
                st.caption("🏦🧾 Net of frictions — " + " · ".join(_fx_bits)
                           + f" → net ${portfolio_value*float(_fx_sim['net'].iloc[-1]):,.0f}. "
                           "Every metric, the growth curve and portfolio value "
                           "below are net; the trade log / attribution tables "
                           "show the gross book.")
                if _fx_taxes and _fx_sim["years"]:
                    with st.expander("🧾 Realized gains & tax by calendar year"):
                        _ytab = pd.DataFrame([{
                            "Year": f"{y['year']}" + (" (to date)" if y.get("partial") else ""),
                            "ST gains": y["st_gain"], "ST losses": -y["st_loss"],
                            "LT gains": y["lt_gain"], "LT losses": -y["lt_loss"],
                            "Net ST": y["net_st"], "Net LT": y["net_lt"],
                            "Loss carried in (ST/LT)": y["carry_in_st"] + y["carry_in_lt"],
                            "Tax": y["tax"]} for y in _fx_sim["years"]])
                        st.dataframe(
                            _ytab.style.format({c: "${:,.0f}" for c in _ytab.columns
                                                if c != "Year"}),
                            hide_index=True, use_container_width=True)
                        st.caption("Federal only (no state tax), MFJ 2025 brackets "
                                   "held constant, wash-sale rules ignored, "
                                   "unrealized gains untaxed. Tax on the "
                                   "current year is an accrual that moves with "
                                   "each realized gain.")
            pm = st.columns(6)
            _pl_lbl = "Buy & hold P&L" if _bh_src else "Strategy P&L"
            # the delta's sign leads, so Streamlit's arrow and colour follow it
            pm[0].metric(_pl_lbl, ov.pct_sig2(_sm['total_ret']),
                         delta=ov.signed_delta(
                             f"${abs(_pnl_d):,.0f} on ${_ibkr_sum['contributed']:,.0f} "
                             "contributed" if _ibkr_sum is not None else
                             f"${abs(_pnl_d):,.0f} on ${portfolio_value:,.0f}",
                             _pnl_d < 0))
            pm[1].metric("Portfolio value now", f"${_end_v:,.0f}",
                         delta=f"{_sm['cagr']*100:+.1f}% CAGR")
            pm[2].metric("Max drawdown since start", f"{_sm['mdd']*100:.1f}%",
                         help="Deepest peak-to-trough fall measured from the chosen "
                              "start date, not from back-test inception.")
            pm[3].metric("Sharpe (ann.)", f"{_sm['sharpe']:.2f}",
                         delta=f"vol {_sm['vol']*100:.0f}%", delta_color="off")
            # Calmar = CAGR / |max drawdown| over the same re-based window
            _calmar = (_sm['cagr'] / abs(_sm['mdd'])) if _sm['mdd'] < 0 else None
            pm[4].metric("Calmar", f"{_calmar:.2f}" if _calmar is not None else "—",
                         help="CAGR ÷ |max drawdown| since the chosen start date. "
                              "Shows — when the window had no drawdown.")
            # Profit factor = gross gains ÷ gross losses of the daily P&L
            # over the same window
            _pf_r = _curve_all.loc[_sm['start']:_sm['end']].pct_change().dropna()
            _pf_loss = float(-_pf_r[_pf_r < 0].sum())
            _pf = float(_pf_r[_pf_r > 0].sum()) / _pf_loss if _pf_loss > 0 else None
            pm[5].metric("Profit factor", f"{_pf:.2f}" if _pf is not None else "—",
                         help="Sum of winning-day returns ÷ |sum of losing-day "
                              "returns| since the chosen start date. Above 1 "
                              "means gains outweigh losses. Shows — when the "
                              "window had no losing day.")
            if _exec_on and _actual and _ibkr is None:
                try:
                    _rc_s, _rc_a, _rc_p = _c2_snapshot_with_prices()
                    _rc = ov.c2_reconciliation(
                        ov.c2_account_summary(_rc_s, _rc_a, _rc_p), _exec_eq,
                        _sm["start"], _sm["end"], float(portfolio_value),
                        float(_end_v), book_eq=_bookrep["equity"])
                except Exception:
                    _rc = None
                if _rc is not None:
                    with st.expander("🔎 Reconcile with the C2 account's "
                                     "Total portfolio value"):
                        st.caption(
                            "Why *Portfolio value now* and the 📡 account's "
                            "*Total portfolio value* differ — each step moves "
                            "one thing, and the steps add up exactly.")
                        _rc_rows = [{"Step": "Portfolio value now (this window)",
                                     "Change": None,
                                     "Running value": _rc["strategy_value"]}]
                        _rc_rows += [{"Step": s["label"], "Change": s["delta"],
                                      "Running value": s["value"]}
                                     for s in _rc["steps"]]
                        _rc_rows.append({"Step": "= C2 Total portfolio value",
                                         "Change": None,
                                         "Running value": _rc["c2_value"]})
                        st.dataframe(
                            pd.DataFrame(_rc_rows).style.format(
                                {"Change": lambda v: "" if pd.isna(v) else _sd_usd(v),
                                 "Running value": "${:,.0f}"}),
                            hide_index=True, use_container_width=True)
                        _ex = _rc["execution"]
                        if _ex is not None:
                            st.caption(
                                "**Execution shortfall** (same bars, since C2's "
                                f"first fill): target books compounded "
                                f"**{_ex['book_ret']*100:+.2f}%** → C2 executed "
                                f"**{_ex['exec_ret']*100:+.2f}%** = "
                                f"**{_ex['shortfall']*100:+.2f} pp** "
                                f"({_sd_usd(_ex['shortfall_usd'])} at "
                                f"${portfolio_value:,.0f}) from fill prices, "
                                "timing, share rounding and commissions. Watch "
                                "this one over time — a growing gap is an "
                                "execution problem, not a strategy one.")
                        st.caption(
                            "Set the 📅 Start date to C2's first-fill day and "
                            "the 'before the start date' step goes to zero. "
                            "The last step is C2's own report and is usually a "
                            "snapshot-timing or missing-mark effect — treat "
                            "the fills-based figure as the reliable one.")
            if _ibkr_sum is not None:
                _render_ibkr_summary(_ibkr, _ibkr_sum, _sm, _dep_monthly, _dep_day, _ibkr_sim)
            # per-asset since-start reads (also feed the blend-level trade stats)
            _pa = ov.per_asset_slice_metrics(_results_v, _start_sel, end=_end_arg)
            if _bh_src:
                # buy & hold never trades: exactly one position per sleeve,
                # opened at the anchor and still open at the end.  The
                # blend-level trade counters therefore become a held-position
                # read — how many sleeves are held, and how many are in profit
                # — off the same per-asset rows, judged on the BUY & HOLD leg.
                _bh_rows = [p for p in _pa
                            if p["bh"] and _bh_w.get(p["key"], 0) > 0.0005]
                _bh_wins = sum(1 for p in _bh_rows if p["bh"]["total_ret"] > 0)
                _ots = dict(n_trades=len(_bh_rows), n_open=len(_bh_rows),
                            wins=_bh_wins, n_sleeves=len(_bh_rows),
                            win_rate=(_bh_wins / len(_bh_rows))
                            if _bh_rows else None)
            else:
                _ots = ov.overall_trade_stats(_pa, _wmax)
            # winning-days read conditioned on days with risk on — SATA-only
            # days would otherwise count as tiny guaranteed wins
            _dw = ov.daily_win_stats(_curve_all, _start_sel,
                                     active=_wf["weights"].sum(axis=1))
            # the day-by-day ticket log behind the 🧾 section below — computed
            # once here because the ACTUAL win rate metric needs it on every
            # load, and handed to the toggle so the log is never diffed twice
            _dtl_memo = {}

            def _get_dtl():
                if "v" not in _dtl_memo:
                    _dtl_memo["v"] = ov.daily_trade_log(
                        _wf["weights"], _wf["sata"], _start_sel,
                        returns=_rets_win, active=_wf.get("active"))
                return _dtl_memo["v"]

            # buy & hold never sells, so it has no realized ticket to judge —
            # the extra column only exists for the two trading sources
            _tws = None if _bh_src else ov.trade_log_win_stats(_get_dtl())
            pm2 = st.columns(6 if _bh_src else 7)
            # buy & hold is invested every single day, so the "(invested)"
            # qualifier — and the SATA caveat behind it — mean nothing there
            _wd_lbl = "Winning days" if _bh_src else "Winning days (invested)"
            _wd_help = ("Share of days the equal-weight book closed up. Buy & "
                        "hold is fully invested every day, so this counts "
                        "every trading day in the window. The Wilson 95% "
                        "interval says how seriously to take the headline: "
                        "over a short window a coin flip sits inside it."
                        if _bh_src else
                        "Share of days the blend closed up, counting ONLY days "
                        "it actually held a position — fully-in-cash days are "
                        "excluded so the steady SATA yield can't inflate the "
                        "rate. The Wilson 95% interval says how seriously to "
                        "take the headline: with few invested days a coin "
                        "flip sits inside it.")
            if _dw is None or _dw["win_rate"] is None:
                pm2[0].metric(_wd_lbl, "—",
                              delta=f"all-days {_sm['win_days']*100:.0f}%",
                              delta_color="off",
                              help="No days with risk deployed in this window "
                                   "— the book sat fully in SATA cash.")
            else:
                pm2[0].metric(
                    _wd_lbl, f"{_dw['win_rate']*100:.0f}%",
                    delta=(f"{_dw['wins']}/{_dw['n_active']}d · CI "
                           f"{_dw['ci_lo']*100:.0f}–{_dw['ci_hi']*100:.0f}%"),
                    delta_color="off", help=_wd_help)
            pm2[1].metric("Best day", f"{_sm['best_day']*100:+.2f}%")
            pm2[2].metric("Worst day", f"{_sm['worst_day']*100:+.2f}%")
            if _dw is None or _dw["win_rate"] is None:
                pm2[3].metric("Trading days", f"{_sm['days']}")
            else:
                pm2[3].metric(
                    "Daily edge" if _bh_src else "Daily edge (invested)",
                    f"{_dw['expectancy']*100:+.2f}%",
                    delta=(f"W {_dw['avg_win']*100:+.2f}% · "
                           f"L {_dw['avg_loss']*100:+.2f}%"),
                    delta_color="off",
                    help="Mean return per invested day — win rate × average "
                         "winning day + loss rate × average losing day. The "
                         "number that actually compounds: a high win rate "
                         "with a negative edge still loses money.")
            if _bh_src:
                pm2[4].metric("Instruments held", f"{_ots['n_trades']}",
                              delta="all still open — never sold",
                              delta_color="off",
                              help="One position per instrument, bought at the "
                                   "start date and held to the end of the "
                                   "window. Buy & hold places no other trade, "
                                   "so there are no round-trips to count.")
                pm2[5].metric(
                    "Sleeves in profit",
                    "—" if _ots["win_rate"] is None else f"{_ots['win_rate']*100:.0f}%",
                    delta=(f"{_ots['wins']}/{_ots['n_trades']} up"
                           if _ots["n_trades"] else None),
                    delta_color="off",
                    help="Share of the held instruments whose own buy-&-hold "
                         "return is positive over this window — the "
                         "buy-&-hold analogue of the strategy's trade win "
                         "rate, judged on the one open position per sleeve.")
            else:
                pm2[4].metric("Trades (incl. open)", f"{_ots['n_trades']}",
                              delta=f"{_ots['n_open']} open" if _ots["n_open"] else "all closed",
                              delta_color="off",
                              help="Round-trip trades across every sleeve the optimal "
                                   "blend holds (weight > 0) that were open at any point "
                                   "since the start date — including trades entered "
                                   "before it — plus currently-open positions.")
                pm2[5].metric("Win rate",
                              "—" if _ots["win_rate"] is None else f"{_ots['win_rate']*100:.0f}%",
                              delta=f"{_ots['wins']}/{_ots['n_trades']} won" if _ots["n_trades"] else None,
                              delta_color="off",
                              help="Winning trades out of all counted trades: closed "
                                   "trades on their realised return, open positions on "
                                   "their current unrealised P&L. Measured on each "
                                   "SLEEVE'S OWN strategy trades, whether or not the "
                                   "blend had capital in that sleeve — see **Actual "
                                   "win rate** for the book's own tickets.")
                # the win rate BEHIND THE REALIZED P&L: every sale ticket the
                # selected source's book actually executed in this window (🚦
                # exit-signal closes + ⚖️ tilt trims), judged on the realized
                # return of the slice sold.  Same tickets the 🧾 trade log
                # lists and 💰 realized P&L by asset rolls up — so the number
                # moves with the performance-source toggle, unlike Win rate.
                _awr_help = (
                    "Winning **tickets the book actually executed** out of "
                    "every sale it made in this window — each 🚦 exit-signal "
                    "close and ⚖️ daily-tilt trim, judged on the realized "
                    "return of the slice sold over its average cost. This is "
                    "the win rate the **realized P&L was earned through**: "
                    "the same tickets the 🧾 daily trade log lists and the 💰 "
                    "realized P&L by asset table rolls up, from the "
                    + ("**as-published books**" if _actual
                       else "**walk-forward replay**")
                    + " selected above. Positions still open count for "
                      "nothing here — their P&L is unrealised, so no ticket "
                      "exists yet. The Wilson 95% interval says how seriously "
                      "to take it: over a handful of tickets a coin flip sits "
                      "inside it.")
                if _tws is None:
                    pm2[6].metric("Actual win rate", "—", delta="no sales yet",
                                  delta_color="off",
                                  help=_awr_help + " Nothing has been sold in "
                                       "this window, so there is no realized "
                                       "ticket to judge.")
                else:
                    # the mix matters as much as the rate: a book that trims
                    # daily books many small winning tickets against a few
                    # full exits, so spell the split out rather than let one
                    # headline stand for both kinds of decision
                    pm2[6].metric(
                        "Actual win rate", f"{_tws['win_rate']*100:.0f}%",
                        delta=(f"{_tws['wins']}/{_tws['n_tickets']} tickets · "
                               f"CI {_tws['ci_lo']*100:.0f}–"
                               f"{_tws['ci_hi']*100:.0f}%"),
                        delta_color="off",
                        help=_awr_help + _no_tex(
                            f" In this window: **{_tws['n_sells']} 🚦 "
                            f"exit-signal close"
                            f"{'s' if _tws['n_sells'] != 1 else ''}** "
                            f"({_tws['sell_wins']} won) and "
                            f"**{_tws['n_trims']} ⚖️ tilt trim"
                            f"{'s' if _tws['n_trims'] != 1 else ''}** "
                            f"({_tws['trim_wins']} won), averaging "
                            f"{_tws['avg_win']*100:+.1f}% on a winner and "
                            f"{_tws['avg_loss']*100:+.1f}% on a loser, for "
                            f"**${_tws['net']*portfolio_value:+,.0f}** "
                            "realized in total on the 💼 portfolio value."))

            # Benchmark comparison over the SELECTED window — is the strategy
            # earning its keep?  In as-published mode the walk-forward replay
            # stays in as a benchmark row, so record-vs-simulation is one
            # glance.
            #
            # A curve whose history starts AFTER the chosen start date cannot
            # cover the window: slice_metrics anchors it at its own first bar
            # instead, and the growth chart re-bases it there too, so its line
            # enters mid-chart at break-even.  That is honest arithmetic but it
            # is not the same measurement as the other rows — the as-published
            # record begins the day the current strategy version was stamped,
            # so with an earlier start date its row simply stops responding to
            # the date picker while every other row moves.  Mark those rows
            # with the window they ACTUALLY cover (the same "since <date>"
            # convention the per-asset table below uses) and mute the figures,
            # rather than presenting them as like-for-like.
            _bench_rows = []
            for _nm, _cv in _curves_view.items():
                _bm_sm = ov.slice_metrics(_cv, _start_sel)
                if _bm_sm:
                    _bench_rows.append((_nm, _bm_sm))
            _n_short = sum(1 for _nm, _m in _bench_rows
                           if _m["start"] > _sm["start"])
            if len(_bench_rows) > 1:
                bh = ("<tr style='background:#f1f5f9;font-size:12px;text-align:left'>"
                      "<th style='padding:6px 10px'>Strategy</th>"
                      "<th style='text-align:right'>P&amp;L</th>"
                      "<th style='text-align:right'>$ on portfolio</th>"
                      "<th style='text-align:right'>Max DD</th>"
                      "<th style='text-align:right'>Sharpe</th></tr>")
                br = []
                for _nm, _m in _bench_rows:
                    _hi = "background:#eff6ff;font-weight:700;" if _nm == _strat_label else ""
                    _short = _m["start"] > _sm["start"]
                    _pc = C_BUY if _m["total_ret"] >= 0 else C_EXIT
                    if _short:
                        # not the selected window — say so, and stop the number
                        # reading as comparable to the rows above it
                        _pc = "#94a3b8"
                        _note = (f"<div style='font-size:10px;color:#b45309'>"
                                 f"⚠️ shorter history — measured "
                                 f"{_m['start'].strftime('%b %d, %Y')} → "
                                 f"{_m['end'].strftime('%b %d, %Y')} "
                                 f"({_m['days']} of {_sm['days']} bars), "
                                 f"not comparable to the rows above</div>")
                    else:
                        _note = ""
                    br.append(
                        f"<tr style='border-bottom:1px solid #eef2f7;{_hi}'>"
                        f"<td style='padding:6px 10px'>{_nm}"
                        f"{' ◄ this strategy' if _nm == _strat_label else ''}"
                        f"{_note}</td>"
                        f"<td style='text-align:right;color:{_pc};font-weight:600'>"
                        f"{_m['total_ret']*100:+.1f}%</td>"
                        f"<td style='text-align:right;color:{_pc};"
                        f"font-variant-numeric:tabular-nums'>"
                        f"${_m['total_ret']*portfolio_value:+,.0f}</td>"
                        f"<td style='text-align:right;color:"
                        f"{_pc if _short else C_EXIT}'>{_m['mdd']*100:.1f}%</td>"
                        f"<td style='text-align:right;color:{_pc}'>"
                        f"{_m['sharpe']:.2f}</td></tr>")
                st.markdown(f"<div style='overflow-x:auto;margin:8px 0;'>"
                            f"<table style='width:100%;border-collapse:collapse'>{bh}{''.join(br)}</table></div>",
                            unsafe_allow_html=True)
                if _n_short:
                    st.caption(
                        f"⚠️ {_n_short} row"
                        + ("s have" if _n_short != 1 else " has")
                        + " **less history than the window you picked**, so "
                          "it is measured from its own first bar instead — "
                          "greyed out above, and on the chart below its line "
                          "starts mid-plot at the break-even level rather than "
                          "at the left edge. Its P&L does **not** answer the "
                          "same question as the other rows and will not change "
                          "as you move the start date earlier. Pick a start "
                          "date inside every curve's history to compare them "
                          "like for like.")

            # equity curve re-based to the portfolio value at the chosen start
            _fig_pnl = go.Figure()
            # every non-selected curve is a thin benchmark line; the selected
            # source is always the bold black one — assigned LAST so it wins
            # even when it shares a name with a benchmark (buy & hold does)
            _pnl_styles = {"Equal-weight strategies": ("#0ea5e9", 1.5),
                           BH_CURVE: ("#94a3b8", 1.5),
                           SPY_CURVE: ("#f97316", 1.5),
                           STRAT_CURVE: ("#7c3aed", 1.5),
                           STRAT_CURVE_ACTUAL: ("#16a34a", 1.5)}
            _pnl_styles[_strat_label] = ("#111827", 3)
            for _nm, _cv in _curves_view.items():
                _sub = _cv.loc[pd.Timestamp(_start_sel):]
                if len(_sub) < 2:
                    continue
                _c, _w = _pnl_styles.get(_nm, ("#888", 1.5))
                if _ibkr_sim is not None and _nm == _strat_label:
                    _nm = f"{_nm} — no deposits"
                # a curve with less history is re-based at its OWN first bar,
                # so its line enters mid-plot at break-even while the others
                # have been compounding since the left edge.  Name it for what
                # it is, and dash it, so the chart is not read as one window.
                _late = _sub.index[0] > pd.Timestamp(_sm["start"])
                _fig_pnl.add_trace(go.Scatter(
                    x=_sub.index, y=(_sub / _sub.iloc[0]).to_numpy() * portfolio_value,
                    name=(f"{_nm} (from {_sub.index[0].strftime('%b %d, %Y')})"
                          if _late else _nm),
                    line=dict(color=_c, width=_w,
                              dash="dot" if _late else "solid")))
            if _ibkr_sim is not None:
                _av = _ibkr_sim.loc[pd.Timestamp(_sm["start"]):]
                _fig_pnl.add_trace(go.Scatter(
                    x=_av.index, y=_av["value"].to_numpy(),
                    name=f"IBKR #{_ibkr['account']} account value (with deposits)",
                    line=dict(color="#111827", width=3)))
                _contrib = _av["contributed"] - float(_av["contributed"].iloc[0]) \
                    + float(_av["value"].iloc[0])
                _fig_pnl.add_trace(go.Scatter(
                    x=_av.index, y=_contrib.to_numpy(), name="Money put in",
                    line=dict(color="#94a3b8", width=1.5, dash="dash", shape="hv")))
            _fig_pnl.add_hline(y=portfolio_value, line_dash="dot",
                               line_color="#cbd5e1",
                               annotation_text="break-even", annotation_font_size=10)
            _add_version_markers(_fig_pnl, _sm["start"], _sm["end"],
                                 combined=(_pnl_ver == "combined"))
            _src_title = ((f"IBKR #{_ibkr['account']} as-published books ({_ver_up})"
                           if _ibkr is not None else f"as-published books ({_ver_up})")
                          if _actual
                          else ("equal-weight buy & hold" if _bh_src
                                else f"`{_profile}` profile"))
            _fig_pnl.update_layout(
                height=340, margin=dict(t=30, b=10, l=10, r=10),
                yaxis_title="Portfolio value ($)", hovermode="x unified",
                legend=dict(orientation="h", y=1.1),
                title=dict(text=(f"IBKR #{_ibkr['account']} account value "
                                 f"{_win_lbl} — starts ${portfolio_value:,.0f}, "
                                 f"monthly deposits included" if _ibkr_sim is not None
                                 else f"Growth of ${portfolio_value:,.0f} "
                                      f"{_win_lbl} — {_src_title}"),
                           font_size=13))
            st.plotly_chart(_fig_pnl, use_container_width=True)
            if _bh_src:
                st.caption("📌 **Equal-weight buy & hold**: an equal slice of "
                           "every instrument, put on at the anchor close and "
                           "held to the end of the window — no entries, no "
                           "exits, no cash leg. The book is re-balanced back "
                           "to equal weight daily and marked at official "
                           "closes, gross of commissions, fills and any "
                           "re-balance costs. The strategy curves plotted "
                           "alongside run on the same instruments, so where "
                           "they cover the same window the gap between the "
                           "lines is what the trading rules added or cost — "
                           "a dotted line is one with less history, re-based "
                           "at its own first bar, not comparable across the "
                           "full span. Not investment advice.")
            elif _ibkr is not None:
                st.caption(f"📌 IBKR #{_ibkr['account']}'s **as-published "
                           "record**: each day compounds the published book "
                           "from the previous bar's close — weights, daily "
                           "optimizer trims, SATA leg (its real return) and cash "
                           "remainder — from the day the account first "
                           "executed it. Marked at official closes, gross of "
                           "commissions/fills (the ✅ Executed Book app's IBKR "
                           "view is the fills-level record). Not investment "
                           "advice.")
            elif _actual:
                st.caption("📌 The **as-published record**: each day compounds "
                           "the book Collective2 actually received from the "
                           "previous bar's close — weights, daily optimizer "
                           "trims, SATA leg (its real return) and cash remainder (earning "
                           "nothing) exactly as sent. Marked at official "
                           "closes, gross of commissions/fills (the ✅ Executed "
                           "Book app's C2 view is the fills-level record). "
                           "Not investment advice.")
            else:
                st.caption("⚠️ Simulated performance of the daily-gated strategy under "
                           "the selected risk profile (idle capital earning SATA), "
                           "assuming entry at the close of the anchor bar. The replay is "
                           "walk-forward — anchor weights re-fit each quarter start on "
                           "prior data only, priorities from as-of inputs lagged one bar — so "
                           "no figure uses information from after the day it describes. "
                           "Not investment advice.")

            # ── daily % allocation — the book behind the curve above ─────────
            if st.toggle(f"📊 Daily % allocation by asset {_win_lbl} — every "
                         "asset's share of the book through time (toggle on/off)",
                         key="overall_alloc_history_pnl"):
                st.plotly_chart(
                    _alloc_area_fig(
                        _wf["weights"].loc[pd.Timestamp(_start_sel):],
                        _wf["sata"].loc[pd.Timestamp(_start_sel):],
                        f"Daily % allocation {_win_lbl} — every asset "
                        f"plus SATA (stacks to 100%)"),
                    use_container_width=True)
                st.caption("The exact book the P&L above compounds each day, "
                           "**one colour per signal group** (e.g. ₿ BTC covers "
                           "BTC·MSTR·MSTU·ETH — hover any band for that day's "
                           "per-asset split); grey on top is idle cash in "
                           "**SATA**. "
                           + ("Bands are flat by construction: every "
                              "instrument carries the same target weight "
                              "every day and nothing is ever parked in cash, "
                              "so the SATA band stays at zero. A band steps "
                              "where a sleeve's price history begins and the "
                              "equal split is spread across one more name — "
                              "and on **weekends**, where the equity sleeves "
                              "have no bar and the split falls to the crypto "
                              "names that do (the same convention the "
                              "Equal-weight Buy & Hold benchmark line has "
                              "always used)."
                              if _bh_src else
                              "Bands widen and narrow daily as "
                              + ("the published books trim and re-size "
                                 "positions — even when no Action signal "
                                 "changes." if _actual else
                                 "priorities move — even when no Action "
                                 "signal changes.")))

            # per-day $ / % P&L off the same weights + returns as the P&L-by-
            # asset attribution — shared by the trade log's Day-P&L column and
            # the 📆 Daily P&L chart, and exact for both sources.  LAZY: the
            # series are computed only when a toggle that needs them is
            # actually on, so the default page load pays nothing for these
            # sections.  (The trade-log diff itself is no longer deferred —
            # the Actual win rate metric above needs it on every load — but it
            # is memoised in _get_dtl, so the toggle re-uses that one call.)
            _dpl_memo = {}

            def _get_dpl():
                if "v" not in _dpl_memo:
                    _dpl_memo["v"] = ov.pnl_daily_replay(
                        _rets_win, _wf["weights"], _wf["sata"], _start_sel,
                        sata_daily=get_sata_returns(_bucket(), _use_snap))
                return _dpl_memo["v"]

            # exact per-sleeve attribution of the window's P&L — the
            # per-asset table, 📊 P&L-by-asset, ⚡ capital efficiency and 💡
            # trade efficiency all need the identical call, so make it once
            _att_memo = {}

            def _get_att():
                if "v" not in _att_memo:
                    _att_memo["v"] = ov.pnl_attribution_replay(
                        _rets_win, _wf["weights"], _wf["sata"], _start_sel,
                        sata_daily=get_sata_returns(_bucket(), _use_snap))
                return _att_memo["v"]

            # exact per-sleeve ledger (realized/unrealized/deployed) —
            # shared by 💰 realized P&L, 🥧 capital traded and ⚡ capital
            # efficiency, computed once on first use
            _rlz_memo = {}

            def _get_rlz():
                if "v" not in _rlz_memo:
                    _rlz_memo["v"] = ov.realized_pnl_by_asset(
                        _wf["weights"], _wf["sata"], _start_sel, _rets_win,
                        active=_wf.get("active"),
                        sata_daily=get_sata_returns(_bucket(), _use_snap),
                        include_sata=True)
                return _rlz_memo["v"]

            # ── daily trade log — every buy/sell the daily book ordered ──────
            # (both sources: the source radio above decides which weight
            # matrix — as-published books or walk-forward replay — feeds it)
            if not _bh_src and st.toggle(
                    f"🧾 Daily trade log {_win_lbl} — positions bought "
                    "& sold day by day, with each day's P&L (toggle on/off)",
                    key="overall_daily_trade_log"):
                _dtl = _get_dtl()
                # the as-published record maps each day to the newest book
                # published STRICTLY BEFORE it, so the book committed this
                # morning (as_of = the last completed bar) is in no weights
                # row yet and its ticket cannot reach the log until the next
                # bar prints.  List those publishes separately — marked, and
                # without P&L, since the bar they will earn has not happened —
                # so an open/close shows up the day it is published instead of
                # the log looking a day behind the Targetbook.  _bk_status
                # explains the other reason the log can look stale: a run of
                # identical publishes (a position simply running) produces no
                # tickets at all.
                # (both only make sense while the window still runs to the
                # latest bar — with an earlier end date picked, the log
                # stopping short is the user's own cut-off, not the archive's)
                _dtl_pending, _bk_status = [], None
                if _actual and _bookrep is not None and _end_arg is None \
                        and len(_wf["weights"]):
                    _bk_status = ov.book_change_status(_bookrep["books"])
                    _dtl_pending = ov.pending_book_tickets(
                        _bookrep["books"], _wf["weights"].index[-1])
                # THE DAY'S OWN P&L, AT THE DAY'S OWN CLOSE: a row is dated at
                # the close its ticket executed at and needs the NEXT weight
                # row to exist, so the newest bar never carries one — the book
                # put on at its close only publishes tomorrow morning.  Its
                # P&L, though, is decided the moment the bar prints (the book
                # already in the matrix earned it), so the table used to sit a
                # day behind every evening for no reason.  Post that bar now as
                # a ticket-less row and let the ticket fill in tomorrow, when
                # the publish turns it into a ⏳ pending row at the same date.
                _dtl_tail = None
                if _end_arg is None:
                    _dtl_tail = ov.pnl_only_tail_row(
                        _wf["weights"], _wf["sata"], _start_sel,
                        logged=[d["date"] for d in _dtl_pending + _dtl])
                _dtl_rows = ([_dtl_tail] if _dtl_tail else []) \
                    + _dtl_pending + _dtl
                _dtl_buys = sum(d["n_buys"] for d in _dtl)
                _dtl_sells = sum(d["n_sells"] for d in _dtl)
                _dtl_resz = sum(d["n_resize"] for d in _dtl)
                _dpl = _get_dpl()
                st.caption(f"**{_dtl_buys} "
                           f"buy{'s' if _dtl_buys != 1 else ''} · "
                           f"{_dtl_sells} "
                           f"sell{'s' if _dtl_sells != 1 else ''} · "
                           f"{_dtl_resz} tilt "
                           f"re-size{'s' if _dtl_resz != 1 else ''} across "
                           f"{len(_dtl)} trading "
                           f"day{'s' if len(_dtl) != 1 else ''}.** "
                           "Every position **bought and sold, day by day**, as "
                           "the "
                           + ("**as-published books**" if _actual
                              else "**walk-forward replay**")
                           + " (per the performance-source toggle above) "
                           "re-shaped the book: **🚦 signal changes** open "
                           "(green) or fully close (red) a sleeve when its "
                           "Action signal flips, while **⚖️ daily tilt "
                           "adjustments** re-size positions already held — "
                           "the daily optimizer's adds and trims"
                           + (" (inferred from the archived weights — no "
                              "separate signal record exists for published "
                              "books)" if _actual else
                              " (classified off the actual signal record, "
                              "so an optimizer re-size through zero stays a "
                              "tilt)")
                           + ". Every sale — a 🚦 sell signal or a ⚖️ tilt "
                           "trim — also carries the **realized P&L "
                           "on the slice sold** — measured over the "
                           "position's **average cost**: tilt adds raise "
                           "the basis at the price actually paid, daily "
                           "re-balance flows included, and a position that "
                           "fully closes restarts its basis on re-entry "
                           "(held-at-first-bar positions start theirs at "
                           "that bar's close) — plus the **exact $ gain or "
                           "loss locked in on the dollars sold**, from the "
                           "ledger's actual flows on the blend's compounded "
                           "value path (not a weight×portfolio-value "
                           "approximation), scaled by the 💼 portfolio "
                           "value; an exit-signal sale also lists the "
                           "**average-cost basis** of the position it "
                           "closed. Each row is "
                           "the trade ticket executed at that bar's close "
                           "(the book earns from the next bar — the "
                           "decided-at-previous-close convention), newest "
                           "first; days with no changes are omitted — a run "
                           "of publishes that repeated the previous book is "
                           "summarised in one 🟰 row, so the table always "
                           "reaches the newest archived book instead of "
                           "simply ending, and a book already published but "
                           "not yet earning (its first bar has not printed) "
                           "leads the table marked ⏳. **The day that just "
                           "closed posts its P&L immediately**, marked 🔔: "
                           "the bar's P&L is settled the moment it prints "
                           "(the book that earned it was put on at the "
                           "previous close), while the ticket executed at "
                           "*this* close is only known once tomorrow "
                           "morning's book publishes — so the row appears "
                           "at the close with its P&L and fills in its "
                           "trades the next morning, instead of the whole "
                           "row waiting a day. If tomorrow's publish repeats "
                           "today's book, nothing traded at this close and "
                           "the row folds into the 🟰 summary. "
                           "**≈ $ traded** scales the day's gross weight "
                           "movement (Σ|Δweight|) by the 💼 portfolio value; "
                           "turnover is one-way (½·Σ|Δweight|, cash leg "
                           "included), matching the published-book trims. "
                           "**Day P&L** is what the whole book earned or lost "
                           "over that bar, in dollars on the 💼 portfolio "
                           "value and in % — set up by the *previous* close's "
                           "book; the row's own trades start earning from the "
                           "next bar. **Day P&L breakdown** splits that same "
                           "figure by what the row's ticket did to each "
                           "sleeve: **that single bar's** P&L on positions "
                           "closed by **🚦 sell signals**, on **⚖️ "
                           "tilt-adjusted** positions (re-sized at the close "
                           "— partly realized, partly still held), the "
                           "**unrealized** move on positions simply **📦 "
                           "held** that day, and 💵 SATA interest on idle "
                           "cash — the parts sum to the Day P&L (zero parts "
                           "are omitted; positions bought at the close show "
                           "up from the next bar). **The two P&L views "
                           "purposely differ**: a sale chip's P&L is the "
                           "trade's realized gain **since its entry** "
                           "(lifetime, over average cost), while the "
                           "breakdown's 🚦/⚖️ lines are that one day's move "
                           "on those sleeves — a position can lose money on "
                           "its final bar yet still close at a lifetime "
                           "profit. The anchor bar's opening "
                           "book is the cost basis, so the log starts with "
                           "the changes after it. (The 📆 Daily P&L toggle "
                           "below charts every day, quiet ones included.)")
                if not _dtl_rows:
                    st.info("The book never changed in this window — no daily "
                            "trades to list.")
                else:
                    def _dtl_chip(a):
                        _cc = C_BUY if a["delta"] > 0 else C_EXIT
                        if a["action"] == "buy":
                            _lbl = f"{a['key']} <b>bought +{a['w1']*100:.1f}%</b>"
                        elif a["action"] == "sell":
                            _lbl = f"{a['key']} <b>sold −{a['w0']*100:.1f}%</b>"
                        else:
                            _lbl = (f"{a['key']} {a['w0']*100:.1f}→"
                                    f"{a['w1']*100:.1f}% "
                                    f"<b>({a['delta']*100:+.1f})</b>")
                        # every sale — an 🚦 exit-signal close or a ⚖️ tilt
                        # trim / re-size through zero — shows what the slice
                        # actually realized: the ledger's exact dollar flows
                        # on the compounded value path (per $1 at the anchor
                        # close, scaled by the 💼 portfolio value)
                        if (a["delta"] < 0 and a.get("pnl") is not None
                                and a["pnl"] > -1):
                            if a.get("sold") is not None:
                                _sold = a["sold"] * portfolio_value
                                _basis = a["basis"] * portfolio_value
                            else:      # ledger flow unavailable — approximate
                                _sold = abs(a["delta"]) * portfolio_value
                                _basis = _sold / (1 + a["pnl"])
                            _pd = _sold - _basis
                            _pc = C_BUY if a["pnl"] >= 0 else C_EXIT
                            _lbl += (f" · <span style='color:{_pc}'>"
                                     f"P&amp;L {a['pnl']*100:+.1f}% "
                                     f"${_pd:+,.0f}</span>")
                            if a["signal_change"]:
                                # exit-signal close: also show the average-
                                # cost basis of the position sold
                                _lbl += (f" · <span style='color:#64748b'>"
                                         f"cost basis ${_basis:,.0f}</span>")
                        return f"<span style='color:{_cc}'>{_lbl}</span>"

                    _dh = ("<tr style='background:#f1f5f9;font-size:12px;"
                           "text-align:left'>"
                           "<th style='padding:6px 10px'>Executed at close</th>"
                           "<th style='padding-left:10px'>🚦 Signal changes "
                           "(bought / sold)</th>"
                           "<th style='padding-left:10px'>⚖️ Daily tilt "
                           "adjustments (re-sizes)</th>"
                           "<th style='text-align:right'>Turnover</th>"
                           "<th style='text-align:right'>≈ $ traded</th>"
                           "<th style='text-align:right;padding-left:10px'>"
                           "Day P&amp;L breakdown</th>"
                           "<th style='text-align:right'>Day P&amp;L</th></tr>")
                    _drs = []
                    # WHY THE NEWEST ROW CAN BE DAYS OLD: a publish that
                    # repeats the previous book — the normal state while
                    # positions simply run at their caps — produces no ticket,
                    # so the log legitimately stops at the last book that
                    # moved.  Say so in the table itself, at the top, or a
                    # current record is indistinguishable from a broken feed.
                    if (_bk_status and _bk_status["quiet"]
                            and _bk_status["quiet_from"] is not None
                            and _bk_status["quiet_from"]
                            >= pd.Timestamp(_start_sel)):
                        _q_n = _bk_status["quiet"]
                        _drs.append(
                            f"<tr style='background:#f8fafc;"
                            f"border-bottom:1px solid #eef2f7'>"
                            f"<td colspan='7' style='padding:7px 10px;"
                            f"font-size:11.5px;color:#475569'>"
                            f"🟰 <b>{_bk_status['quiet_from']:%b %d}"
                            f" – {_bk_status['latest']:%b %d, %Y}</b> — "
                            f"the publisher committed {_q_n} further "
                            f"book{'s' if _q_n != 1 else ''}, each identical "
                            f"to the one before it (0.0% turnover), so there "
                            f"is <b>no ticket to log</b> for those days: the "
                            f"positions simply ran. The record is current "
                            f"through <b>{_bk_status['latest']:%b %d, %Y}</b>."
                            f"</td></tr>")
                    # the newest bar leads the table even before its ticket
                    # exists (🔔 — P&L settled at this close, trades due with
                    # tomorrow's publish), then any published-but-not-yet-
                    # earning book (⏳ — same ticket shape, its own first bar
                    # has not printed); both flagged so neither is ever read
                    # as settled record
                    for _d in _dtl_rows:
                        _sig = " · ".join(_dtl_chip(a) for a in _d["actions"]
                                          if a["signal_change"])
                        _tilt = " · ".join(_dtl_chip(a) for a in _d["actions"]
                                           if not a["signal_change"])
                        _none = "<span style='color:#94a3b8'>—</span>"
                        _pl_s = _bd_s = _none
                        # the just-closed bar: its P&L is settled, its ticket
                        # is not (tomorrow's publish carries it), so say so in
                        # the trade columns rather than leaving a bare dash
                        # that reads as "the book did nothing today"
                        if _d.get("pnl_only"):
                            _sig = _tilt = (
                                "<span style='color:#94a3b8;font-size:11px'>"
                                "awaiting tomorrow's publish</span>")
                        if _dpl is not None and _d["date"] in _dpl["total"].index:
                            _pl_v = float(_dpl["total"].loc[_d["date"]]) \
                                * portfolio_value
                            _pl_r = float(_dpl["ret"].loc[_d["date"]])
                            _pl_c = C_BUY if _pl_v >= 0 else C_EXIT
                            _pl_s = (f"<span style='color:{_pl_c};"
                                     f"font-weight:700'>${_pl_v:+,.0f}</span>"
                                     f"<div style='font-size:10px;"
                                     f"color:#94a3b8'>{_pl_r*100:+.2f}%</div>")
                            # split the same Day P&L by what this row's
                            # ticket did to each sleeve — the parts sum to
                            # the Day P&L column exactly
                            _row_pk = _dpl["per_key"].loc[_d["date"]]
                            _sig_k = [a["key"] for a in _d["actions"]
                                      if a["signal_change"]]
                            _tlt_k = [a["key"] for a in _d["actions"]
                                      if not a["signal_change"]]
                            _v_sig = float(_row_pk.reindex(_sig_k)
                                           .fillna(0.0).sum()) \
                                * portfolio_value
                            _v_tlt = float(_row_pk.reindex(_tlt_k)
                                           .fillna(0.0).sum()) \
                                * portfolio_value
                            _v_hld = float(_row_pk.drop(_sig_k + _tlt_k,
                                                        errors="ignore")
                                           .sum()) * portfolio_value
                            _v_csh = float(_dpl["sata"].loc[_d["date"]]) \
                                * portfolio_value
                            _bd_parts = [
                                (_bl, _bv) for _bl, _bv in
                                (("🚦 sold", _v_sig), ("⚖️ tilt", _v_tlt),
                                 ("📦 held", _v_hld), ("💵 cash", _v_csh))
                                if abs(_bv) >= 0.5]
                            if _bd_parts:
                                _bd_s = "".join(
                                    f"<div style='white-space:nowrap'>"
                                    f"<span style='color:#64748b'>{_bl}</span> "
                                    f"<span style='color:"
                                    f"{C_BUY if _bv >= 0 else C_EXIT};"
                                    f"font-weight:600'>${_bv:+,.0f}</span>"
                                    f"</div>"
                                    for _bl, _bv in _bd_parts)
                        _drs.append(
                            f"<tr style='border-bottom:1px solid #eef2f7'>"
                            f"<td style='padding:6px 10px;font-weight:700;"
                            f"font-variant-numeric:tabular-nums;"
                            f"white-space:nowrap'>"
                            f"{_d['date'].strftime('%b %d, %Y')}"
                            + ("<div style='font-size:9.5px;font-weight:600;"
                               "color:#b45309'>⏳ published — earns from the "
                               "next bar</div>" if _d.get("pending") else "")
                            + ("<div style='font-size:9.5px;font-weight:600;"
                               "color:#0369a1'>🔔 P&amp;L posted at this "
                               "close — ticket lands tomorrow</div>"
                               if _d.get("pnl_only") else "")
                            + f"</td>"
                            f"<td style='padding:6px 10px;font-size:11.5px'>"
                            f"{_sig or _none}</td>"
                            f"<td style='padding:6px 10px;font-size:11.5px'>"
                            f"{_tilt or _none}</td>"
                            + (f"<td style='text-align:right'>{_none}</td>"
                               f"<td style='text-align:right'>{_none}</td>"
                               if _d.get("pnl_only") else
                               f"<td style='text-align:right;font-weight:600'>"
                               f"{_d['turnover']*100:.1f}%</td>"
                               f"<td style='text-align:right;"
                               f"font-variant-numeric:tabular-nums'>"
                               f"${_d['gross']*portfolio_value:,.0f}</td>")
                            + f"<td style='text-align:right;padding:6px 0 6px "
                              f"10px;font-size:10.5px;"
                              f"font-variant-numeric:tabular-nums'>{_bd_s}</td>"
                              f"<td style='text-align:right;"
                              f"font-variant-numeric:tabular-nums'>{_pl_s}</td>"
                              f"</tr>")
                    st.markdown(
                        f"<div style='overflow-x:auto;max-height:440px;"
                        f"overflow-y:auto;margin:8px 0;'>"
                        f"<table style='width:100%;border-collapse:collapse'>"
                        f"{_dh}{''.join(_drs)}</table></div>",
                        unsafe_allow_html=True)
                # coverage line: which archive the rows came from and how
                # far it reaches, so "the newest row is dated X" is always
                # readable against "the record runs to Y" — printed whether
                # or not the window happened to contain any ticket
                if _bk_status:
                    st.caption(
                        f"📌 Archive coverage: **{_bk_status['n_books']} "
                        f"published book"
                        f"{'s' if _bk_status['n_books'] != 1 else ''}** "
                        f"through **{_bk_status['latest']:%b %d, %Y}**"
                        + (f", last one that changed the book "
                           f"**{_bk_status['last_change']:%b %d, %Y}**"
                           if _bk_status["last_change"] is not None
                           else ", none of which changed the book")
                        + f" · P&L window's last bar "
                          f"**{_wf['weights'].index[-1]:%b %d, %Y}**"
                        + (f" · {len(_dtl_pending)} ticket"
                           f"{'s' if len(_dtl_pending) != 1 else ''} "
                           "published but not yet earning (⏳ above)"
                           if _dtl_pending else "")
                        + (f" · {_dtl_tail['date']:%b %d, %Y} posted at its "
                           "own close, ticket due with tomorrow's publish "
                           "(🔔 above)" if _dtl_tail else "")
                        + ". A book that repeats the previous one is not a "
                          "missing row — it is a day the strategy chose to "
                          "hold.")

            # ── daily trade log position log — the positions behind the sales ──
            # (the 🧾 log's sell-side chips re-cut as positions: one row per
            # 🚦 sell-signal close or ⚖️ tilt trim, with the lot's real entry,
            # plus every lot still open — the 📜 trade log's shape, but from
            # what the BOOK held rather than the per-asset engines)
            if not _bh_src and st.toggle(
                    f"📒 Daily Trade Log Position Log {_win_lbl} — positions "
                    "sold day by day through sell signals & optimizer tilts, "
                    "plus those still open (toggle to show)",
                    key="overall_daily_position_log"):
                _res_by_key = {r["key"]: r for r in _results_v}
                # the as-published record trades on Collective2: list C2's
                # own fills (dates, prices, net P&L) rather than the book's
                # weight diffs priced at official closes
                # (the C2 account only — an IBKR account's log never shows
                # Collective2's fills)
                _c2_snap, _c2_arch, _c2_px = (_c2_snapshot_with_prices()
                                              if _actual and _ibkr is None
                                              else (None, [], {}))
                _pl_c2 = _c2_snap is not None
                if _pl_c2:
                    _w0, _w1 = pd.Timestamp(_start_sel), _end_ts
                    _pl = [r for r in ov.c2_trade_log(_c2_snap, _c2_arch, _c2_px)
                           if (r["open"] and _end_arg is None)
                           or (not r["open"] and r["exit_date"] is not None
                               and _w0 <= r["exit_date"] <= _w1)]
                else:
                    _closes = {k: ov.asset_close_series(r)
                               for k, r in _res_by_key.items()}
                    _pl = ov.daily_position_log(
                        _wf["weights"], _wf["sata"], _start_sel, _rets_win,
                        active=_wf.get("active"),
                        closes={k: v for k, v in _closes.items()
                                if v is not None},
                        log=_get_dtl())
                _pl_open = [r for r in _pl if r["open"]]
                _pl_sold = [r for r in _pl if not r["open"]]
                _pl_sig = sum(r["reason"] == "signal" for r in _pl_sold)
                _pl_rlz = sum(r["pnl_usd"] for r in _pl_sold
                              if r["pnl_usd"] is not None) * portfolio_value
                if _pl_c2:
                    _pl_pend = sum(1 for r in _pl_sold if r["pending"])
                    st.caption(
                        f"**{len(_pl_sold)} closed trade"
                        f"{'s' if len(_pl_sold) != 1 else ''}"
                        + (f" ({_pl_pend} awaiting C2's fill)" if _pl_pend else "")
                        + f" · {len(_pl_open)} position"
                        f"{'s' if len(_pl_open) != 1 else ''} still open · "
                        f"realized {'-' if _pl_rlz < 0 else '+'}\\${abs(_pl_rlz):,.0f}.** "
                        "**📡 Collective2's own fills** — the account of "
                        "record. **Entry / Exit** are the dates C2 filled "
                        "(New York), **Entry / Exit px** C2's volume-weighted "
                        "average fill prices, **\\$ P&L** C2's net P&L "
                        "(commission included); open positions are at C2's "
                        "average fill, marked at the live / last price. A "
                        "position C2 has already closed but whose trade has "
                        "not reached the committed snapshot yet shows "
                        "**⏳ fill pending** (it fills in with the next C2 "
                        "sync). Every \\$ figure is scaled from C2's starting "
                        "cash to the 💼 portfolio value "
                        f"(\\${portfolio_value:,.0f}). Newest first.")
                if not _pl_c2:
                    st.caption(f"**{len(_pl_sold)} sale"
                               f"{'s' if len(_pl_sold) != 1 else ''} "
                               f"({_pl_sig} 🚦 sell signal"
                               f"{'s' if _pl_sig != 1 else ''} · "
                               f"{len(_pl_sold) - _pl_sig} ⚖️ tilt) · "
                               f"{len(_pl_open)} position"
                               f"{'s' if len(_pl_open) != 1 else ''} still open · "
                               f"realized ${_pl_rlz:+,.0f}.** "
                               "The actual positions the "
                               + ("**as-published books**" if _actual
                                  else "**walk-forward replay**")
                               + " held, re-cut from the 🧾 daily trade log's "
                               "sell side: one row per sale — a **🚦 sell signal** "
                               "that closed the position, or a **⚖️ optimizer "
                               "tilt** that trimmed it (*trimmed* — the rest is "
                               "still held) or re-sized it through zero "
                               "(*closed*) — plus every position **still open** "
                               "(highlighted, unrealised). **Entry** is the close "
                               "the position was opened at (its real entry, even "
                               "before the start date — the same lifetime view "
                               "as the 📜 trade log); **Entry / Exit px** are the "
                               "instrument's official close that filled the book "
                               "— a weekend/holiday book fills at the next "
                               "session's close and is dated that day "
                               "(**⏳ pending** until that close is in the data). "
                               "**Return** is the sale's gain over the position's "
                               "**average cost** — tilt adds raise the cost at "
                               "the price paid, daily re-balance flows included "
                               "— on the sleeve's strategy returns, so a day the "
                               "sleeve's own engine was flat earns 0% even if "
                               "the price moved. **Cost basis** and **$ P&L** "
                               "are the ledger's exact flows scaled to the 💼 "
                               "portfolio value at the start date — the same "
                               "figures the 🧾 log's sale chips show. Newest "
                               "first.")
                if not _pl:
                    st.info("The book held nothing and sold nothing in this "
                            "window — no positions to list.")
                else:
                    _plh = ("<tr style='background:#f1f5f9;font-size:12px;"
                            "text-align:left'>"
                            "<th style='padding:6px 10px'>Instrument</th>"
                            "<th>Status</th>"
                            "<th>Sold via</th>"
                            "<th style='text-align:right'>Entry</th>"
                            "<th style='text-align:right'>Entry px</th>"
                            "<th style='text-align:right'>Exit</th>"
                            "<th style='text-align:right'>Exit / last px</th>"
                            "<th style='text-align:right'>Days</th>"
                            "<th style='text-align:right'>Return</th>"
                            "<th style='text-align:right'>Cost basis</th>"
                            "<th style='text-align:right;padding-right:10px'>"
                            "$ P&amp;L</th></tr>")

                    def _pl_px(v):
                        return "—" if v is None else (
                            f"${v:,.2f}" if v < 1000 else f"${v:,.0f}")

                    def _pl_dt(v):
                        return "—" if v is None else \
                            pd.Timestamp(v).strftime("%b %d, %Y")

                    _plr = []
                    for t in _pl:
                        _m = _res_by_key.get(t["key"], {})
                        _ret = t["ret"]
                        _rc = "#94a3b8" if _ret is None else (
                            C_BUY if _ret >= 0 else C_EXIT)
                        _bg = "background:#fffbeb;" if t["open"] else ""
                        if t["reason"] == "c2" or (t["open"] and _pl_c2):
                            _wt = f" {t['shares']:g} sh"
                        if t["open"]:
                            _status = (f"<span style='background:{C_HOLD}22;"
                                       f"color:{C_HOLD};font-weight:700;"
                                       f"font-size:10px;padding:1px 6px;"
                                       f"border-radius:6px'>OPEN</span>")
                            _via = ("<span style='color:#94a3b8;"
                                    "font-size:11px'>— still held</span>")
                            if not _pl_c2:
                                _wt = f" wt {t['w1']*100:.1f}%"
                        elif t["reason"] == "c2":
                            _status = (f"<span style='color:#94a3b8;"
                                       f"font-size:11px'>{t['status']}</span>")
                            _via = ("⏳ C2 fill pending" if t["pending"]
                                    else "📡 C2 fill")
                        else:
                            _status = (f"<span style='color:#94a3b8;"
                                       f"font-size:11px'>{t['status']}</span>")
                            _via = ("🚦 sell signal" if t["reason"] == "signal"
                                    else "⚖️ optimizer tilt")
                            _wt = (f" wt {t['w0']*100:.1f}→"
                                   f"{t['w1']*100:.1f}%")
                        _usd = None if t["pnl_usd"] is None else \
                            t["pnl_usd"] * portfolio_value
                        _usd_s = ("—" if _usd is None else
                                  f"<span style='color:"
                                  f"{C_BUY if _usd >= 0 else C_EXIT}'>"
                                  f"${_usd:+,.0f}</span>")
                        _bas_s = ("—" if t["basis"] is None else
                                  f"${t['basis'] * portfolio_value:,.0f}")
                        _unreal = ("<div style='font-size:10px;color:#94a3b8;"
                                   "font-weight:400'>unrealised</div>"
                                   if t["open"] else "")
                        _plr.append(
                            f"<tr style='border-bottom:1px solid #eef2f7;{_bg}'>"
                            f"<td style='padding:6px 10px;font-weight:700;"
                            f"white-space:nowrap'>"
                            f"{_m.get('emoji', '')} {t['key']}"
                            f"{_kind_badge(_m['kind']) if _m.get('kind') else ''}"
                            f"<span style='font-size:11px;color:#94a3b8;"
                            f"font-weight:400'>{_wt}</span></td>"
                            f"<td>{_status}</td>"
                            f"<td style='font-size:11.5px'>{_via}</td>"
                            f"<td style='text-align:right;"
                            f"font-variant-numeric:tabular-nums'>"
                            f"{_pl_dt(t['entry_date'])}</td>"
                            f"<td style='text-align:right;"
                            f"font-variant-numeric:tabular-nums'>"
                            f"{_pl_px(t['entry_px'])}</td>"
                            f"<td style='text-align:right;"
                            f"font-variant-numeric:tabular-nums'>"
                            f"{_pl_dt(t['exit_date'])}</td>"
                            f"<td style='text-align:right;"
                            f"font-variant-numeric:tabular-nums'>"
                            f"{'⏳ pending' if t.get('pending') else _pl_px(t['exit_px'])}</td>"
                            f"<td style='text-align:right'>"
                            f"{'—' if t['days'] is None else t['days']}</td>"
                            f"<td style='text-align:right;font-weight:700;"
                            f"color:{_rc}'>"
                            f"{_pct(_ret * 100 if _ret is not None else None)}"
                            f"{_unreal}</td>"
                            f"<td style='text-align:right;"
                            f"font-variant-numeric:tabular-nums'>{_bas_s}</td>"
                            f"<td style='text-align:right;padding-right:10px;"
                            f"font-variant-numeric:tabular-nums'>{_usd_s}</td>"
                            f"</tr>")
                    st.markdown(
                        f"<div style='overflow-x:auto;max-height:440px;"
                        f"overflow-y:auto;margin:8px 0;'>"
                        f"<table style='width:100%;border-collapse:collapse'>"
                        f"{_plh}{''.join(_plr)}</table></div>",
                        unsafe_allow_html=True)

            # ── realized P&L by asset — what the sell tickets locked in ──────
            # (the 🧾 trade log's ⚖️ tilt trims + 🚦 sell signals rolled up
            # per sleeve — realized-only, per-trade approximation: it does
            # NOT reconcile to the exact 📊 P&L-by-asset attribution)
            if not _bh_src and st.toggle(
                    f"💰 Realized P&L by asset {_win_lbl} — % and $ locked "
                    "in by daily tilt trims & sell signals (toggle to show)",
                    key="overall_realized_pnl_by_asset"):
                # the ledger reports every held sleeve — this chart shows the
                # ones that sold a ticket plus bought-&-held sleeves with open
                # P&L (a zero realized bar with its unrealized extension)
                _rlz = {k: r for k, r in _get_rlz().items()
                        if r["n_trims"] + r["n_sells"] > 0
                        or abs(r["unrealized"] * portfolio_value) >= 0.5}
                if not _rlz:
                    st.info("No position was held with open P&L or "
                            "trimmed/sold in this window — nothing to show.")
                else:
                    st.caption("**The P&L locked in by sales — "
                               "window-anchored so it reconciles.** An "
                               "average-cost ledger runs per sleeve on the "
                               + ("**as-published books**" if _actual
                                  else "**walk-forward replay**")
                               + " from the start date: a position already "
                               "held at the anchor takes its basis at the "
                               "anchor close (the same convention as the "
                               "headline P&L), buys raise the basis at the "
                               "price actually paid, and **every implied "
                               "daily re-balance flow is counted** — "
                               "including the small drift trades below the "
                               "🧾 log's listing threshold — on the blend's "
                               "compounding value path. Each solid bar "
                               "(**realized**) plus its lighter extension "
                               "(**unrealized** on a still-open position) "
                               "therefore **equals that sleeve's 📊 "
                               "P&L-by-asset bar to float precision**; a "
                               "sleeve flat at the window end shows "
                               "realized = attribution exactly. The % "
                               "label is the money-weighted realized "
                               "return on the capital sold "
                               "(Σproceeds/Σcost − 1); hover for the "
                               "tilt-vs-signal split (tilt includes "
                               "re-balance flows), ticket counts and "
                               "dollars sold. **SATA** is a line of its own: "
                               "the gain on every slice it hands over to a "
                               "new entry (price move + dividends, split on "
                               "hover) is realized there. Sleeves that never sold "
                               "show no solid bar — only their lighter "
                               "open-position extension. (The 🧾 trade-log chips "
                               "measure each ticket from the position's "
                               "own entry — trade-lifetime accounting — so "
                               "individual chips won't sum to these bars.) "
                               "Dollar figures scale the 💼 portfolio "
                               "value.")
                    _rb = []
                    for k, r in _rlz.items():
                        _em = (by_key.get(k)
                               or ov.ASSET_META.get(k, {})).get("emoji", "")
                        _n_t, _n_s = r["n_trims"], r["n_sells"]
                        _unrl = r["unrealized"] * portfolio_value
                        _hov = (
                            "no sales yet — held since entry" if
                            _n_t + _n_s == 0 else
                            f"{_n_t} tilt trim{'s' if _n_t != 1 else ''} "
                            f"(${r['pnl_tilt']*portfolio_value:+,.0f} incl. "
                            f"re-balance flows) · "
                            f"{_n_s} signal sell{'s' if _n_s != 1 else ''} "
                            f"(${r['pnl_signal']*portfolio_value:+,.0f}) · "
                            f"${r['proceeds']*portfolio_value:,.0f} sold")
                        if k == "SATA":
                            _hov = (
                                f"{_n_t} funding trim{'s' if _n_t != 1 else ''} "
                                f"· ${r['proceeds']*portfolio_value:,.0f} sold"
                                f"<br>realized: price "
                                f"${r['pnl_price']*portfolio_value:+,.0f} "
                                f"(buy/sell) + dividends "
                                f"${r['pnl_div']*portfolio_value:+,.0f}")
                            if abs(_unrl) >= 0.5:
                                _hov += (
                                    f"<br>still held: price "
                                    f"${r['unrealized_price']*portfolio_value:+,.0f}"
                                    f" + dividends "
                                    f"${r['unrealized_div']*portfolio_value:+,.0f}"
                                    f" unrealized · total "
                                    f"${r['total']*portfolio_value:+,.0f} = "
                                    f"its 📊 P&L-by-asset bar")
                        elif abs(_unrl) >= 0.5:
                            _hov += (f"<br>still open: ${_unrl:+,.0f} "
                                     f"unrealized · total "
                                     f"${r['total']*portfolio_value:+,.0f} "
                                     f"= its 📊 P&L-by-asset bar")
                        else:
                            _hov += ("<br>position closed — equals its "
                                     "📊 P&L-by-asset bar")
                        _rb.append((
                            f"{_em} {k}".strip(),
                            r["pnl"] * portfolio_value,
                            r["ret"],
                            C_BUY if r["pnl"] >= 0 else C_EXIT,
                            _hov, _unrl))
                    _rb.sort(key=lambda b: b[1] + b[5])
                    _rlz_tot = sum(b[1] for b in _rb)
                    _unrl_tot = sum(b[5] for b in _rb)
                    _rlz_cost = sum(r["cost"] for r in _rlz.values())
                    _rlz_ret = (sum(r["proceeds"] for r in _rlz.values())
                                / _rlz_cost - 1) if _rlz_cost > 0 else 0.0
                    fig_rlz = go.Figure(go.Bar(
                        y=[b[0] for b in _rb],
                        x=[b[1] for b in _rb],
                        orientation="h", name="realized",
                        marker_color=[b[3] for b in _rb],
                        text=[f"${v:+,.0f} · {rr*100:+.1f}%" if rr or v
                              else ""
                              for _, v, rr, _c, _h, _u in _rb],
                        textposition="outside", cliponaxis=False,
                        customdata=[[b[4]] for b in _rb],
                        hovertemplate="%{y}: <b>$%{x:+,.0f}</b> realized"
                                      "<br>%{customdata[0]}<extra></extra>"))
                    _has_unrl = any(abs(b[5]) >= 0.5 for b in _rb)
                    if _has_unrl:
                        # lighter stacked extension: realized + unrealized
                        # = the sleeve's exact 📊 attribution bar
                        fig_rlz.add_trace(go.Bar(
                            y=[b[0] for b in _rb],
                            x=[b[5] for b in _rb],
                            orientation="h", name="unrealized (open)",
                            marker=dict(
                                color=[C_BUY if b[5] >= 0 else C_EXIT
                                       for b in _rb],
                                opacity=0.4,
                                line=dict(color="#94a3b8", width=1)),
                            text=[f"${b[5]:+,.0f} open" if b[1] == 0
                                  and abs(b[5]) >= 0.5 else ""
                                  for b in _rb],
                            textposition="outside", cliponaxis=False,
                            hovertemplate="%{y}: <b>$%{x:+,.0f}</b> "
                                          "unrealized on the open position"
                                          "<extra></extra>"))
                    fig_rlz.add_vline(x=0, line_color="#94a3b8", line_width=1)
                    fig_rlz.update_layout(
                        barmode="relative",
                        height=max(280, 26 * len(_rb) + 80),
                        margin=dict(t=40, b=10, l=10, r=110),
                        showlegend=_has_unrl,
                        legend=dict(orientation="h", yanchor="bottom", y=1.0,
                                    xanchor="right", x=1.0),
                        xaxis_title="$ P&L since start (realized + open)",
                        title=dict(text=f"Realized P&L per asset — "
                                        f"${_rlz_tot:+,.0f} locked in "
                                        f"({_rlz_ret*100:+.1f}% on the "
                                        f"capital sold)"
                                        + (f" · ${_unrl_tot:+,.0f} "
                                           f"unrealized on open positions"
                                           if _has_unrl else ""),
                                   font_size=13))
                    st.plotly_chart(fig_rlz, use_container_width=True)

            # ── daily P&L — what the book made or lost, every single day ─────
            # (both sources, off the same day-axis attribution as the column
            # above — bars sum exactly to the headline Strategy P&L dollars)
            if st.toggle(
                    f"📆 Daily P&L {_win_lbl} — every day's $ "
                    "and % result, split by sleeve on hover (toggle on/off)",
                    key="overall_daily_pnl"):
                _dpl = _get_dpl()
                if _dpl is None:
                    st.info("Not enough blend history after that date — "
                            "no daily P&L to chart.")
                else:
                    st.caption("What the "
                               + ("**as-published book**" if _actual
                                  else ("**equal-weight buy-&-hold book**"
                                        if _bh_src else
                                        "**walk-forward replay book**"))
                               + " (per the performance-source toggle above) "
                               "**earned or lost each trading day**: green "
                               "bars are up days, red bars down days, "
                               "**every day included**"
                               + ("" if _bh_src else
                                  " (unlike the 🧾 trade log, which lists "
                                  "only days that traded)") + ". "
                               "Each day's blend return is scaled by the "
                               "book's compounded value at the previous "
                               "close, so the bars **sum exactly to the "
                               "headline Strategy P&L dollar figure** for "
                               "this source and start date. Hover any bar "
                               "for the day's **% return and per-sleeve "
                               "split** (largest contributors, SATA "
                               "included); the anchor bar is the cost basis "
                               "and earns nothing. Dollar figures scale the "
                               "💼 portfolio value entered above.")
                    _dd = _dpl["total"].iloc[1:] * portfolio_value
                    _dr = _dpl["ret"].iloc[1:]
                    _dp_hov = []
                    for _dt in _dd.index:
                        _parts = [(k, float(_dpl["per_key"].at[_dt, k])
                                   * portfolio_value)
                                  for k in _dpl["per_key"].columns]
                        _parts = [p for p in _parts if abs(p[1]) >= 0.5]
                        _parts.sort(key=lambda p: -abs(p[1]))
                        _more = len(_parts) - 5
                        _txt = " · ".join(f"{k} ${v:+,.0f}"
                                          for k, v in _parts[:5])
                        if _more > 0:
                            _txt += f" · +{_more} more"
                        _sata_v = float(_dpl["sata"].loc[_dt]) * portfolio_value
                        if abs(_sata_v) >= 0.5:
                            _txt = ((_txt + " · ") if _txt else "") + \
                                f"💵 SATA ${_sata_v:+,.0f}"
                        _dp_hov.append(_txt or "book flat — no deployed P&L")
                    fig_dp = go.Figure(go.Bar(
                        x=_dd.index, y=_dd.to_numpy(),
                        marker_color=[C_BUY if v >= 0 else C_EXIT
                                      for v in _dd],
                        customdata=[[r * 100, h]
                                    for r, h in zip(_dr, _dp_hov)],
                        hovertemplate="%{x|%b %d, %Y}: <b>$%{y:+,.0f}</b> "
                                      "(%{customdata[0]:+.2f}%)<br>"
                                      "%{customdata[1]}<extra></extra>"))
                    fig_dp.add_hline(y=0, line_color="#94a3b8", line_width=1)
                    _n_up = int((_dd > 0).sum())
                    _n_all = int(len(_dd))
                    fig_dp.update_layout(
                        height=340, margin=dict(t=30, b=10, l=10, r=10),
                        yaxis_title="Day P&L ($)",
                        title=dict(
                            text=f"Daily P&L on ${portfolio_value:,.0f} — "
                                 f"sums to ${_dd.sum():+,.0f} · "
                                 f"{_n_up}/{_n_all} days up",
                            font_size=13))
                    st.plotly_chart(fig_dp, use_container_width=True)
                    _bd, _wd = _dd.idxmax(), _dd.idxmin()
                    st.caption(f"Best day **{_bd.strftime('%b %d, %Y')}** "
                               f"(${_dd.loc[_bd]:+,.0f} · "
                               f"{_dr.loc[_bd]*100:+.2f}%) · worst day "
                               f"**{_wd.strftime('%b %d, %Y')}** "
                               f"(${_dd.loc[_wd]:+,.0f} · "
                               f"{_dr.loc[_wd]*100:+.2f}%). Weekend bars "
                               "carry the crypto sleeves' P&L only (equity "
                               "sleeves hold through closed markets"
                               + ("" if _bh_src else
                                  "; SATA accrues on business days") + ").")

            # ── published books & daily trims — the record, book by book ─────
            # (as-published mode only: this IS the archive, one row per publish)
            if _actual:
                _bk_all = _bookrep["books"]
                _bk_win = [b for b in _bk_all
                           if _sm["start"].date() <= b["as_of"].date()
                           <= _sm["end"].date()]
                # include the book driving the anchor bar (published before it)
                _bk_pre = [b for b in _bk_all
                           if b["as_of"].date() < _sm["start"].date()]
                if _bk_pre:
                    _bk_win = [_bk_pre[-1]] + _bk_win
                _turns = [b["turnover"] for b in _bk_win
                          if b.get("turnover") is not None]
                _avg_to = (sum(_turns) / len(_turns)) if _turns else 0.0
                if st.toggle(
                        f"🔁 Published books & daily trims {_win_lbl} — "
                        f"{len(_bk_win)} book{'s' if len(_bk_win) != 1 else ''}"
                        + (f" · avg daily turnover {_avg_to*100:.1f}%"
                           if _turns else "")
                        + " (toggle to show)",
                        key="overall_published_books"):
                    st.caption("One row per **archived publish** (newest "
                               "first): the book's signal bar, the risk "
                               "profile it was actually published under, the "
                               "**strategy-logic version** that produced it "
                               "(with the publishing commit), "
                               "deployed vs idle capital, its **one-way "
                               "turnover** vs the previous book (½·Σ|Δweight|, "
                               "cash leg included — the size of that "
                               "morning's optimizer trims), and every "
                               "per-asset weight change. These books are "
                               "exactly what the P&L above compounds, so all "
                               "the trims listed here are already inside "
                               "every metric in this section.")
                    _bk_hdr = ("<tr style='background:#f1f5f9;font-size:12px;"
                           "text-align:left'>"
                           "<th style='padding:6px 10px'>Signal bar</th>"
                           "<th>Profile</th>"
                           "<th>Logic</th>"
                           "<th style='text-align:right'>Deployed</th>"
                           "<th style='text-align:right'>💵 Cash</th>"
                           "<th style='text-align:right'>Turnover</th>"
                           "<th style='padding-left:10px'>Weight changes vs "
                           "previous book</th></tr>")
                    _brs = []
                    for _prev_b, _b in zip([None] + _bk_win[:-1], _bk_win):
                        _dep = sum(_b["weights"].values())
                        _pw = (_prev_b or {}).get("weights", {})
                        _chg = []
                        for _k in sorted(set(_b["weights"]) | set(_pw),
                                         key=lambda k: -abs(_b["weights"].get(k, 0.0)
                                                            - _pw.get(k, 0.0))):
                            _w0, _w1 = _pw.get(_k, 0.0), _b["weights"].get(_k, 0.0)
                            _d = _w1 - _w0
                            if _prev_b is None:
                                _chg.append(f"{_k} {_w1*100:.1f}%")
                                continue
                            if abs(_d) < 0.0005:
                                continue
                            _cc = C_BUY if _d > 0 else C_EXIT
                            if _w0 < 0.0005:
                                _lbl = f"{_k} <b>new +{_w1*100:.1f}%</b>"
                            elif _w1 < 0.0005:
                                _lbl = f"{_k} <b>closed −{_w0*100:.1f}%</b>"
                            else:
                                _lbl = (f"{_k} {_w0*100:.1f}→{_w1*100:.1f}% "
                                        f"<b>({_d*100:+.1f})</b>")
                            _chg.append(f"<span style='color:{_cc}'>{_lbl}</span>")
                        _chg_s = (" · ".join(_chg) if _chg else
                                  "<span style='color:#94a3b8'>unchanged</span>")
                        if _prev_b is None:
                            _chg_s = ("<span style='color:#64748b'>opening book: "
                                      f"{' · '.join(_chg) or '—'}</span>")
                        _to = _b.get("turnover")
                        _to_s = ("—" if _prev_b is None or _to is None
                                 else f"{_to*100:.1f}%")
                        _brs.append(
                            f"<tr style='border-bottom:1px solid #eef2f7'>"
                            f"<td style='padding:6px 10px;font-weight:700;"
                            f"font-variant-numeric:tabular-nums'>"
                            f"{_b['as_of'].strftime('%b %d, %Y')}</td>"
                            f"<td><code>{_b['profile']}</code>"
                            f"<span style='font-size:10px;color:#94a3b8'> "
                            f"{_b['book_mode']}</span></td>"
                            f"<td><span style='background:{_sv.BADGE_COLOR};"
                            f"color:#fff;font-weight:800;font-size:11px;"
                            f"letter-spacing:.04em;padding:2px 9px;"
                            f"border-radius:999px;white-space:nowrap'>"
                            f"{_b['version'].upper()}</span>"
                            + (f"<div style='font-size:10px;color:#94a3b8'>"
                               f"{_b['code_sha']}</div>" if _b.get("code_sha")
                               else "") + "</td>"
                            f"<td style='text-align:right'>{_dep*100:.1f}%</td>"
                            f"<td style='text-align:right;color:#64748b'>"
                            f"{_b['cash']*100:.1f}%</td>"
                            f"<td style='text-align:right;font-weight:600'>{_to_s}</td>"
                            f"<td style='padding:6px 10px;font-size:11.5px'>"
                            f"{_chg_s}</td></tr>")
                    st.markdown(f"<div style='overflow-x:auto;margin:8px 0;'>"
                                f"<table style='width:100%;border-collapse:collapse'>"
                                f"{_bk_hdr}{''.join(reversed(_brs))}</table></div>",
                                unsafe_allow_html=True)

            # ── per-asset breakdown — opt-in via toggle so the page stays clean
            # (a nested st.expander is not allowed inside the section expander)
            # (_pa computed above, alongside the blend-level trade stats)
            # Buy & hold gets its OWN table: the strategy columns (trades, win
            # rate, in-market share) describe a book that trades, and this one
            # never does — what matters instead is each held instrument's own
            # return, its risk, and the dollars it put into the blend's P&L.
            if _bh_src and st.toggle(
                    f"🔬 Per-instrument buy & hold {_win_lbl} — every "
                    "holding's return, risk & $ contribution (toggle to show)",
                    key="overall_pa_breakdown_bh"):
                _bh_att = _get_att()
                _bh_pa = [p for p in _pa if p["bh"]]
                st.caption("Each instrument **bought at the start date and "
                           "held**, measured over the same window as the "
                           "headline above. **Weight** is its average share "
                           "of the book across the window — an equal split of "
                           "the names that have a bar that day, so it dips "
                           "below 1/N for a sleeve that joins late and rises "
                           "on weekends for the crypto names; **$ "
                           "contribution** is its exact share "
                           "of the blend's P&L — the same attribution the 📊 "
                           "chart below plots, so the column sums to the "
                           "headline Buy & hold P&L. Instruments whose price "
                           "history begins after the start date are measured "
                           "from their own first bar (noted inline) and take "
                           "their equal slice only from that bar. There is no "
                           "SATA row: buy & hold never holds cash.")
                if not _bh_pa:
                    st.info("No instrument has enough history after that date.")
                else:
                    _bh_sorted = sorted(_bh_pa,
                                        key=lambda x: x["bh"]["total_ret"])
                    fig_bhpa = go.Figure(go.Bar(
                        y=[p["key"] for p in _bh_sorted],
                        x=[p["bh"]["total_ret"] * 100 for p in _bh_sorted],
                        orientation="h",
                        marker_color=[p["accent"] for p in _bh_sorted],
                        text=[f"{p['bh']['total_ret']*100:+.1f}%"
                              for p in _bh_sorted],
                        textposition="outside", cliponaxis=False,
                        customdata=[[p["name"], p["bh"]["mdd"] * 100,
                                     p["bh"]["sharpe"]] for p in _bh_sorted],
                        hovertemplate="%{y} — %{customdata[0]}<br>"
                                      "<b>%{x:+.1f}%</b> held · max DD "
                                      "%{customdata[1]:.1f}% · Sharpe "
                                      "%{customdata[2]:.2f}<extra></extra>"))
                    fig_bhpa.add_vline(x=0, line_color="#94a3b8", line_width=1)
                    # the equal-weight blend itself, for "which names carried it"
                    fig_bhpa.add_vline(
                        x=_sm["total_ret"] * 100, line_dash="dot",
                        line_color="#111827", line_width=1.5,
                        annotation_text=f"blend {_sm['total_ret']*100:+.1f}%",
                        annotation_font_size=10)
                    fig_bhpa.update_layout(
                        height=max(300, 26 * len(_bh_sorted) + 80),
                        margin=dict(t=40, b=10, l=10, r=70),
                        xaxis_title="buy & hold return since start (%)",
                        title=dict(text="Return by instrument — bought at the "
                                        "start date and held",
                                   font_size=13))
                    st.plotly_chart(fig_bhpa, use_container_width=True)

                    bph = ("<tr style='background:#f1f5f9;font-size:12px;"
                           "text-align:left'>"
                           "<th style='padding:6px 10px'>Instrument</th>"
                           "<th style='text-align:right'>Buy&amp;Hold P&amp;L</th>"
                           "<th style='text-align:right'>Max DD</th>"
                           "<th style='text-align:right'>Sharpe</th>"
                           "<th style='text-align:right'>Weight</th>"
                           "<th style='text-align:right'>$ contribution</th>"
                           "<th style='text-align:right'>vs its strategy</th></tr>")
                    bpr = []
                    _bh_by_key = {p["key"]: p for p in _bh_pa}
                    for pk, grp in _parents_v:
                        for res in grp:
                            p = _bh_by_key.get(res["key"])
                            if not p:
                                continue
                            bh_a, sm_a = p["bh"], p["strat"]
                            _rc = C_BUY if bh_a["total_ret"] >= 0 else C_EXIT
                            _late = (f"<div style='font-size:10px;color:#94a3b8'>"
                                     f"since "
                                     f"{bh_a['start'].strftime('%b %d, %Y')}</div>"
                                     if bh_a["start"] > _sm["start"] else "")
                            _contrib = ((_bh_att["per_key"].get(p["key"], 0.0)
                                         * portfolio_value)
                                        if _bh_att else None)
                            _cs = ("—" if _contrib is None else
                                   f"<span style='color:"
                                   f"{C_BUY if _contrib >= 0 else C_EXIT}'>"
                                   f"${_contrib:+,.0f}</span>")
                            # how the sleeve's own signal strategy did over the
                            # same window — the per-name version of the whole
                            # comparison this view exists to make
                            _gap = sm_a["total_ret"] - bh_a["total_ret"]
                            _gs = (f"<span style='color:"
                                   f"{C_BUY if _gap >= 0 else C_EXIT}'>"
                                   f"{_gap*100:+.1f} pp</span>"
                                   f"<div style='font-size:10px;color:#94a3b8'>"
                                   f"strat {sm_a['total_ret']*100:+.1f}%</div>")
                            bpr.append(
                                f"<tr style='border-bottom:1px solid #eef2f7'>"
                                f"<td style='padding:6px 10px;font-weight:700'>"
                                f"{p['emoji']} {p['key']}{_kind_badge(p['kind'])}"
                                f"<span style='font-size:11px;color:#94a3b8;"
                                f"font-weight:400'> {p['name']}</span>{_late}</td>"
                                f"<td style='text-align:right;font-weight:700;"
                                f"color:{_rc}'>{bh_a['total_ret']*100:+.1f}%</td>"
                                f"<td style='text-align:right;color:{C_EXIT}'>"
                                f"{bh_a['mdd']*100:.1f}%</td>"
                                f"<td style='text-align:right'>"
                                f"{bh_a['sharpe']:.2f}</td>"
                                f"<td style='text-align:right;font-weight:700'>"
                                f"{_bh_w.get(p['key'], 0)*100:.1f}%</td>"
                                f"<td style='text-align:right;font-weight:600;"
                                f"font-variant-numeric:tabular-nums'>{_cs}</td>"
                                f"<td style='text-align:right'>{_gs}</td></tr>")
                    st.markdown(f"<div style='overflow-x:auto;margin:8px 0;'>"
                                f"<table style='width:100%;"
                                f"border-collapse:collapse'>"
                                f"{bph}{''.join(bpr)}</table></div>",
                                unsafe_allow_html=True)
                    st.caption("**vs its strategy** is the gap between the "
                               "instrument's own signal-driven strategy and "
                               "simply holding it, over this window: green "
                               "means the signals beat holding that name, red "
                               "means holding it won. Positive gaps here are "
                               "what the strategy sources above are made of. "
                               "**Max DD** and **Sharpe** are measured on the "
                               "held position from the start date, so they "
                               "carry the full downside a holder actually "
                               "sat through — the equal-weight blend's own "
                               "drawdown, in the headline above, is milder "
                               "only because the names don't all fall "
                               "together.")

            if not _bh_src and st.toggle(
                    f"🔬 Per-asset breakdown {_win_lbl} — every sleeve's "
                    "return & risk (toggle to show)",
                    key="overall_pa_breakdown"):
                st.caption("Each instrument's **own signal-driven strategy** vs "
                           "simply buying & holding it, both measured from the same "
                           "start date. **In mkt** = share of days the sleeve was "
                           "actually long (it earns SATA when flat inside the blend); "
                           "**Peak wt** = the largest daily allocation the selected "
                           "book (as-published or replay, per the source toggle "
                           "above) ever gave it. Sleeves whose data begins after the "
                           "start date are measured from their own first bar "
                           "(noted inline).")
                if not _pa:
                    st.info("No instrument has enough history after that date.")
                else:
                    # quick visual: strategy vs buy & hold return per sleeve
                    _pa_sorted = sorted(_pa, key=lambda x: x["strat"]["total_ret"])
                    fig_pa = go.Figure()
                    fig_pa.add_trace(go.Bar(
                        y=[p["key"] for p in _pa_sorted],
                        x=[p["strat"]["total_ret"] * 100 for p in _pa_sorted],
                        name="Strategy", orientation="h",
                        marker_color=[p["accent"] for p in _pa_sorted],
                        text=[f"{p['strat']['total_ret']*100:+.1f}%" for p in _pa_sorted],
                        textposition="outside", cliponaxis=False))
                    fig_pa.add_trace(go.Bar(
                        y=[p["key"] for p in _pa_sorted],
                        x=[(p["bh"]["total_ret"] * 100 if p["bh"] else 0) for p in _pa_sorted],
                        name="Buy & Hold", orientation="h", marker_color="#cbd5e1"))
                    fig_pa.update_layout(
                        barmode="group", height=max(300, 26 * len(_pa_sorted) + 80),
                        margin=dict(t=30, b=10, l=10, r=40),
                        xaxis_title="return since start (%)",
                        legend=dict(orientation="h", y=1.06),
                        title=dict(text="Return by sleeve — strategy vs buy & hold",
                                   font_size=13))
                    fig_pa.add_vline(x=0, line_color="#94a3b8", line_width=1)
                    st.plotly_chart(fig_pa, use_container_width=True)

                    # detail table, grouped by parent signal like the rest of the app
                    pah = ("<tr style='background:#f1f5f9;font-size:12px;text-align:left'>"
                           "<th style='padding:6px 10px'>Instrument</th>"
                           "<th style='text-align:right'>Strat P&amp;L</th>"
                           "<th style='text-align:right'>Buy&amp;Hold</th>"
                           "<th style='text-align:right'>Max DD</th>"
                           "<th style='text-align:right'>Sharpe</th>"
                           "<th style='text-align:right'>Trades</th>"
                           "<th style='text-align:right'>Win rate</th>"
                           "<th style='text-align:right'>Win days</th>"
                           "<th style='text-align:right'>In mkt</th>"
                           "<th style='text-align:right'>Peak wt</th></tr>")
                    par = []
                    _wts = _wmax
                    _pa_by_key = {p["key"]: p for p in _pa}
                    for pk, grp in _parents_v:
                        for res in grp:
                            p = _pa_by_key.get(res["key"])
                            if not p:
                                continue
                            sm_a, bh_a = p["strat"], p["bh"]
                            beat = bh_a is None or sm_a["total_ret"] >= bh_a["total_ret"]
                            _rc = C_BUY if sm_a["total_ret"] >= 0 else C_EXIT
                            _late = (f"<div style='font-size:10px;color:#94a3b8'>since "
                                     f"{sm_a['start'].strftime('%b %d, %Y')}</div>"
                                     if sm_a["start"] > _sm["start"] else "")
                            _tr = p["trades"]
                            _tr_s = (f"{_tr['n_trades']}"
                                     + (f" <span style='color:{C_HOLD};font-size:10px'>"
                                        f"({_tr['n_open']} open)</span>"
                                        if _tr["n_open"] else ""))
                            _wr_s = ("—" if _tr["win_rate"] is None
                                     else f"{_tr['win_rate']*100:.0f}%"
                                          f" <span style='color:#94a3b8;font-size:10px'>"
                                          f"({_tr['wins']}/{_tr['n_trades']})</span>")
                            _dw_a = p.get("daily")
                            _wd_s = ("—" if not _dw_a or _dw_a["win_rate"] is None
                                     else f"{_dw_a['win_rate']*100:.0f}%"
                                          f" <span style='color:#94a3b8;font-size:10px'>"
                                          f"({_dw_a['wins']}/{_dw_a['n_active']})</span>")
                            par.append(
                                f"<tr style='border-bottom:1px solid #eef2f7'>"
                                f"<td style='padding:6px 10px;font-weight:700'>"
                                f"{p['emoji']} {p['key']}{_kind_badge(p['kind'])}"
                                f"<span style='font-size:11px;color:#94a3b8;font-weight:400'>"
                                f" {p['name']}</span>{_late}</td>"
                                f"<td style='text-align:right;font-weight:700;color:{_rc}'>"
                                f"{sm_a['total_ret']*100:+.1f}%"
                                f"{' 🏆' if beat and bh_a is not None else ''}</td>"
                                f"<td style='text-align:right;color:#64748b'>"
                                f"{_pct(bh_a['total_ret']*100) if bh_a else '—'}</td>"
                                f"<td style='text-align:right;color:{C_EXIT}'>{sm_a['mdd']*100:.1f}%</td>"
                                f"<td style='text-align:right'>{sm_a['sharpe']:.2f}</td>"
                                f"<td style='text-align:right;font-weight:600'>{_tr_s}</td>"
                                f"<td style='text-align:right;font-weight:600'>{_wr_s}</td>"
                                f"<td style='text-align:right'>{_wd_s}</td>"
                                f"<td style='text-align:right'>{p['in_market']*100:.0f}%</td>"
                                f"<td style='text-align:right;font-weight:700'>"
                                f"{_wts.get(p['key'], 0)*100:.1f}%</td></tr>")
                    # SATA — the idle-cash sleeve every flat day drains into
                    _sata_m = ov.sata_slice_metrics(
                        _curve_all.index, _start_sel,
                        sata_daily=get_sata_returns(_bucket(), _use_snap))
                    if _sata_m:
                        par.append(
                            f"<tr style='border-top:2px solid #cbd5e1;background:#f8fafc'>"
                            f"<td style='padding:6px 10px;font-weight:700'>💵 SATA"
                            f"<span style='font-size:11px;color:#64748b;font-weight:400'>"
                            f" {ov.SATA['name']}</span></td>"
                            f"<td style='text-align:right;font-weight:700;color:{C_BUY}'>"
                            f"{_sata_m['total_ret']*100:+.1f}%</td>"
                            f"<td style='text-align:right;color:#64748b'>"
                            f"{_sata_m['total_ret']*100:+.1f}%</td>"
                            f"<td style='text-align:right;color:#64748b'>0.0%</td>"
                            f"<td style='text-align:right;color:#94a3b8'>—</td>"
                            f"<td style='text-align:right;color:#94a3b8'>—</td>"
                            f"<td style='text-align:right;color:#94a3b8'>—</td>"
                            f"<td style='text-align:right'>100%</td>"
                            f"<td style='text-align:right'>100%</td>"
                            f"<td style='text-align:right;color:#94a3b8'>idle bal.</td></tr>")
                    st.markdown(f"<div style='overflow-x:auto;margin:8px 0;'>"
                                f"<table style='width:100%;border-collapse:collapse'>"
                                f"{pah}{''.join(par)}</table></div>", unsafe_allow_html=True)
                    st.caption("🏆 = the sleeve's strategy beat buying & holding it "
                               "over this window. **Trades** counts round-trips open "
                               "at any point since the start date (open positions "
                               "included); **Win rate** judges closed trades on their "
                               "realised return and the open one on its current "
                               "unrealised P&L, while **Win days** is the share of "
                               "positive daily returns counting only the days the "
                               "sleeve actually held its position — flat days can't "
                               "pad the rate. **SATA** is the idle-cash "
                               "park: a steady ~13%/yr daily yield on a flat $100 "
                               "par — no drawdown, no trades, its weight is simply "
                               "whatever the risk sleeves leave undeployed each day. "
                               "Per-sleeve returns exclude that SATA yield (it "
                               "accrues at the blend level), so the sleeves won't "
                               "sum to the blend P&L.")

            # ── trade log — the individual trades behind the counts above ──────
            # (buy & hold places one buy per sleeve at the anchor and never
            # another ticket — there is no round-trip log to build)
            _tl = [] if _bh_src else ov.trade_log_since(
                _results_v, _wmax, _start_sel, weight_matrix=_wf["weights"],
                end=_end_arg)
            _n_open_tl = sum(1 for t in _tl if t["open"])
            if not _bh_src and st.toggle(
                    f"📜 Trade log {_win_lbl} — "
                    f"{len(_tl)} trade{'s' if len(_tl) != 1 else ''}"
                    f"{f' · {_n_open_tl} open' if _n_open_tl else ''} (toggle to show)",
                    key="overall_trade_log"):
                st.caption("Every round-trip across the sleeves the selected book "
                           "holds (weight > 0) that was open at any point since the "
                           "start date — including trades entered before it — plus "
                           "any **currently-open position** (highlighted; its return "
                           "is unrealised, marked to the latest price). Newest "
                           "first. **≈ $ on blend** scales each trade's return by "
                           "the sleeve's blend weight and the 💼 portfolio value — "
                           "an approximation that ignores compounding.")
                if not _tl:
                    st.info("No sleeve the blend holds traded in this window.")
                else:
                    tlh = ("<tr style='background:#f1f5f9;font-size:12px;text-align:left'>"
                           "<th style='padding:6px 10px'>Instrument</th>"
                           "<th>Status</th>"
                           "<th style='text-align:right'>Entry</th>"
                           "<th style='text-align:right'>Entry px</th>"
                           "<th style='text-align:right'>Exit</th>"
                           "<th style='text-align:right'>Exit / last px</th>"
                           "<th style='text-align:right'>Days</th>"
                           "<th style='text-align:right'>Return</th>"
                           "<th style='text-align:right'>≈ $ on blend</th>"
                           "<th style='padding-left:10px'>Exit reason</th></tr>")

                    def _tl_px(v):
                        return "—" if v is None else (f"${v:,.2f}" if v < 1000
                                                      else f"${v:,.0f}")

                    def _tl_dt(v):
                        return "—" if v is None else pd.Timestamp(v).strftime("%b %d, %Y")

                    tlr = []
                    for t in _tl:
                        _ret = t["ret"]
                        _rc = "#94a3b8" if _ret is None else (C_BUY if _ret >= 0 else C_EXIT)
                        _bg = "background:#fffbeb;" if t["open"] else ""
                        _status = ((f"<span style='background:{C_HOLD}22;color:{C_HOLD};"
                                    f"font-weight:700;font-size:10px;padding:1px 6px;"
                                    f"border-radius:6px'>OPEN</span>") if t["open"]
                                   else "<span style='color:#94a3b8;font-size:11px'>closed</span>")
                        _imp = None if _ret is None else _ret * t["weight"] * portfolio_value
                        _imp_s = ("—" if _imp is None else
                                  f"<span style='color:{C_BUY if _imp >= 0 else C_EXIT}'>"
                                  f"${_imp:+,.0f}</span>")
                        _reason = ("<span style='color:#94a3b8;font-size:11px'>— still open</span>"
                                   if t["open"] else t["reason"])
                        _unreal = ("<div style='font-size:10px;color:#94a3b8;"
                                   "font-weight:400'>unrealised</div>" if t["open"] else "")
                        tlr.append(
                            f"<tr style='border-bottom:1px solid #eef2f7;{_bg}'>"
                            f"<td style='padding:6px 10px;font-weight:700'>"
                            f"{t['emoji']} {t['key']}{_kind_badge(t['kind'])}"
                            f"<span style='font-size:11px;color:#94a3b8;font-weight:400'>"
                            f" wt {t['weight']*100:.1f}%</span></td>"
                            f"<td>{_status}</td>"
                            f"<td style='text-align:right;font-variant-numeric:tabular-nums'>"
                            f"{_tl_dt(t['entry_date'])}</td>"
                            f"<td style='text-align:right;font-variant-numeric:tabular-nums'>"
                            f"{_tl_px(t['entry_px'])}</td>"
                            f"<td style='text-align:right;font-variant-numeric:tabular-nums'>"
                            f"{_tl_dt(t['exit_date'])}</td>"
                            f"<td style='text-align:right;font-variant-numeric:tabular-nums'>"
                            f"{_tl_px(t['exit_px'])}</td>"
                            f"<td style='text-align:right'>{'—' if t['days'] is None else t['days']}</td>"
                            f"<td style='text-align:right;font-weight:700;color:{_rc}'>"
                            f"{_pct(_ret * 100 if _ret is not None else None)}{_unreal}</td>"
                            f"<td style='text-align:right;font-variant-numeric:tabular-nums'>{_imp_s}</td>"
                            f"<td style='padding-left:10px;font-size:11px;color:#64748b'>{_reason}</td></tr>")
                    st.markdown(f"<div style='overflow-x:auto;margin:8px 0;'>"
                                f"<table style='width:100%;border-collapse:collapse'>"
                                f"{tlh}{''.join(tlr)}</table></div>", unsafe_allow_html=True)

            # ── capital traded by asset — where the strategy put the money ─────
            if not _bh_src and st.toggle(
                    f"🥧 Capital traded by asset {_win_lbl} — % of total "
                    "deployed capital (toggle to show)",
                    key="overall_capital_by_asset"):
                st.caption("**Every dollar the book cycled into each sleeve** "
                           "since the start date, off the same exact ledger "
                           "as the 💰 realized chart: the anchor-day holding "
                           "plus every buy flow — 🚦 signal opens, ⚖️ tilt "
                           "adds and the daily re-balance buys between "
                           "listed trades — on the blend's compounding value "
                           "path, scaled by the 💼 portfolio value. A sleeve "
                           "that trades repeatedly redeploys capital, so its "
                           "slice can exceed its largest single position. "
                           "The percentage shares are independent of the "
                           "portfolio value entered — only the dollar "
                           "figures scale with it.")
                _capled = {k: r for k, r in _get_rlz().items()
                           if r["deployed"] > 1e-9 and k != "SATA"}
                if not _capled:
                    st.info("No sleeve the blend holds traded in this window — "
                            "nothing was deployed.")
                else:
                    _cap = {k: r["deployed"] * portfolio_value
                            for k, r in _capled.items()}
                    _ck = sorted(_cap, key=_cap.get, reverse=True)
                    _cap_tot = sum(_cap.values())

                    def _cap_meta(k):
                        return by_key.get(k) or ov.ASSET_META.get(k, {})

                    def _cap_hov(k):
                        _r = _capled[k]
                        _nt = _r["n_trims"] + _r["n_sells"]
                        _oc_ = _r["cost_open"] * portfolio_value
                        return (f"{_nt} sale ticket{'s' if _nt != 1 else ''} "
                                f"· peak wt {_wmax.get(k, 0)*100:.1f}% · "
                                f"${_oc_:,.0f} still invested")
                    # fold sleeves under 2.5% of the total into one "Other" slice so
                    # the pie stays readable — their split lives in the Other hover
                    _big = [k for k in _ck if _cap[k] / _cap_tot >= 0.025]
                    _small = [k for k in _ck if k not in _big]
                    if len(_small) == 1:          # folding a single sleeve saves nothing
                        _big, _small = _ck, []
                    _lbls = [f"{_cap_meta(k).get('emoji', '')} {k}".strip()
                             for k in _big]
                    _vals = [_cap[k] for k in _big]
                    _cols = [_cap_meta(k).get("accent", "#64748b") for k in _big]
                    _hov = [_cap_hov(k) for k in _big]
                    if _small:
                        _lbls.append(f"Other ({len(_small)} sleeves)")
                        _vals.append(sum(_cap[k] for k in _small))
                        _cols.append("#94a3b8")
                        _hov.append("<br>".join(
                            f"{_cap_meta(k).get('emoji', '')} {k}: "
                            f"{_cap[k]/_cap_tot*100:.1f}% · {_cap_hov(k)}"
                            for k in _small))
                    fig_cap = go.Figure(go.Pie(
                        labels=_lbls, values=_vals,
                        customdata=[[h] for h in _hov],
                        marker=dict(colors=_cols, line=dict(color="#ffffff", width=2)),
                        hole=0.45, sort=False, direction="clockwise",
                        textinfo="label+percent",
                        hovertemplate="%{label}: <b>%{percent}</b> of deployed "
                                      "capital · ≈ $%{value:,.0f}<br>"
                                      "%{customdata[0]}<extra></extra>"))
                    fig_cap.update_layout(
                        height=430, margin=dict(t=40, b=10, l=10, r=10),
                        title=dict(text=f"Share of deployed capital per instrument — "
                                        f"total ≈ ${_cap_tot:,.0f} cycled across "
                                        f"{len(_capled)} sleeve"
                                        f"{'s' if len(_capled) != 1 else ''}",
                                   font_size=13))
                    st.plotly_chart(fig_cap, use_container_width=True)

            # ── P&L by asset — exact attribution of the blend's P&L ──────────
            if st.toggle(
                    f"📊 P&L by asset {_win_lbl} — how much each "
                    "instrument earned or lost (toggle to show)",
                    key="overall_pnl_share_by_asset"):
                st.caption(f"The headline **{_pl_lbl} above, split by "
                           "sleeve**: each day's blend return is decomposed "
                           "into every sleeve's weighted share "
                           + ("" if _bh_src else
                              "(plus the **SATA** yield on idle capital) ")
                           + "and scaled by the blend's compounding value, so "
                           f"the bars **sum exactly to the {_pl_lbl} dollar "
                           "figure** for the selected source and start date. "
                           "Green bars are net winners, red bars net losers; "
                           "each is labelled with its share of the net total. "
                           + ("Every sleeve carries the same weight here, so "
                              "the bars rank the instruments purely on how "
                              "each one moved over the window — the "
                              "buy-&-hold blend's winners and losers, with "
                              "nothing the signals did in between."
                              if _bh_src else
                              "(This is exact attribution off the blend curve "
                              "— unlike the trade log's **≈ $ on blend** "
                              "column, which is a per-trade approximation.)"))
                _att = _get_att()
                if _att is None:
                    st.info("Not enough blend history after that date — "
                            "no P&L to attribute.")
                else:
                    _pcnt = {}
                    for t in _tl:
                        _pcnt[t["key"]] = _pcnt.get(t["key"], 0) + 1
                    _pnl_by = {k: v * portfolio_value
                               for k, v in _att["per_key"].items()}
                    _net_tot = (sum(_pnl_by.values())
                                + _att["sata"] * portfolio_value)
                    # hide sleeves that contributed nothing (zero-weight);
                    # totals above already include their (≈ $0) share
                    _pnl_by = {k: v for k, v in _pnl_by.items() if abs(v) >= 0.5}
                    _bars = [(f"{_meta_of(k)['emoji']} {k}", v,
                              C_BUY if v >= 0 else C_EXIT,
                              ("bought at the start & held · avg weight "
                               f"{_bh_w.get(k, 0)*100:.1f}%" if _bh_src else
                               f"{_pcnt.get(k, 0)} trade"
                               f"{'s' if _pcnt.get(k, 0) != 1 else ''} · "
                               f"peak wt {_wmax.get(k, 0)*100:.1f}%"))
                             for k, v in _pnl_by.items()]
                    if _att["sata"]:
                        _bars.append(("💵 SATA", _att["sata"] * portfolio_value,
                                      "#334155", "idle-cash yield on undeployed "
                                      "capital · no trades"))
                    _win_tot = sum(v for _, v, _c, _h in _bars if v > 0)
                    _loss_tot = sum(v for _, v, _c, _h in _bars if v < 0)
                    # biggest earner on top, biggest loser at the bottom
                    _bars.sort(key=lambda b: b[1])
                    # share of the net total only reads sensibly when positive
                    _txt = [f"${v:+,.0f}"
                            + (f" · {v/_net_tot*100:+.0f}% of net"
                               if _net_tot > 0 else "")
                            for _, v, _c, _h in _bars]
                    fig_pnl_by = go.Figure(go.Bar(
                        y=[b[0] for b in _bars],
                        x=[b[1] for b in _bars],
                        orientation="h",
                        marker_color=[b[2] for b in _bars],
                        text=_txt, textposition="outside", cliponaxis=False,
                        customdata=[[b[3]] for b in _bars],
                        hovertemplate="%{y}: <b>$%{x:+,.0f}</b><br>"
                                      "%{customdata[0]}<extra></extra>"))
                    fig_pnl_by.add_vline(x=0, line_color="#94a3b8", line_width=1)
                    fig_pnl_by.update_layout(
                        height=max(300, 26 * len(_bars) + 80),
                        margin=dict(t=40, b=10, l=10, r=90),
                        xaxis_title="$ P&L on blend since start",
                        title=dict(text=f"P&L earned per instrument — "
                                        f"${_win_tot:+,.0f} profits"
                                        + (f" · ${_loss_tot:+,.0f} losses"
                                           if _loss_tot < 0 else "")
                                        + f" · net ${_net_tot:+,.0f} "
                                          f"({_att['total']*100:+.1f}%)",
                                   font_size=13))
                    st.plotly_chart(fig_pnl_by, use_container_width=True)

            # ── capital efficiency — P&L per dollar of capital deployed ──────
            if not _bh_src and st.toggle(
                    f"⚡ Capital efficiency by asset {_win_lbl} — P&L earned "
                    "per $ of capital traded (toggle to show)",
                    key="overall_capital_efficiency"):
                st.caption("Each sleeve's **exact-attribution P&L** (the chart "
                           "above) divided by the **total capital it cycled** "
                           "— the same tilt-exact deployed figure as the 🥧 "
                           "capital-traded chart: the anchor holding plus "
                           "every buy flow (signal opens, tilt adds, daily "
                           "re-balance buys), so numerator and denominator "
                           "come from one ledger. A sleeve that trades "
                           "repeatedly redeploys capital, so its denominator "
                           "can exceed its largest single position. A high % "
                           "means the sleeve earned a lot per dollar it put "
                           "at risk; the ratio is independent of the "
                           "portfolio value entered. **SATA** isn't shown — "
                           "its yield accrues on idle cash, not traded "
                           "capital.")
                _eff_att = _get_att()
                _effled = {k: r for k, r in _get_rlz().items()
                           if r["deployed"] > 1e-9 and k != "SATA"}
                if not _effled or _eff_att is None:
                    st.info("No sleeve the blend holds traded in this window — "
                            "nothing was deployed.")
                else:
                    _ebars = []
                    for k, _r in _effled.items():
                        cap = _r["deployed"] * portfolio_value
                        _pnl_k = _eff_att["per_key"].get(k, 0.0) * portfolio_value
                        _em = (by_key.get(k)
                               or ov.ASSET_META.get(k, {})).get("emoji", "")
                        _nt = _r["n_trims"] + _r["n_sells"]
                        _ebars.append((
                            f"{_em} {k}".strip(), _pnl_k / cap * 100,
                            C_BUY if _pnl_k >= 0 else C_EXIT,
                            f"${_pnl_k:+,.0f} P&L on ${cap:,.0f} cycled · "
                            f"{_nt} sale ticket{'s' if _nt != 1 else ''} · "
                            f"peak wt {_wmax.get(k, 0)*100:.1f}%"))
                    # most efficient sleeve on top, least efficient at the bottom
                    _ebars.sort(key=lambda b: b[1])
                    fig_eff = go.Figure(go.Bar(
                        y=[b[0] for b in _ebars],
                        x=[b[1] for b in _ebars],
                        orientation="h",
                        marker_color=[b[2] for b in _ebars],
                        text=[f"{b[1]:+.1f}%" for b in _ebars],
                        textposition="outside", cliponaxis=False,
                        customdata=[[b[3]] for b in _ebars],
                        hovertemplate="%{y}: <b>%{x:+.1f}%</b><br>"
                                      "%{customdata[0]}<extra></extra>"))
                    fig_eff.add_vline(x=0, line_color="#94a3b8", line_width=1)
                    fig_eff.update_layout(
                        height=max(300, 26 * len(_ebars) + 80),
                        margin=dict(t=40, b=10, l=10, r=70),
                        xaxis_title="P&L as % of capital deployed since start",
                        title=dict(text="Capital efficiency per instrument — "
                                        "attribution P&L ÷ capital traded",
                                   font_size=13))
                    st.plotly_chart(fig_eff, use_container_width=True)

            # ── win rate per asset — how often each sleeve's trades won ──────
            if not _bh_src and st.toggle(
                    f"🎯 Win rate by asset {_win_lbl} — share of winning "
                    "trades per instrument (toggle to show)",
                    key="overall_win_rate_by_asset"):
                st.caption("Winning trades out of all counted trades per sleeve "
                           "the blend holds, since the start date — the same "
                           "per-sleeve stats behind the blend-level **Win rate** "
                           "metric above: closed trades judged on their realised "
                           "return, an open position on its current unrealised "
                           "P&L. Bars are green at ≥ 50%, red below; the dotted "
                           "line marks the 50% coin-flip. A sleeve with only a "
                           "trade or two can sit at 0% or 100% on tiny evidence "
                           "— the label shows the wins/trades count behind each "
                           "bar.")
                _wts_wr = _wmax
                _wr_bars = []
                for p in _pa:
                    tr = p["trades"]
                    if _wts_wr.get(p["key"], 0) <= 0.002 or not tr["n_trades"]:
                        continue
                    _wr = tr["win_rate"] * 100
                    _wr_bars.append((
                        f"{p['emoji']} {p['key']}", _wr,
                        C_BUY if _wr >= 50 else C_EXIT,
                        f"{_wr:.0f}% ({tr['wins']}/{tr['n_trades']})",
                        f"{tr['wins']}/{tr['n_trades']} trades won"
                        + (f" · {tr['n_open']} open" if tr["n_open"] else "")))
                if not _wr_bars:
                    st.info("No sleeve the blend holds traded in this window — "
                            "no win rate to measure.")
                else:
                    # best hit-rate on top, worst at the bottom
                    _wr_bars.sort(key=lambda b: b[1])
                    fig_wr = go.Figure(go.Bar(
                        y=[b[0] for b in _wr_bars],
                        x=[b[1] for b in _wr_bars],
                        orientation="h",
                        marker_color=[b[2] for b in _wr_bars],
                        text=[b[3] for b in _wr_bars],
                        textposition="outside", cliponaxis=False,
                        customdata=[[b[4]] for b in _wr_bars],
                        hovertemplate="%{y}: <b>%{x:.0f}%</b><br>"
                                      "%{customdata[0]}<extra></extra>"))
                    fig_wr.add_vline(x=50, line_dash="dot", line_color="#94a3b8",
                                     line_width=1, annotation_text="50%",
                                     annotation_font_size=10)
                    fig_wr.update_layout(
                        height=max(300, 26 * len(_wr_bars) + 80),
                        margin=dict(t=40, b=10, l=10, r=90),
                        xaxis=dict(title="share of winning trades since start (%)",
                                   range=[0, 112]),
                        title=dict(text="Win rate per instrument — trades won "
                                        "since start (open positions on "
                                        "unrealised P&L)",
                                   font_size=13))
                    st.plotly_chart(fig_wr, use_container_width=True)

            # ── trade efficiency — each trade's average share of total P&L ───
            if not _bh_src and st.toggle(
                    f"💡 Trade efficiency by asset {_win_lbl} — average % of "
                    "total P&L earned per trade (toggle to show)",
                    key="overall_trade_efficiency"):
                st.caption("**(P&L per trade ÷ total P&L) × 100** for each "
                           "sleeve: its **exact-attribution P&L** (the 📊 chart "
                           "above) divided by its **number of counted trades** "
                           "since the start date (closed trades plus any open "
                           "position — the same counts as the 🎯 win-rate "
                           "chart), expressed as a share of the blend's **net "
                           "total P&L**. A 5% bar means one average trade in "
                           "that sleeve moved the whole strategy's P&L by 5%; "
                           "the ratio is independent of the 💼 portfolio value. "
                           "**SATA** isn't shown — its yield accrues daily on "
                           "idle cash, not from trades.")
                _pe_att = _get_att()
                _wts_pe = _wmax
                _pe_bars = []
                if _pe_att and _pe_att["total"] > 0:
                    for p in _pa:
                        tr = p["trades"]
                        if _wts_pe.get(p["key"], 0) <= 0.002 or not tr["n_trades"]:
                            continue
                        _pnl_k = (_pe_att["per_key"].get(p["key"], 0.0)
                                  * portfolio_value)
                        _eff_pct = (_pe_att["per_key"].get(p["key"], 0.0)
                                    / tr["n_trades"] / _pe_att["total"] * 100)
                        _pe_bars.append((
                            f"{p['emoji']} {p['key']}", _eff_pct,
                            C_BUY if _eff_pct >= 0 else C_EXIT,
                            f"${_pnl_k:+,.0f} P&L over {tr['n_trades']} trade"
                            f"{'s' if tr['n_trades'] != 1 else ''}"
                            + (f" · {tr['n_open']} open" if tr["n_open"] else "")
                            + f" = ${_pnl_k/tr['n_trades']:+,.0f}/trade"))
                if _pe_att and _pe_att["total"] <= 0:
                    st.info("The blend's net P&L is not positive over this "
                            "window, so a per-trade **share of total P&L** "
                            "isn't meaningful — pick a different start date.")
                elif not _pe_bars:
                    st.info("No sleeve the blend holds traded in this window — "
                            "no per-trade P&L to measure.")
                else:
                    # most efficient sleeve on top, worst at the bottom
                    _pe_bars.sort(key=lambda b: b[1])
                    fig_pe = go.Figure(go.Bar(
                        y=[b[0] for b in _pe_bars],
                        x=[b[1] for b in _pe_bars],
                        orientation="h",
                        marker_color=[b[2] for b in _pe_bars],
                        text=[f"{b[1]:+.1f}%/trade" for b in _pe_bars],
                        textposition="outside", cliponaxis=False,
                        customdata=[[b[3]] for b in _pe_bars],
                        hovertemplate="%{y}: <b>%{x:+.1f}% of total P&L "
                                      "per trade</b><br>"
                                      "%{customdata[0]}<extra></extra>"))
                    fig_pe.add_vline(x=0, line_color="#94a3b8", line_width=1)
                    fig_pe.update_layout(
                        height=max(300, 26 * len(_pe_bars) + 80),
                        margin=dict(t=40, b=10, l=10, r=100),
                        xaxis_title="average % of total P&L per trade since start",
                        title=dict(text="Trade efficiency per instrument — "
                                        "(P&L per trade ÷ total P&L) × 100",
                                   font_size=13))
                    st.plotly_chart(fig_pe, use_container_width=True)

            # ── daily edge by sleeve & cluster — the headline edge, split ────
            # (every source: buy & hold holds each instrument every day, so
            # its lines are each equal slice × the underlying's mean return)
            if st.toggle(
                    f"⚡ Daily edge by sleeve & cluster {_win_lbl} — each "
                    "sleeve's and parent cluster's share of the mean "
                    "invested-day return (toggle to show)",
                    key="overall_daily_edge_split"):
                _de_hl = "Daily edge" if _bh_src else "Daily edge (invested)"
                st.caption(
                    f"The headline **{_de_hl}** metric above — the "
                    + ("book's mean daily return" if _bh_src else
                       "book's mean return over the days it held any "
                       "position") +
                    " — **split into each sleeve's and each parent cluster's "
                    "contribution**. Every "
                    + ("" if _bh_src else "invested ") +
                    "day's blend return is the sum over the sleeves of "
                    "*weight × that sleeve's return*"
                    + ("" if (_bh_src or _actual) else
                       " (plus the SATA yield on idle capital)") +
                    ", so averaging each sleeve's term over the same days "
                    "gives contributions that **sum exactly to the headline "
                    "edge**. A **cluster** is the sleeves that trade off one "
                    "parent signal (XLE → XOP/ERX, GLDM → UGL, SOXX → SOXL, "
                    "GDX → NUGT, BTC → MSTR/MSTU/ETH) — one bet, so its line "
                    "is its members' sum. "
                    + ("" if _bh_src else
                       "A day the book was deployed elsewhere counts as zero "
                       "for a sleeve, so **Edge** is its share of the "
                       "headline; **per held day** is what it added on the "
                       "days it actually had weight, with that held-day "
                       "win/loss split beside it. ") +
                    "Gross of brokerage costs and taxes, like the "
                    "attribution tables; the percentages are independent of "
                    "the 💼 portfolio value.")
                # the record earns the SATA coupon only on the SATA leg the
                # books actually hold — match the headline's curve
                _de = ov.daily_edge_by_sleeve(
                    _rets_win, _wf["weights"], _wf["sata"], _start_sel,
                    cluster_of={k: (_meta_of(k).get("parent") or k)
                                for k in _wf["weights"].columns},
                    sata_daily=get_sata_returns(_bucket(), _use_snap))
                if _de is None:
                    st.info("No day with risk deployed in this window — the "
                            "book sat fully in cash, so there is no edge to "
                            "split.")
                else:
                    _de_n = _de["n_active"]

                    def _de_hov(s):
                        """Held-day read behind one bar / table row."""
                        if not s["n_held"]:
                            return "never held in this window"
                        return (f"held {s['n_held']}/{_de_n} "
                                + ("" if _bh_src else "invested ")
                                + f"days · won {s['wins']}/{s['n_held']} "
                                f"({s['win_rate']*100:.0f}%) · W "
                                f"{s['avg_win']*100:+.3f}% · L "
                                f"{s['avg_loss']*100:+.3f}% · "
                                f"{s['edge_held']*100:+.3f}% per held day")

                    def _de_chart(bars, title):
                        """Horizontal bars, best line on top, SATA in grey;
                        the bars sum to the headline edge."""
                        bars = sorted(bars, key=lambda b: b[1])
                        fig = go.Figure(go.Bar(
                            y=[b[0] for b in bars], x=[b[1] * 100 for b in bars],
                            orientation="h",
                            marker_color=[b[2] for b in bars],
                            text=[f"{b[1]*100:+.3f}%" for b in bars],
                            textposition="outside", cliponaxis=False,
                            customdata=[[b[3]] for b in bars],
                            hovertemplate="%{y}: <b>%{x:+.3f}%</b> of the "
                                          "daily edge<br>%{customdata[0]}"
                                          "<extra></extra>"))
                        fig.add_vline(x=0, line_color="#94a3b8", line_width=1)
                        fig.update_layout(
                            height=max(220, 26 * len(bars) + 80),
                            margin=dict(t=40, b=10, l=10, r=90),
                            xaxis_title="share of the daily edge (% per "
                                        + ("day" if _bh_src else "invested day")
                                        + ")",
                            title=dict(text=title, font_size=13))
                        st.plotly_chart(fig, use_container_width=True)

                    def _de_col(v):
                        return "#94a3b8" if v == 0 else (C_BUY if v > 0 else C_EXIT)

                    _de_sata = _de["sata"]
                    _de_sata_bar = ([("💵 SATA (idle cash)", _de_sata["edge"],
                                      "#94a3b8",
                                      f"{_de_sata['n_held']}/{_de_n} invested "
                                      "days with idle capital accruing")]
                                    if _de_sata["n_held"] else [])
                    # ── clusters: parent order of the rest of the app, then any
                    # cluster the live universe no longer runs (retired sleeves)
                    _de_pc = _de["per_cluster"]
                    _de_pk = _de["per_key"]
                    _de_corder = ([pk for pk, _ in parents if pk in _de_pc]
                                  + sorted(c for c in _de_pc
                                           if c not in dict(parents)))
                    _de_held_c = [c for c in _de_corder if _de_pc[c]["n_held"]]
                    _de_held_k = [k for k in _wf["weights"].columns
                                  if _de_pk[k]["n_held"]]
                    _de_sum_k = sum(_de_pk[k]["edge"] for k in _de_held_k)
                    st.caption(f"**{_de_hl} {_de['expectancy']*100:+.3f}%** "
                               f"over {_de_n} "
                               + ("" if _bh_src else "invested ")
                               + f"days = {len(_de_held_k)} sleeve"
                               f"{'s' if len(_de_held_k) != 1 else ''} "
                               f"({_de_sum_k*100:+.3f}%)"
                               + (f" + SATA ({_de_sata['edge']*100:+.3f}%)"
                                  if _de_sata["n_held"] else "")
                               + f" across {len(_de_held_c)} cluster"
                               f"{'s' if len(_de_held_c) != 1 else ''}.")

                    def _de_clabel(c):
                        _m = _meta_of(c)
                        _held = [k for k in _de_pc[c]["members"] if _de_pk[k]["n_held"]]
                        return (f"{_m.get('emoji', '')} {c}"
                                + (" cluster" if len(_held) > 1 else "")).strip()

                    _de_chart(
                        [(_de_clabel(c), _de_pc[c]["edge"],
                          _de_col(_de_pc[c]["edge"]),
                          " · ".join(f"{_meta_of(k).get('emoji', '')} {k}".strip()
                                     for k in _de_pc[c]["members"]
                                     if _de_pk[k]["n_held"])
                          + "<br>" + _de_hov(_de_pc[c]))
                         for c in _de_held_c] + _de_sata_bar,
                        f"Daily edge by parent cluster — bars sum to the "
                        f"headline {_de['expectancy']*100:+.3f}%")
                    _de_chart(
                        [(f"{_meta_of(k).get('emoji', '')} {k}".strip(),
                          _de_pk[k]["edge"], _de_col(_de_pk[k]["edge"]),
                          _de_hov(_de_pk[k]))
                         for k in _de_held_k] + _de_sata_bar,
                        f"Daily edge by sleeve — bars sum to the headline "
                        f"{_de['expectancy']*100:+.3f}%")

                    # ── detail table, grouped by parent cluster with a
                    # subtotal row per cluster, then SATA and the headline
                    def _de_pct(v, digits=3):
                        return "—" if v is None else f"{v*100:+.{digits}f}%"

                    def _de_cell(v, *, bold=False):
                        _c = "#94a3b8" if v is None or v == 0 else (C_BUY if v > 0 else C_EXIT)
                        return (f"<td style='text-align:right;color:{_c};"
                                f"font-variant-numeric:tabular-nums"
                                f"{';font-weight:700' if bold else ''}'>"
                                f"{_de_pct(v)}</td>")

                    def _de_row(label, s, *, bold=False, bg="", pad=10):
                        _wr = ("—" if s["win_rate"] is None
                               else f"{s['win_rate']*100:.0f}%"
                                    f" <span style='color:#94a3b8;font-size:10px'>"
                                    f"({s['wins']}/{s['n_held']})</span>")
                        _fw = "font-weight:700;" if bold else ""
                        return (f"<tr style='border-bottom:1px solid #eef2f7;{bg}'>"
                                f"<td style='padding:6px 10px 6px {pad}px;{_fw}'>{label}</td>"
                                f"<td style='text-align:right'>{s['n_held']}</td>"
                                f"<td style='text-align:right'>{_wr}</td>"
                                f"{_de_cell(s['avg_win'] if s['n_held'] else None)}"
                                f"{_de_cell(s['avg_loss'] if s['n_held'] else None)}"
                                f"{_de_cell(s['edge_held'])}"
                                f"{_de_cell(s['edge'], bold=True)}"
                                f"{_de_cell(s['total'])}</tr>")

                    _de_days = "Days" if _bh_src else "Days held"
                    deh = ("<tr style='background:#f1f5f9;font-size:12px;text-align:left'>"
                           "<th style='padding:6px 10px'>Cluster / sleeve</th>"
                           f"<th style='text-align:right'>{_de_days}</th>"
                           "<th style='text-align:right'>Win days</th>"
                           "<th style='text-align:right'>Avg win</th>"
                           "<th style='text-align:right'>Avg loss</th>"
                           "<th style='text-align:right'>Per held day</th>"
                           "<th style='text-align:right'>Edge</th>"
                           "<th style='text-align:right'>Σ return pts</th></tr>")
                    der = []
                    for c in _de_held_c:
                        _mem = [k for k in _de_pc[c]["members"] if _de_pk[k]["n_held"]]
                        if len(_mem) > 1:
                            der.append(_de_row(_de_clabel(c), _de_pc[c], bold=True,
                                               bg="background:#f8fafc;"))
                            for k in _mem:
                                _m = _meta_of(k)
                                der.append(_de_row(
                                    f"{_m.get('emoji', '')} {k}{_kind_badge(_m.get('kind'))}",
                                    _de_pk[k], pad=28))
                        else:
                            _m = _meta_of(_mem[0])
                            der.append(_de_row(
                                f"{_m.get('emoji', '')} {_mem[0]}"
                                f"{_kind_badge(_m.get('kind'))}",
                                _de_pk[_mem[0]], bold=True,
                                bg="background:#f8fafc;"))
                    if _de_sata["n_held"]:
                        der.append(_de_row("💵 SATA (idle cash)", _de_sata))
                    _de_tot = dict(n_held=_de_n, wins=None, win_rate=None,
                                   avg_win=None, avg_loss=None, edge_held=None,
                                   edge=_de["expectancy"],
                                   total=_de["expectancy"] * _de_n)
                    der.append(_de_row(f"<b>{_de_hl}</b> — headline", _de_tot,
                                       bold=True, bg="background:#f1f5f9;"))
                    st.markdown(f"<div style='overflow-x:auto;margin:8px 0;'>"
                                f"<table style='width:100%;border-collapse:collapse;"
                                f"font-size:13px'>{deh}{''.join(der)}</table></div>",
                                unsafe_allow_html=True)
                    st.caption("**Edge** = mean of *weight × return* over every "
                               + ("" if _bh_src else "invested ")
                               + "day (zero on days the line had no weight) — "
                               "the column sums to the headline. **Per held "
                               "day** = the same mean over the line's own held "
                               "days only; **Win days**, **Avg win** and **Avg "
                               "loss** are judged on those held days. **Σ "
                               "return pts** = the plain sum of the line's daily "
                               "contributions (un-compounded return points).")

    portfolio_value = _pv_user


# ══════════════════════════════════════════════════════════════════════════
# TAB 2 — HISTORICAL VIEW (the strategy as it stood on a chosen date)
# ══════════════════════════════════════════════════════════════════════════
with tab_hist:
    if _tab_open(tab_hist):
        st.markdown("### 🕰️ Historical View — the strategy as it stood on a chosen date")
        st.caption("Pick any date from the calendar and see the overall strategy "
                   "exactly as it stood at that day's completed close — the positions "
                   "it held (with entry, days held and unrealised P&L **marked at that "
                   "bar**, not at today's price), what it opened and closed on that "
                   "bar, the book it was holding and its performance up to that point. "
                   "Everything is read off the committed back-test series — the same "
                   "engines the 🔴 Live tab runs — so the positions and trades shown are "
                   "the engine's genuine bar-by-bar decisions. The book percentages come "
                   "from the **walk-forward gated replay**: anchors fit only on data "
                   "before that date, priority tilt from as-of inputs — an honest as-of "
                   "reconstruction (per-sleeve strategy parameters remain today's). "
                   "Where a Targetbook was actually **published** from the chosen "
                   "bar's signals, the **Executed Playbook** section below shows "
                   "it — the record of what actually traded. "
                   "Follows the "
                   f"risk profile (currently **`{_profile}`**) selected on the "
                   "Live tab.")

        # the Historical view replays each day under the strategy logic that was
        # ACTUALLY in effect on it (V1 before the cut-over, V2 from it) and names
        # that generation beside the bar
        try:
            _PFH = get_portfolio(_bucket(), _profile, "combined") or _PF
        except Exception as _exc:
            st.warning(f"Could not build the Combined replay ({_exc}); showing the "
                       "live-logic replay instead.")
            _PFH = _PF
        _h_results = _PFH["results"]
        _h_curve = _PFH["curves"][STRAT_CURVE]
        _h_d0, _h_d1 = _h_curve.index[0].date(), _h_curve.index[-1].date()
        _h_top = st.columns([1, 1, 2])
        with _h_top[0]:
            _h_sel = st.date_input(
                "📅 View date", value=_h_d1, min_value=_h_d0, max_value=_h_d1,
                key="overall_hist_date",
                help="Weekends and holidays roll back to each instrument's last "
                     "completed bar on or before this date. Data runs "
                     f"{_h_d0} → {_h_d1}.")
        with _h_top[1]:
            _h_pv = st.number_input(
                "💼 Portfolio value ($)", min_value=0.0,
                value=float(st.session_state.get("overall_portfolio_value", 100000.0)),
                step=1000.0, format="%.0f", key="overall_hist_pv",
                help="Book $ per instrument = book % × this value.")

        _snap = ov.snapshot_asof(_h_results, _h_sel)
        if _snap is None:
            st.warning(f"No instrument has any strategy history on or before "
                       f"**{_h_sel}** — pick a later date (data runs "
                       f"{_h_d0} → {_h_d1}).")
        else:
            _h_bar = _snap["asof"]
            # the replayed book ON that bar — walk-forward anchors + as-of priority
            # tilt (falls back to the untilted water-fill for a bar the replay
            # doesn't cover, e.g. an instrument-only calendar day)
            _h_wf = _PFH["wf"]
            if _h_bar in _h_wf["weights"].index:
                _h_wrow = _h_wf["weights"].loc[_h_bar]
                _h_book = {k: float(v) for k, v in _h_wrow.items() if v > 0.0005}
                _h_sata = float(_h_wf["sata"].loc[_h_bar])
                _h_cash = (float(_h_wf["cash"].loc[_h_bar]) if _h_wf.get("cash") is not None else 0.0)
            else:
                _h_alloc = ov.historical_allocation(
                    _snap, opt["optimal"]["weights"], caps=ov.caps_for(_profile),
                    cluster_cap=ov.cluster_cap_for(_sv.version_for_date(_h_bar)),
                    cluster_mix=ov.cluster_mix_for(_profile, _sv.version_for_date(_h_bar)),
                    sata_cap=ov.sata_cap_for(_sv.version_for_date(_h_bar)))
                _h_book, _h_sata, _h_cash = _h_alloc["book"], _h_alloc["sata"], _h_alloc["cash"]
            with _h_top[2]:
                st.markdown(
                    f"<div style='font-size:13px;color:#64748b;padding-top:30px'>"
                    f"Signals bar used: <b>{_h_bar.strftime('%b %d, %Y')}</b> (daily "
                    f"close) · {len(_snap['rows'])} instruments live · profile "
                    f"<code>{_profile}</code></div>", unsafe_allow_html=True)
            _h_ver = _sv.version_for_date(_h_bar)
            _sv.render_version_pill(
                _h_ver, note=f"strategy logic in effect on {_h_bar:%b %d, %Y} — the "
                             "positions, book and record below are replayed under it")
            if _snap["not_live"]:
                st.caption("⏳ Not yet live on that date (history starts later): "
                           + ", ".join(sorted(_snap["not_live"])) +
                           " — the strategy could not have traded "
                           + ("it" if len(_snap["not_live"]) == 1 else "them")
                           + ", so the book below excludes "
                           + ("it" if len(_snap["not_live"]) == 1 else "them") + ".")

            _h_k = st.columns(5)
            _h_k[0].metric("Positions open", f"{_snap['n_active']}")
            _h_k[1].metric("Opened that day", f"{_snap['n_open']}",
                           delta="new entries" if _snap["n_open"] else None)
            _h_k[2].metric("Closed that day", f"{_snap['n_close']}",
                           delta="exit signal" if _snap["n_close"] else None,
                           delta_color="inverse")
            _h_k[3].metric("In risk assets", f"{(1 - _h_sata)*100:.0f}%")
            _h_k[4].metric("In SATA", f"{_h_sata*100:.0f}%",
                           help=f"{ov.SATA['name']} — idle cash parked at "
                                f"~{ov.SATA['annual_rate']*100:.0f}% yield.")

            # ── the book on that date + the blend's record up to it ────────────
            # this donut stays the CURRENT strategy's view of that day; the as-of
            # RECORD (the book actually published from this bar's committed
            # signals, data/overall/book_archive/<as_of>.json) is rendered in the
            # Executed Playbook section below.
            _h_arch_dir = _TB_DIR / "book_archive"
            _h_pub = _load_published_book(_h_arch_dir / f"{_h_bar.date()}.json")
            _h_cols = st.columns([1, 1.4])
            with _h_cols[0]:
                st.plotly_chart(
                    _alloc_donut(_h_book, _h_sata,
                                 f"Strategy book — {_h_bar.strftime('%b %d, %Y')}",
                                 cash=_h_cash),
                    use_container_width=True)
                st.caption("The **replayed book on that bar**: anchor weights fit "
                           "only on data before that date, water-filled over the "
                           "sleeves in position at that close and tilted by the "
                           "as-of entry-priority read (momentum, sentiment, "
                           "expanding win-rate/Sharpe, regime — all lagged one "
                           "bar); undeployed capital in **SATA**. The same daily "
                           "book the combined back-test compounds."
                           + (" What was **actually traded** that day is in the "
                              "🧾 Executed Playbook below." if _h_pub else ""))
            with _h_cols[1]:
                _h_cm = ov.curve_metrics(_h_curve.loc[:_h_bar])
                _h_m = st.columns(4)
                _h_m[0].metric("Blend return to date", f"{_h_cm['total_ret']*100:+,.0f}%",
                               delta=f"{_h_cm['cagr']*100:+.0f}% CAGR")
                _h_m[1].metric("Max DD to date", f"{_h_cm['mdd']*100:.1f}%")
                _h_m[2].metric("Sharpe to date", f"{_h_cm['sharpe']:.2f}")
                _h_fwd = ov.slice_metrics(_h_curve, _h_bar)
                _h_m[3].metric("Since then → today",
                               "—" if _h_fwd is None else f"{_h_fwd['total_ret']*100:+.1f}%",
                               delta=(None if _h_fwd is None
                                      else ov.signed_delta(
                                          f"${abs(_h_fwd['total_ret']*_h_pv):,.0f} on ${_h_pv:,.0f}",
                                          _h_fwd["total_ret"] < 0)),
                               delta_color="off" if _h_fwd is None else "normal",
                               help="What the strategy went on to return from "
                                    "this date to the latest close — the one "
                                    "forward-looking figure on this page.")
                _h_fig = go.Figure()
                _h_styles = {STRAT_CURVE: ("#111827", 3),
                             "Equal-weight strategies": ("#0ea5e9", 1.5),
                             "Equal-weight Buy & Hold": ("#94a3b8", 1.5)}
                for _h_nm, _h_cv in _PFH["curves"].items():
                    _h_sub = _h_cv.loc[:_h_bar]
                    if len(_h_sub) < 2:
                        continue
                    _h_c, _h_w = _h_styles.get(_h_nm, ("#888", 1.5))
                    _h_fig.add_trace(go.Scatter(x=_h_sub.index, y=_h_sub.to_numpy() * 100000,
                                                name=_h_nm, line=dict(color=_h_c, width=_h_w)))
                _h_fig.add_vline(x=_h_bar, line_dash="dot", line_color="#dc2626")
                _add_version_markers(_h_fig, _h_curve.index[0], _h_bar, combined=True)
                _h_fig.update_layout(
                    height=300, margin=dict(t=30, b=10, l=10, r=10),
                    yaxis_title="Growth of $100k", yaxis_type="log",
                    hovermode="x unified", legend=dict(orientation="h", y=1.12),
                    title=dict(text=f"The record as known on {_h_bar.strftime('%b %d, %Y')}",
                               font_size=13))
                st.plotly_chart(_h_fig, use_container_width=True)

            # ── that day's action plan — what the strategy did on the bar ──────
            st.markdown(f"### 🎯 Action plan on {_h_bar.strftime('%b %d, %Y')}")
            st.caption("What the strategy did at that day's close, ranked: **closes** "
                       "first (with the trade's realised return and exit reason), then "
                       "fresh **opens**, **holds** and the flat sleeves. β = higher-beta "
                       "sibling · 2× = leveraged (traded off the parent signal). "
                       "**Close** is the official close of that instrument's bar on "
                       "the chosen date; **P&L** marks each open position at that bar. "
                       "**Book % / $** is the allocation shown in the donut above.")
            _h_order = {"CLOSE": 0, "OPEN": 1, "HOLD": 2, "STAND ASIDE": 3}
            _h_rows_sorted = sorted(
                _snap["rows"],
                key=lambda r: (_h_order[r["action"]], -_h_book.get(r["key"], 0.0)))
            _h_hdr = ("<tr style='background:#f1f5f9;font-size:12px;text-align:left'>"
                      "<th style='padding:7px 10px'>Action</th><th>Instrument</th>"
                      "<th style='text-align:right'>Bar</th>"
                      "<th style='text-align:right'>Close</th>"
                      "<th style='text-align:right'>Chg %</th>"
                      "<th>Position</th>"
                      "<th style='text-align:right'>P&amp;L at date</th>"
                      "<th style='text-align:right'>Book %</th>"
                      "<th style='text-align:right'>Book $</th></tr>")
            _h_tr = []
            for r in _h_rows_sorted:
                _h_ac = _ACTION_COL.get(r["action"], C_FLAT)
                _h_tgt = _h_book.get(r["key"], 0.0)
                _h_tgt_s = f"{_h_tgt*100:.1f}%" if _h_tgt > 0.0005 else "—"
                _h_amt_s = f"${_h_tgt*_h_pv:,.0f}" if _h_tgt > 0.0005 else "—"
                _h_bar_note = ("" if r["bar"] == _h_bar else
                               "<div style='font-size:10px;color:#d97706'>older bar</div>")
                if r["dchg"] is None:
                    _h_chg_s, _h_chg_c = "—", "#94a3b8"
                else:
                    _h_chg_s = f"{r['dchg']:+.2f}%"
                    _h_chg_c = C_BUY if r["dchg"] >= 0 else C_EXIT
                if r["in_pos"]:
                    _h_e_px = (f" @ ${r['entry_px']:,.2f}" if r["entry_px"] else "")
                    _h_pos_s = (f"📍 LONG since {pd.Timestamp(r['entry_date']).strftime('%b %d, %Y')}"
                                f"{_h_e_px} · {r['days']}d")
                    _h_pnl, _h_pnl_sub = r["upnl"], ""
                elif r["trade"]:
                    t = r["trade"]
                    _h_pos_s = (f"↩︎ closed — entered "
                                f"{t['entry_date'].strftime('%b %d, %Y')}"
                                + (f" @ ${t['entry_px']:,.2f}" if t["entry_px"] else ""))
                    _h_pnl = t["ret"] * 100
                    _h_pnl_sub = (f"<div style='font-size:10px;color:#94a3b8'>"
                                  f"realised · {t['reason']}</div>")
                else:
                    _h_pos_s = "<span style='color:#94a3b8'>⚪ flat</span>"
                    _h_pnl, _h_pnl_sub = None, ""
                _h_pnl_s = _pct(_h_pnl)
                _h_pnl_c = ("#94a3b8" if _h_pnl is None
                            else C_BUY if _h_pnl >= 0 else C_EXIT)
                _h_tr.append(
                    f"<tr style='border-bottom:1px solid #eef2f7'>"
                    f"<td style='padding:8px 10px'>{_pill(r['action'], _h_ac)}</td>"
                    f"<td style='font-weight:700'>{r['emoji']} {r['key']}{_kind_badge(r['kind'])}"
                    f"<div style='font-size:11px;color:#64748b;font-weight:400'>{r['name']}"
                    f"{'' if r['key'] == r['parent'] else ' · off ' + r['parent'] + ' signal'}</div></td>"
                    f"<td style='text-align:right;font-size:12px;color:#64748b'>"
                    f"{pd.Timestamp(r['bar']).strftime('%b %d')}{_h_bar_note}</td>"
                    f"<td style='text-align:right;font-variant-numeric:tabular-nums'>${r['close']:,.2f}</td>"
                    f"<td style='text-align:right;font-weight:600;font-variant-numeric:tabular-nums;"
                    f"color:{_h_chg_c}'>{_h_chg_s}</td>"
                    f"<td style='font-size:12px'>{_h_pos_s}</td>"
                    f"<td style='text-align:right;font-weight:600;color:{_h_pnl_c}'>{_h_pnl_s}{_h_pnl_sub}</td>"
                    f"<td style='text-align:right;font-weight:700'>{_h_tgt_s}</td>"
                    f"<td style='text-align:right;font-weight:700;font-variant-numeric:tabular-nums'>{_h_amt_s}</td></tr>")
            # SATA row — whatever the risk sleeves left undeployed that day
            _h_tr.append(
                f"<tr style='border-top:2px solid #cbd5e1;background:#f8fafc'>"
                f"<td style='padding:8px 10px'>{_pill('PARK', '#334155')}</td>"
                f"<td style='font-weight:700'>💵 SATA"
                f"<div style='font-size:11px;color:#64748b;font-weight:400'>{ov.SATA['name']}</div></td>"
                f"<td style='text-align:right;color:#94a3b8'>—</td>"
                f"<td style='text-align:right;font-variant-numeric:tabular-nums'>${ov.SATA['par']:,.2f}</td>"
                f"<td style='text-align:right;color:#94a3b8'>—</td>"
                f"<td style='font-size:12px;color:#334155'>Idle cash → SATA "
                f"(~{ov.SATA['annual_rate']*100:.0f}%/yr daily dividend)</td>"
                f"<td style='text-align:right;color:#94a3b8'>—</td>"
                f"<td style='text-align:right;font-weight:800'>{_h_sata*100:.1f}%</td>"
                f"<td style='text-align:right;font-weight:800;font-variant-numeric:tabular-nums'>"
                f"${_h_sata*_h_pv:,.0f}</td></tr>")
            st.markdown(f"<div style='overflow-x:auto;margin:8px 0;'>"
                        f"<table style='width:100%;border-collapse:collapse'>"
                        f"{_h_hdr}{''.join(_h_tr)}</table></div>", unsafe_allow_html=True)
            if _snap["n_active"] == 0:
                st.info("**No open positions on that date** — no instrument was "
                        "signalling long, so the entire book sat in **SATA** earning "
                        "its idle-cash yield.")
            st.caption("⚠️ Reconstructed from the committed back-test series: bars, "
                       "fills and exits are exactly what the engines decided on that "
                       "date, and the **book weights are the walk-forward replay's** "
                       "— anchors fit only on data before that date, priority tilt "
                       "from as-of inputs — water-filled over that day's positions. "
                       "An as-of reconstruction, not a live record of a book "
                       "published that day (the 🧾 Executed Playbook below is the "
                       "record where one exists). Prices are official daily closes "
                       "(no live-spot overlay). Not investment advice.")

            # ── EXECUTED PLAYBOOK — the book actually published & traded ───────
            st.markdown(f"### 🧾 Executed Playbook — {_h_bar.strftime('%b %d, %Y')}")
            if not _h_pub:
                _h_first = min((p.stem for p in _h_arch_dir.glob("*.json")),
                               default=None)
                st.info("No published Targetbook was recorded for this bar, so the "
                        "Strategy book above is the only view."
                        + (f" Records start **{_h_first}** — the daily 7:15 AM CT "
                           f"publisher archives every book it hands to the "
                           f"executor." if _h_first else ""))
            else:
                st.caption("The **as-of record**: the Targetbook actually published "
                           "from this bar's committed signals and handed to the "
                           "IBKR executor — built with the blend weights and "
                           "entry-priority tilt of **that day**, unlike the "
                           "current-weights Strategy book above · "
                           f"{_book_close_caption(_h_pub)} · profile "
                           f"**{_h_pub.get('profile', '—')}** · published "
                           f"**{fr.fmt_ct(_h_pub.get('generated_at_utc'))}**")
                _ep_cols = st.columns([1, 1.4])
                _epw, _epidle = _book_alloc(_h_pub)
                with _ep_cols[0]:
                    st.plotly_chart(
                        _alloc_donut(_epw, _book_idle_split(_h_pub, _epidle)[0],
                                     f"Executed book — {_h_bar.strftime('%b %d, %Y')}",
                                     cash=_book_idle_split(_h_pub, _epidle)[1]),
                        use_container_width=True)
                with _ep_cols[1]:
                    _ep_px = _h_pub.get("exec_price") or {}
                    _ep_order = {"CLOSE": 0, "OPEN": 1, "HOLD": 2, "WATCH": 3,
                                 "STAND ASIDE": 4}
                    _ep_acts = sorted(
                        (a for a in (_h_pub.get("actions") or []) if a.get("key")),
                        key=lambda a: (_ep_order.get(a.get("action"), 9),
                                       -float(a.get("target") or 0.0)))
                    _ep_hdr = ("<tr style='background:#f1f5f9;font-size:12px;"
                               "text-align:left'>"
                               "<th style='padding:7px 10px'>Action</th>"
                               "<th>Instrument</th><th>Published decision</th>"
                               "<th style='text-align:right'>Priority</th>"
                               "<th style='text-align:right'>Exec px</th>"
                               "<th style='text-align:right'>Book %</th>"
                               "<th style='text-align:right'>Book $</th></tr>")
                    _ep_tr = []
                    for a in _ep_acts:
                        k = a["key"]
                        meta = by_key.get(k) or ov.ASSET_META.get(k, {})
                        _ep_w = float(a.get("target") or 0.0)
                        _ep_w_s = f"{_ep_w*100:.1f}%" if _ep_w > 0.0005 else "—"
                        _ep_amt = f"${_ep_w*_h_pv:,.0f}" if _ep_w > 0.0005 else "—"
                        _ep_p = a.get("priority")
                        _ep_p_s = f"{_ep_p:.2f}" if _ep_p is not None else "—"
                        _ep_x = _ep_px.get(k)
                        _ep_x_s = f"${_ep_x:,.2f}" if _ep_x else "—"
                        _ep_tr.append(
                            f"<tr style='border-bottom:1px solid #eef2f7'>"
                            f"<td style='padding:8px 10px'>"
                            f"{_pill(a.get('action') or '—', _ACTION_COL.get(a.get('action'), C_FLAT))}</td>"
                            f"<td style='font-weight:700'>{meta.get('emoji', '')} {k}"
                            f"{_kind_badge(meta.get('kind'))}"
                            f"<div style='font-size:11px;color:#64748b;font-weight:400'>"
                            f"{meta.get('name', '')}</div></td>"
                            f"<td style='font-size:12px'>{a.get('decision') or '—'}</td>"
                            f"<td style='text-align:right;font-variant-numeric:tabular-nums'>{_ep_p_s}</td>"
                            f"<td style='text-align:right;font-variant-numeric:tabular-nums'>{_ep_x_s}</td>"
                            f"<td style='text-align:right;font-weight:700'>{_ep_w_s}</td>"
                            f"<td style='text-align:right;font-weight:700;"
                            f"font-variant-numeric:tabular-nums'>{_ep_amt}</td></tr>")
                    if _epidle > 0.0005:
                        _ep_sata_px = _ep_px.get("SATA")
                        _ep_tr.append(
                            f"<tr style='border-top:2px solid #cbd5e1;background:#f8fafc'>"
                            f"<td style='padding:8px 10px'>{_pill('PARK', '#334155')}</td>"
                            f"<td style='font-weight:700'>💵 SATA"
                            f"<div style='font-size:11px;color:#64748b;font-weight:400'>"
                            f"{ov.SATA['name']}</div></td>"
                            f"<td style='font-size:12px;color:#334155'>Idle capital "
                            f"parked (~{ov.SATA['annual_rate']*100:.0f}%/yr)</td>"
                            f"<td style='text-align:right;color:#94a3b8'>—</td>"
                            f"<td style='text-align:right;font-variant-numeric:tabular-nums'>"
                            f"{f'${_ep_sata_px:,.2f}' if _ep_sata_px else '—'}</td>"
                            f"<td style='text-align:right;font-weight:800'>{_epidle*100:.1f}%</td>"
                            f"<td style='text-align:right;font-weight:800;"
                            f"font-variant-numeric:tabular-nums'>${_epidle*_h_pv:,.0f}</td></tr>")
                    st.markdown(f"<div style='overflow-x:auto;margin:8px 0;'>"
                                f"<table style='width:100%;border-collapse:collapse'>"
                                f"{_ep_hdr}{''.join(_ep_tr)}</table></div>",
                                unsafe_allow_html=True)
                    st.caption("Published decisions, entry-priority scores and "
                               "execution prices exactly as archived at publish "
                               "time (`data/overall/book_archive/`) — signature-"
                               "covered, never recomputed. **Book $** applies the "
                               "portfolio value above to the published weights.")

            # ── CURRENT POSITIONS AS OF THAT DATE (executed-book cost basis) ───
            # The mirror of the 🔴 Live tab's section, rolled back: the execution
            # report that was STANDING on the chosen date (the last rebalance the
            # executor ran on or before it — the account held that book for the
            # rest of the day), marked at that bar's official close instead of the
            # live spot.  Only appears once the executor has archived runs; before
            # that the archive is empty and the section says so.
            st.markdown("")
            with st.expander("💼 **Current Positions** — executed book cost basis × "
                             f"close on {_h_bar.strftime('%b %d, %Y')}", expanded=False):
                _HCP_C2, _HCP_IBKR = "📡 Collective2 model account", "🏦 IBKR account"
                _hcp_src = st.radio("Source", [_HCP_C2, _HCP_IBKR], index=0,
                                    horizontal=True, key="overall_hcp_source")
                _hcp_is_c2 = _hcp_src == _HCP_C2
                if _hcp_is_c2:
                    # the last C2 snapshot taken on or before the chosen date
                    _hcp_recs = [
                        {"executed_on": str(ov._ny_date(s_["fetched_at_utc"]).date()),
                         "as_of": s_.get("book_as_of") or "",
                         "payload": eb.from_c2_snapshot(s_)}
                        for s_ in get_c2_archive(_bucket())]
                else:
                    _hcp_recs = get_executed_archive(_bucket())
                _hcp_rec = eb.record_for(_hcp_recs, _h_sel) if _hcp_recs else None
                if not _hcp_recs:
                    st.info("No archived Collective2 snapshots yet "
                            "(`data/overall/c2_positions_archive/`)." if _hcp_is_c2 else
                            "No archived execution runs yet "
                            "(`data/overall/executed_archive/`), so there is no "
                            "record of what the account held on this date. This "
                            "section fills in as the IBKR executor rebalances and "
                            "archives each run — one dated record per signal bar.")
                elif _hcp_rec is None:
                    _hcp_first = min(r["executed_on"] for r in _hcp_recs)
                    st.info(f"**{_h_sel}** precedes the account archive — the "
                            f"first archived run is **{_hcp_first}**. Pick a later "
                            "date to see the account's real cost basis and P&L.")
                else:
                    _hcp_marks = {r["key"]: {"price": r["close"], "dchg": r["dchg"]}
                                  for r in _snap["rows"]}
                    _hcp = eb.current_positions(_hcp_rec["payload"], _hcp_marks)
                    _hcp_live = ((_hcp_rec["payload"].get("account_mode") or "paper")
                                 .lower() == "live")
                    _hcp_same = _hcp_rec["executed_on"] == str(pd.Timestamp(_h_sel).date())
                    st.caption(
                        "What the **account actually held** on this date, at the "
                        "price it actually paid — the broker's record, not the "
                        "engine's. Cost basis is the "
                        + ("Collective2 average fill from the snapshot taken"
                           if _hcp_is_c2 else
                           "IBKR average fill from the rebalance executed")
                        + f" **{_hcp_rec['executed_on']}** "
                        f"(signal bar **{_hcp_rec['as_of']}**)"
                        + ("" if _hcp_same else
                           f" — the last run standing on {_h_sel}, so this is the "
                           "book the account was carrying that day")
                        + ("; marked at each sleeve's official close on "
                           f"**{_h_bar.strftime('%b %d, %Y')}**, so the P&L is as "
                           "of that bar, not today. ")
                        + ("" if _hcp_is_c2 else
                           "🔴 **LIVE account** — real money." if _hcp_live
                           else "🧪 **Paper account.**"))
                    _render_current_positions(
                        _hcp, {r["key"]: r for r in _snap["rows"]},
                        mark_label=f"the {_h_bar.strftime('%b %d, %Y')} close")
                    if _hcp_rec["payload"].get("cash"):
                        st.caption(_no_tex(
                            f"💵 Uninvested cash at that run: "
                            f"**${float(_hcp_rec['payload']['cash']):,.0f}**"
                            + (f" · net liquidation "
                               f"**${float(_hcp_rec['payload']['net_liq']):,.0f}** "
                               f"(as reported then)"
                               if _hcp_rec["payload"].get("net_liq") else "")
                            + ". The full run — fills, drift vs the target book, the "
                              "raw report — is in the **✅ Executed Book** "
                              "app's 🕰️ Historical tab."))


# ══════════════════════════════════════════════════════════════════════════
# TAB 3 — COMBINED BACKTESTING
# ══════════════════════════════════════════════════════════════════════════
with tab_bt:
    if _tab_open(tab_bt):
        o = opt["optimal"]
        # ── strategy-logic selector: V1 / V2 rules over the whole history, or
        # the Combined splice (V1 before the cut-over, V2 from it) ──────────────
        _bt_view = _sv.render_view_radio(
            "overall_bt_strategy_view", default=_sv.VIEW_V2, what="back-test figures")
        _bt_ver = _sv.VIEW_TO_VERSION[_bt_view]
        try:
            _PFB = get_portfolio(_bucket(), _profile, _bt_ver) or _PF
        except Exception as _exc:
            st.warning(f"Could not build the {_bt_view} replay ({_exc}); showing the "
                       "live-logic replay instead.")
            _PFB = _PF
        _parents_b = []
        for _pk in ov.PARENT_KEYS:
            _grp = [r for r in _PFB["results"] if r["parent"] == _pk]
            if _grp:
                _parents_b.append((_pk, _grp))
        st.caption(f"Showing **{_bt_view}** — "
                   + ("each day under the strategy logic actually in effect "
                      "(V1 before the cut-over, V2 from it)." if _bt_ver == "combined" else
                      f"the {_sv.version_label(_bt_ver)} rules replayed over the whole history"
                      + (" (what-if before the cut-over)." if _bt_ver == "v2" else ".")))
        _wf_bt = _PFB["wf"]
        _wfm = _wf_bt["metrics"]
        _oos_lo, _oos_hi = ov.oos_start_span()
        _oos_span = _oos_lo if _oos_lo == _oos_hi else f"{_oos_lo}–{_oos_hi}"
        st.markdown("## 📊 The combined strategy — walk-forward gated replay")
        st.caption("Each instrument's signal-driven strategy produces a daily return "
                   "stream (long when its parent signal is on, otherwise **idle "
                   "capital earns the SATA yield ~13%/yr**). The back-test replays "
                   "the SAME daily logic the live book runs: capital deployed only "
                   "to the sleeves in the market, sized by anchor weights **tilted "
                   "by the as-of entry-priority read** and water-filled to the "
                   "profile caps. Anchors are **re-fit each quarter start on prior "
                   "data only** (equal-weight before enough history exists), priority "
                   "inputs are lagged one bar — nothing in the curve uses "
                   "information from after the day it describes. Out-of-sample "
                   f"from {_oos_span} depending on the instrument (staggered starts — "
                   "newer sleeves like BTC begin ~2024); $100k start.")
        # ── risk-profile trade-off: leaning on β / 2× proxies ───────────────
        st.markdown(f"**Risk profile: `{_profile}`** — "
                    f"{ov.RISK_PROFILES[_profile]['blurb']} "
                    f"_(change it in the sidebar.)_")
        comp = get_profile_comparison(_bucket(), _bt_ver)
        if comp:
            ch = ("<tr style='background:#f1f5f9;font-size:12px;text-align:left'>"
                  "<th style='padding:6px 10px'>Profile</th>"
                  "<th style='text-align:right'>Return</th><th style='text-align:right'>CAGR</th>"
                  "<th style='text-align:right'>Max DD</th><th style='text-align:right'>Sharpe</th>"
                  "<th style='text-align:right'>β + 2× weight</th></tr>")
            crows = []
            for row in comp:
                hi = "background:#eff6ff;" if row["name"] == _profile else ""
                crows.append(
                    f"<tr style='border-bottom:1px solid #eef2f7;{hi}'>"
                    f"<td style='padding:6px 10px;font-weight:700'>{row['name']}"
                    f"{' ◄ active' if row['name']==_profile else ''}</td>"
                    f"<td style='text-align:right;font-weight:600'>{row['total_ret']*100:,.0f}%</td>"
                    f"<td style='text-align:right'>{row['cagr']*100:.0f}%</td>"
                    f"<td style='text-align:right;color:{C_EXIT}'>{row['mdd']*100:.0f}%</td>"
                    f"<td style='text-align:right;font-weight:600'>{row['sharpe']:.2f}</td>"
                    f"<td style='text-align:right'>{row['betalev']*100:.0f}%</td></tr>")
            st.markdown(f"<div style='overflow-x:auto;margin:8px 0;'>"
                        f"<table style='width:100%;border-collapse:collapse'>{ch}{''.join(crows)}</table></div>",
                        unsafe_allow_html=True)
            st.caption("Loading the high-beta / leveraged proxies (β + 2× weight) "
                       "**boosts return but lowers Sharpe** — the drawdown deepens "
                       "faster than the return. Growth leans harder on the β / 2× "
                       "sleeves than Balanced inside a −22% drawdown budget.")
        st.markdown("")

        # net-of-cost estimate: 5 bp of every unit of notional traded (IBKR Pro
        # commission + spread), charged on the replay's own daily weight changes
        _bt_cost_bps = 5.0
        _bt_traded = (_wf_bt["weights"].diff().abs().sum(axis=1)
                      + _wf_bt["sata"].diff().abs()).fillna(0.0)
        _bt_net_ret = _wf_bt["ret"] - _bt_traded.reindex(_wf_bt["ret"].index).fillna(0.0) * _bt_cost_bps / 1e4
        _bt_net = ov.curve_metrics(ov._equity(_bt_net_ret))
        m = st.columns(5)
        m[0].metric("Overall strategy — total return", f"{_wfm['total_ret']*100:,.0f}%",
                    delta=f"{_wfm['cagr']*100:+.0f}% CAGR")
        m[1].metric(f"Net of {_bt_cost_bps:.0f} bp/trade (est.)", f"{_bt_net['total_ret']*100:,.0f}%",
                    delta=f"Sharpe {_bt_net['sharpe']:.2f}", delta_color="off",
                    help="The same replay with 5 bp of every unit of notional traded "
                         "deducted each day (an IBKR Pro commission + spread estimate) "
                         "— the gross figure to its left charges nothing. The 📈 P&L "
                         "section's 🏦 toggle runs the exact per-order IBKR schedule.")
        m[2].metric("Max drawdown", f"{_wfm['mdd']*100:.0f}%",
                    delta=f"vs {bm['bh_equal']['mdd']*100:.0f}% buy&hold", delta_color="inverse")
        m[3].metric("Sharpe", f"{_wfm['sharpe']:.2f}",
                    delta=f"vs {bm['bh_equal']['sharpe']:.2f} buy&hold")
        m[4].metric("Volatility (ann.)", f"{_wfm['vol']*100:.0f}%")

        st.markdown("#### Today's anchor weights (live book)")
        wc = st.columns([2, 1])
        with wc[0]:
            wk = [(c, o["weights"][c]) for c in opt["cols"] if o["weights"][c] > 0.002]
            wk.sort(key=lambda x: -x[1])
            fig = go.Figure(go.Bar(
                x=[w * 100 for _, w in wk],
                y=[f"{c}{'  2×' if by_key[c]['kind']=='lev' else '  β' if by_key[c]['kind']=='beta' else ''}"
                   for c, _ in wk],
                orientation="h", marker=dict(color=[by_key[c]["accent"] for c, _ in wk]),
                text=[f"{w*100:.1f}%" for _, w in wk], textposition="outside"))
            fig.update_layout(height=360, margin=dict(t=10, b=10, l=10, r=30),
                              xaxis_title="allocation %", yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)
        with wc[1]:
            st.markdown("**Allocation scheme**")
            cmp_rows = []
            for nm, key in [("Optimal", "optimal"), ("Risk parity", "risk_parity"),
                            ("Equal weight", "equal")]:
                d = opt[key]
                cmp_rows.append(f"<tr><td style='padding:4px 6px'>{nm}</td>"
                                f"<td style='text-align:right'>{d['total_ret']*100:,.0f}%</td>"
                                f"<td style='text-align:right'>{d['mdd']*100:.0f}%</td>"
                                f"<td style='text-align:right'>{d['sharpe']:.2f}</td></tr>")
            st.markdown(
                "<div style='overflow-x:auto;margin:8px 0;'>"
                "<table style='width:100%;font-size:13px;border-collapse:collapse'>"
                "<tr style='background:#f1f5f9'><th style='text-align:left;padding:4px 6px'>Scheme</th>"
                "<th style='text-align:right'>Ret</th><th style='text-align:right'>MDD</th>"
                "<th style='text-align:right'>Sharpe</th></tr>" + "".join(cmp_rows) + "</table></div>",
                unsafe_allow_html=True)
            st.caption("Leveraged sleeves capped at 10%, high-beta at 18%, core at "
                       "30% — so the optimiser only leans on the 2× / β names when "
                       "they improve risk-adjusted return. These weights anchor "
                       "**today's live book**; the back-test above re-fits its own "
                       "anchors each quarter on prior data only (this scheme table is "
                       "a static-blend diagnostic of the current fit, not the "
                       "back-test).")

        st.markdown("#### Growth of $100k — combined vs benchmarks")
        fig = go.Figure()
        styles = {STRAT_CURVE: ("#111827", 3),
                  "Equal-weight strategies": ("#0ea5e9", 1.7),
                  "Equal-weight Buy & Hold": ("#94a3b8", 1.7)}
        for name, curve in _PFB["curves"].items():
            cc2, wdt = styles.get(name, ("#888", 1.5))
            fig.add_trace(go.Scatter(x=curve.index, y=curve.to_numpy() * 100000,
                                     name=name, line=dict(color=cc2, width=wdt)))
        fig.update_layout(height=440, margin=dict(t=20, b=10, l=10, r=10),
                          yaxis_title="Portfolio value ($)", yaxis_type="log",
                          legend=dict(orientation="h", y=1.08), hovermode="x unified")
        _add_version_markers(fig, _PFB["curves"][STRAT_CURVE].index[0],
                             _PFB["curves"][STRAT_CURVE].index[-1],
                             combined=(_bt_ver == "combined"))
        st.plotly_chart(fig, use_container_width=True)

        # ── daily % allocation through time — the replayed book, day by day ────
        if st.toggle("📊 Daily % allocation by asset — how the replayed book was "
                     "deployed through time (toggle on/off)",
                     value=True, key="overall_alloc_history"):
            st.plotly_chart(
                _alloc_area_fig(_wf_bt["weights"], _wf_bt["sata"],
                                "Daily % allocation — every asset plus SATA "
                                "and cash (stacks to 100%)",
                                cash=_wf_bt.get("cash")),
                use_container_width=True)
            st.caption("The book the back-test compounds each day, **one colour "
                       "per signal group** (e.g. ₿ BTC covers BTC·MSTR·MSTU·ETH — "
                       "hover any band for that day's per-asset split); grey on "
                       "top is idle cash in **SATA**. Bands widen and narrow "
                       "daily as priorities move — even when no Action signal "
                       "changes — exactly like the live book.")

        opt_curve = _PFB["curves"][STRAT_CURVE]
        dd = opt_curve / opt_curve.cummax() - 1
        figd = go.Figure(go.Scatter(x=dd.index, y=dd.to_numpy() * 100, fill="tozeroy",
                                    line=dict(color=C_EXIT, width=1)))
        figd.update_layout(height=230, margin=dict(t=10, b=10, l=10, r=10),
                           yaxis_title="drawdown %",
                           title=dict(text="Overall strategy — drawdown", font_size=13))
        st.plotly_chart(figd, use_container_width=True)

        st.markdown("#### Performance by market regime")
        ph = ("<tr style='background:#f1f5f9'><th style='text-align:left;padding:6px 10px'>Window</th>"
              "<th style='text-align:right'>Return</th><th style='text-align:right'>CAGR</th>"
              "<th style='text-align:right'>Max DD</th><th style='text-align:right'>Sharpe</th></tr>")
        pr = []
        for row in _PFB["per"]:
            pr.append(f"<tr style='border-bottom:1px solid #eef2f7'>"
                      f"<td style='padding:6px 10px'>{row['label']}</td>"
                      f"<td style='text-align:right;font-weight:600'>{row['total_ret']*100:,.0f}%</td>"
                      f"<td style='text-align:right'>{row['cagr']*100:.0f}%</td>"
                      f"<td style='text-align:right;color:{C_EXIT}'>{row['mdd']*100:.0f}%</td>"
                      f"<td style='text-align:right;font-weight:600'>{row['sharpe']:.2f}</td></tr>")
        st.markdown(f"<div style='overflow-x:auto;margin:8px 0;'>"
                    f"<table style='width:100%;border-collapse:collapse'>{ph}{''.join(pr)}</table></div>",
                    unsafe_allow_html=True)

        st.markdown("#### Per-instrument strategy (standalone, model-OOS — "
                    "strategy parameters tuned in-window)")
        st.caption("Each instrument's signal-driven strategy vs buy-&-hold, and its "
                   "anchor weight in today's live book. Grouped by signal — β = high-beta "
                   "sibling, 2× = leveraged. **Siblings (↳) are traded off their "
                   "parent's signal**, not their own: MSTR/MSTU/ETH enter and exit on "
                   "BTC's divergence signal, GDX/UGL on gold's, XOP/ERX on XLE's — the "
                   "higher-beta name executes on its own price but is steered by the "
                   "cleaner parent read. Every asset here runs its **own app's actual "
                   "engine** — BTC/MSTR/MSTU/ETH via the BTC app's trained CT model, "
                   "GLDM/GDX/UGL via the Gold app's Divergence Pure-Regime, the ETFs "
                   "via their tuned configs — so these numbers match each source app. "
                   "(BTC's CT features begin ~2024, so its sleeve covers a shorter "
                   "window than the earliest-start ETFs.)")
        ah = ("<tr style='background:#f1f5f9'><th style='text-align:left;padding:6px 10px'>Instrument</th>"
              "<th>Signal / engine</th><th style='text-align:right'>Strat</th>"
              "<th style='text-align:right'>Buy&amp;Hold</th><th style='text-align:right'>Max DD</th>"
              "<th style='text-align:right'>Sharpe</th><th style='text-align:right'>Win%</th>"
              "<th style='text-align:right'>Anchor wt</th></tr>")
        ar = []
        for pk, grp in _parents_b:
            for res in grp:
                mm = res["metrics"]; bb = res["bh_metrics"]
                beat = mm["total_ret"] >= bb["total_ret"]
                base_eng = ("CT-Divergence" if res["mode"] == "ct-divergence"
                            else res.get("engine_label")
                            or (f"MA{res['ma_window']}" if res["mode"] == "ma" else "Divergence"))
                if res["key"] == res["parent"]:          # this app's own signal instrument
                    eng = f"{base_eng} signal"
                else:                                     # sibling traded off the parent signal
                    eng = f"↳ off {res['parent']} {base_eng}"
                ar.append(f"<tr style='border-bottom:1px solid #eef2f7'>"
                          f"<td style='padding:6px 10px;font-weight:700'>{res['key']}"
                          f"{_kind_badge(res['kind'])}"
                          f"<span style='font-size:11px;color:#94a3b8;font-weight:400'> {res['name']}</span></td>"
                          f"<td style='font-size:12px;color:#64748b'>{eng}</td>"
                          f"<td style='text-align:right;font-weight:600;color:{C_BUY if beat else '#111'}'>"
                          f"{mm['total_ret']*100:,.0f}%</td>"
                          f"<td style='text-align:right;color:#64748b'>{bb['total_ret']*100:,.0f}%</td>"
                          f"<td style='text-align:right;color:{C_EXIT}'>{mm['mdd']*100:.0f}%</td>"
                          f"<td style='text-align:right'>{mm['sharpe']:.2f}</td>"
                          f"<td style='text-align:right'>{res['win_rate']:.0f}%</td>"
                          f"<td style='text-align:right;font-weight:700'>"
                          f"{o['weights'].get(res['key'],0)*100:.1f}%</td></tr>")
        st.markdown(f"<div style='overflow-x:auto;margin:8px 0;'>"
                    f"<table style='width:100%;border-collapse:collapse'>{ah}{''.join(ar)}</table></div>",
                    unsafe_allow_html=True)

        st.success(
            f"**Bottom line.** Replaying the daily gate/tilt book across "
            f"{N_ALL} instruments — including the higher-beta MSTR/MSTU, GDX/UGL and XOP "
            f"sleeves, used only when they earn their capped slots — the strategy "
            f"returned **{_wfm['total_ret']*100:,.0f}%** at **{_wfm['mdd']*100:.0f}%** "
            f"max drawdown (Sharpe **{_wfm['sharpe']:.2f}**), versus an equal-weight "
            f"buy-&-hold of the same instruments at **{bm['bh_equal']['total_ret']*100:,.0f}%** "
            f"but a **{bm['bh_equal']['mdd']*100:.0f}%** drawdown "
            f"(Sharpe **{bm['bh_equal']['sharpe']:.2f}**).")
        st.caption("⚠️ The replay is walk-forward (anchors re-fit each quarter start on prior "
                   "data only, priority inputs lagged a bar, no fundamental overlay), "
                   "but per-sleeve strategy *parameters* were tuned on history and "
                   "no transaction costs are charged — a daily-rebalanced book "
                   "trades often. Strategy curves park idle capital in SATA "
                   "(~13%/yr, an assumed-constant series applied over the whole "
                   "history); the buy-&-hold benchmark is always fully invested "
                   "with no SATA. Not investment advice.")


# ══════════════════════════════════════════════════════════════════════════
# TAB 4 — METHODOLOGY
# ══════════════════════════════════════════════════════════════════════════
with tab_explain:
    if _tab_open(tab_explain):
        st.markdown("## 🧠 How Overall Trading works")
        st.markdown(
            """
**The idea.** Every other app trades one signal. *Overall Trading* runs all of
them — each app's 1× primary **plus its higher-beta / leveraged siblings** —
through **one unified daily engine**, so their signals, positions and back-tests
sit side-by-side and blend into a single portfolio.

**The universe.** Each sibling is traded off its **parent's**
signal (never its own), exactly as the dedicated apps do. Entry and exit rules
are summarised per app (all decided on **completed daily closes**). The rules
below are **Strategy Logic V2**, trading since 2026-10-09; where V1 differed it
is noted in brackets, and the **Strategy V1 / V2 / Combined** selector on the
Backtesting tab replays either generation:

| App / signal | Traded instruments | Engine | Entry criteria | Exit criteria |
|---|---|---|---|---|
| ₿ **BTC** | BTC · ETH · MSTR (β) · MSTU (2×) | CT-model Divergence · Standard-MA gate | U1 divergence — predicted-high error > +1.3% with ≥2 high-breaks (3d), price above the 30-day MA | Regime-adaptive D2/D3 (err_hi < −1.3%); BTC signal-only, MSTR −3% / MSTU −6% / ETH −8% stops (2026-07-25 honest-fill re-sweep) + post-stop re-entry (5-bar V-reversal, 12-bar U1 override) |
| 🥇 **Gold Trend (GLDM)** | GLDM · UGL (2×) | Dual-MA 25/100 + rising-SMA gate | 25-day SMA of the GLDM close crosses above the 100-day **and the 100-day SMA is rising over 20 bars** (V2 gate; decided at the close) | 25-day SMA crosses back below the 100-day, **or the close falls 10% (GLDM) / 12% (UGL) below its highest close since entry** — trailing stop, no fixed stop (V1: bare cross, −3% fixed stops) |
| ⛏️ **Gold Miners (GDXM)** | GDX (β) · NUGT (2×) | Divergence Pure-Regime | U1 divergence on the GLDM signal (err_hi 3d-avg > +0.10% with ≥2 high-breaks) + regime confirm | D2 fade (err_hi < −0.20%) or D3 exhaustion; GDX −5%, NUGT −8% |
| 🖥️ **SOXX** | SOXX · SOXL (3×) | Dual-MA 25/100 | 25-day SMA crosses above the 100-day SMA | 25-day SMA crosses back below the 100-day; SOXX −5% stop, SOXL signal-only |
| ⚡ **GRID** | GRID | MACD 10/20/9 + up-trend gate | MACD histogram turns positive **and, under V2, the close is above its 100-day SMA** | MACD histogram turns negative **or the close drops below its 100-day SMA** (V2 gate); −5% stop (V1: bare MACD) |
| 🛢️ **XLE** | XLE · XOP (β; OIH under V1) · ERX (2×) | Crash-shield quasi-B&H | Long by default; (re-)enter when the close is above the 50-day SMA and not in a crash state | Exit only while the close sits >30% below its rolling 52-week high (crash, not correction); no fixed stop |
| 🧲 **REMX** | REMX | Dual-MA 50/200 golden cross + hold rule | 50-day SMA crosses above the 200-day SMA (and, under V2, the 20-day SMA is above the 100-day) | 50-day SMA crosses back below the 200-day, **or the 20-day SMA drops below the 100-day** (V2 hold rule); −5% stop (V1: cross-down or stop only) |
| ⛏️ **WGMI** | WGMI (β) | MA50 + vol filter + BTC gate | Close above the 50-day SMA AND 10-day realised vol < 0.95× its 189-day median **AND Bitcoin above its own 50-day SMA** (V2 parent gate, entries only) | Close below the 50-day SMA or vol spikes above the filter; no fixed stop (unchanged in V2) |
| ☀️ **PBW** | PBW | Divergence Pure-Regime | U1 divergence (err_hi 3d-avg > +0.42% with ≥2 high-breaks) + regime confirm | D2 fade (err_hi < −0.18%) or D3 exhaustion; −10% stop |
| 🤖 **ARTY** | ARTY | Divergence Pure-Regime | U1 divergence (err_hi 3d-avg > +0.32% with ≥2 high-breaks) + regime confirm | D2 fade (err_hi < −0.46%) or D3 exhaustion; signal-only (no fixed stop) |

*Shorthand:* **U1** = bullish divergence (the model's predicted daily high
overshoots while price breaks its recent highs) · **D1** = downtrend pressure
(repeated low-breaks) · **D2** = momentum fade · **D3** = exhaustion ·
**regime confirm** = price above a rising short MA, or a clean 10-day recovery,
or a V-reversal gate (active 5 bars after a trigger for BTC sleeves, 3 bars for the others) · **signal-only** = exits on the signal with no fixed
stop (kept where the 2026-07-25 honest-fill stop sweeps showed a fixed stop
only whipsaws). Siblings share the
parent's entry/exit **timing** but fill at their own price with their own stop.

Every asset runs the **exact engine its own app trades**, so the Overall app's
signals, positions and back-tests match each source app:

- **BTC / ETH / MSTR / MSTU** run the **BTC app's own trained CT model**
  (`inference_assets_ct.joblib`, 116 features incl. Bitcoin on-chain + Coinbase
  premium) with the app's live **Standard MA (above-MA30) entry gate** (U1>+1.3%
  + ≥2 high-breaks, regime-adaptive D2/D3 exit, MA30 gate, per-asset stops, SL
  re-entry) — all four assets share the same gate. Since the **2026-07-25
  look-ahead fix**, MSTR/MSTU fills land at the first exchange close *after*
  the 12:00-UTC signal moment (the old same-date fill preceded the signal by
  ~15 h and banked the overnight gap; config-unchanged the fix moved MSTR
  +296%→+184% and MSTU +685%→+402% — BTC/ETH unchanged). Stops were then
  re-swept on the honest fill (MSTR −3%, MSTU −6%, ETH −8%; BTC stop-less),
  giving **BTC +58% · MSTR +245% · MSTU +677% · ETH +40%** on the 2026-07-25
  vintage. Figures drift with data-vintage refreshes. The CT feature data
  begins ~2023-11, so the BTC sleeve covers ~2024→now (the combined engine
  handles the staggered start), and the CT model's training window extends
  into the displayed period — only bars after its `train_end` are model-blind.
- **GLDM / GDX / UGL / NUGT** run the **Gold app's `backtest_gldm`** middle-path
  split — dual-MA 25/100 for GLDM/UGL, Divergence Pure-Regime for GDX/NUGT —
  — under Strategy Logic V2 the dual-MA sleeves take the cross only while the
  100-day SMA is rising (20 bars) and exit on trailing stops (GLDM 10%, UGL
  12% below the highest close since entry) with no fixed stop; the miners keep
  their fixed stops (GDX −5%, NUGT −8% after the 2026-07-25 re-sweep) and are
  identical in V1 and V2 (V1 traded GLDM/UGL with −3% fixed stops). Since the
  2026-07-25 look-ahead fix the divergence engine decides at close i−1 and
  fills at close i (its signal needs bar i's realized high/low). Model-OOS
  2021→now: V1 **GLDM +137% · UGL +302%**, V2 **GLDM +162% · UGL +366%**, and
  **GDX +110% · NUGT +217%** on the fix-date vintage (strategy thresholds tuned
  on this window; older LEV_SIBLINGS_STOP_EVAL.md figures pre-date the causal
  H/L fix and are historical).
- **SOXX / GRID / XLE / REMX / WGMI / PBW / ARTY** reuse their **exact
  `ticker_config`** entries through the same `backtest_ticker` engine their apps
  use (SOXX 25/100 dual-MA driving the stop-less 3× SOXL, GRID MACD 10/20/9 — under V2 taken only above the 100-day SMA —
  WGMI 50-day SMA + vol-filter — under V2 entering only while Bitcoin is above
  its 50-day SMA — REMX 50/200 golden cross — under V2 held only while its
  20-day SMA is above the 100-day — and XLE / PBW / ARTY divergence
  Pure-Regime — XLE's signal also driving XOP (OIH under V1) and the stop-less
  2× ERX). These match their apps bar-for-bar.

**Live signals & positions.** For each app we fetch data, fit the H/L band model
out-of-sample, replay the strategy bar-by-bar, and read off the current alert
level, whether we're long, entry price/date, unrealised P&L, stop (or a
signal-only exit for the no-stop sleeves — **BTC, ARTY, the XLE sleeve
(XLE · XOP · ERX), the 3× SOXL** and **WGMI** carry no fixed stop, where the
stop sweeps showed a fixed stop only whipsaws) and days held —
for the primary **and** each sibling (which shares the parent's entry/exit timing
but has its own fill price and P&L). That drives the **action plan** and the
**allocation donuts**.

**Rebalancing moves.** The 🔁 collapsible box on the Live tab holds both
rebalancing views. The first lists the trades that take the book **actually in
force** — the published **Current Targetbook**, the artifact the IBKR executor
trades (never a synthetic reconstruction) — to the live-adjusted recommended
target, each delta routed to/from SATA. A 🎛️ include/exclude overlay can drop
a position first; its weight parks in SATA and is never redistributed to the
survivors. The second view compares the **previous → current published books**
with the optimizer's recorded rationale per move — a **signal fired** (fresh
entry), a **signal died** (exit / trend break / retired from the universe), or
the **priority tilt drifted** and the water-fill re-spread the difference —
read from the published payloads themselves, not a live recomputation.

**The optimal allocation.** Each strategy is long when its signal is on and
otherwise parks idle capital in **SATA** (see below), producing a daily return
stream. We Monte-Carlo long-only blends (sum = 100%) with **per-instrument caps
set by the active risk profile** (see below) and pick the winner by that
profile's objective, so returns are maximised while drawdown stays inside the
budget. The tight caps mean the 2× / β sleeves only get weight when they
genuinely improve the risk-adjusted result. These full-history weights anchor
**today's live book only**.

**The combined back-test = walk-forward gated replay.** Historical performance
is NOT a fixed-weight blend. Every day of the back-test rebuilds the book the
live logic would have held **using only information available at the previous
close**: the sleeves in the market that day get capital, sized by anchor
weights × (0.5 + entry-priority) and water-filled to the profile caps, with the
remainder in SATA — and, under **Strategy Logic V2**, the **adds-only** rule (a
held sleeve is never trimmed by the tilt; added to only when its target rises
≥ 8 pp) and the **parent-cluster cap** (the sleeves sharing one parent signal,
e.g. XLE → XOP/ERX, never exceed 30% of the book combined) apply from the
cut-over — and, for the **Balanced** profile, the BTC cluster's weight is
divided by a **fixed split** (MSTR 45 · MSTU 30 · BTC 20 · ETH 5) rather than
by the tilt. Anchor weights are **re-fit at every quarter start
(Jan/Apr/Jul/Oct 1) on the data before that date** (cap-normalised equal
weight before enough history exists, and a sleeve with no return inside the
fit window — e.g. the BTC/ETH sleeves before 2024-03, XOP before the V2
cut-over in Combined — is left out of that fit and carries the equal-weight
constant; quarterly refits were adopted after the adaptivity eval showed they
beat annual on both return and Sharpe), the
priority inputs are their as-of analogues (momentum vs the 50-day SMA, the
rolling sentiment gauge, *expanding* win-rate and Sharpe, the MA20 bull-regime
rule) lagged one bar, and the fundamental overlay is excluded throughout.
Position state **carries across non-trading days** (the crypto sleeves put
weekends into the calendar; a carried equity position keeps its weight and
contributes 0 return until its next bar), and **the SATA leg earns SATA's
real daily total return** (price change plus dividends, `data/sata/`) from
its 2025-11-06 listing — before that, the coupon on weekday bars only
(0.13/250 per *business* day). The 📊 tab's
daily-allocation chart shows this replayed book through time.

**Risk profiles.** The ⚙️ switch on the Live tab bundles the per-kind caps, the
optimiser objective and a drawdown budget:

| Profile | Caps (core / β / 2×) | Objective |
|---|---|---|
| **Balanced** (default) | 30% / 18% / 10% | Hold Sharpe near its max — best risk-adjusted blend |
| **Growth** | 30% / 25% / 18% | Maximise return inside a **−22%** drawdown budget |

β / 2× exposure rises Balanced → Growth: more return, deeper drawdowns, lower
Sharpe. Every number on the Live and Backtesting tabs follows the selected
profile. Under **Strategy Logic V2** the per-kind caps are bounded by a
**parent-cluster cap of 30%** in every profile: XLE + XOP + ERX, GLDM + UGL,
SOXX + SOXL, GDX + NUGT and BTC + MSTR + MSTU + ETH each trade one parent
signal, and the per-kind caps alone would let one signal own up to 58% of the
book (the energy crash-shield exits 30% below XLE's 52-week high, so that book
could lose ~19% before the signal fired). Balanced replay, 3 optimiser seeds:
max drawdown −18.7% → −13.5%, Sharpe 1.8 → 2.1, return within 3% of the
un-capped book (the cost sits in 2022's energy bull).

**Balanced crypto-cluster split.** BTC, MSTR, MSTU and ETH trade one signal and
enter/exit together on ~98% of days, so how the cluster's weight is divided is
a pure vehicle-mix choice. Under V2 the **Balanced** profile sizes the cluster
as above (tilt, caps, 30% cluster cap) and then divides its weight
**MSTR 45% · MSTU 30% · BTC 20% · ETH 5%** (shares renormalised over the
members funded, each inside its per-sleeve cap — MSTU 9% ≤ 10%). The tilt used
to put up to 29% of the book in BTC or 25% in ETH, the weakest sleeve. Balanced
replay vs the tilt split, same seeds (full 2021 →, 3-seed mean, 5 bp costs):
return +885% → +950%, Sharpe 1.93 → 1.98, max drawdown within 0.1 pt; hold-out
(2025-07 →) +146% → +149% at −9.4% → −9.2%. Growth / Aggressive keep the tilt
split (no hold-out edge); V1 never had the rule.

**Balanced crypto cluster may add.** V2's adds-only pin freezes a held sleeve
at its entry weight unless its target rises ≥ 8 pp — which left the crypto
cluster at its ~13% entry size while V1's daily re-sizing grew it to ~31% as
other sleeves exited (crypto realized P&L since 2026-03-01, Balanced: V1 +13.0c
vs V2 +7.4c per $1). For the Balanced BTC cluster the band is **0**: a held
crypto sleeve is added to whenever its target rises and is never trimmed by the
tilt (the 30% cluster cap and the book-overflow rule still apply). Replay vs the
fixed split with the 8 pp pin (3-seed mean, 5 bp): return +950% → +1,062%,
Sharpe 1.98 → 2.00, max drawdown −13.7% → −13.6%, better on every seed; crypto
realized since March +7.9c → +12.4c. Trade-off: on the production seed alone the
recent windows show a 0.4 pt deeper max drawdown and Sharpe 2.89 vs 2.96.
Growth / Aggressive keep the plain pin. Evidence and the no-degradation gate:
`CRYPTO_CLUSTER_MIX_EVAL.md`.

(An *Aggressive* profile — 35/40/35 caps, −38% budget — exists in
`overall_core` for the CLI tools but is retired from this UI: its drawdown
budget was judged too deep to publish.)

**Fundamental overlay — retired.** Earlier builds offered a 🔭 toggle applying
a mid-2026 sector forward-view multiplier to the anchor weights. It has been
**removed everywhere** (app and the daily Target-Book publisher): the view was
formed knowing how 2021→2026 played out, so any use of it — even for today's
book — bakes a hindsight-formed conviction into the sizing. All allocations
are now the pure quant optimum under the profile caps.

**Entry priority.** When several instruments signal entry at once — or one fires
while others are already held — a **priority score (0–1)** decides which get
funded and how much. It blends four current-conditions reads, each normalised
across the competing candidates: **momentum** (0.28, distance above the 50-day
SMA), **macro sentiment** (0.24, the app's 0–100 gauge), the strategy's
**back-tested win-rate** (0.20), its **risk-adjusted edge** (0.18, OOS Sharpe)
and **regime** (0.10, bull vs bear). Each instrument's target = its optimal
weight × (0.5 + priority), water-filled to the caps (and, under V2, bound by the
parent-cluster cap) — so the highest-priority signals in today's tape get the
largest slices.

**Today's book, SATA & cash.** Capital is deployed only to instruments currently
signalling long (or firing a fresh entry); the held/opened **risk assets total
100%** when the caps allow, and **whatever can't be deployed is parked in SATA**
— *Strive's Variable-Rate Series A Perpetual Preferred*, a US-listed security
paying a ~13% annual coupon as a daily dividend on $100 par (≈13.88% effective
reinvested) — **up to 30% of the book under Strategy Logic V2; any excess stays
in cash earning 0%** (a preferred's price can fall, so SATA exposure is bounded;
V1 parked all idle capital in SATA). With **no open positions the book sits 30%
in SATA and 70% in cash** until a signal fires. The back-test applies the same
split — SATA earns its real total return (price and dividends) since its
listing, the coupon before it; cash earns nothing — so the combined curve and
every P&L figure follow it (at the cap's introduction, Balanced replay: return
+1,241% → +1,196%, drawdown unchanged; the cost is the lost coupon on the cash
leg). Since listing the back-test carries SATA's real price risk — it fell 16%
in a week in June 2026 — which is exactly what the cap bounds. Evidence:
`SATA_CAP_EVAL.md`.

**🩺 Strategy Health — the decay watchdog.** Every sleeve's config was
*selected* by sweeping candidates over the same history it is reported on, so
the live edge is expected to be smaller than the back-tested edge — and simple
technical rules (dual-MA, MACD, divergence gates) are exactly the class of
signal that dies when the regime that made them work ends. A nightly job
(right after the Target-Book publish) therefore rebuilds **four monitors** per
sleeve and per profile and commits the snapshot the 🩺 **Strategy Health** app
reads:

| Monitor | Question |
|---|---|
| **M1** Book-vs-replay tracking | Is the *published* book earning what the model says it should? |
| **M2** Drawdown tripwires | Has the curve gone deeper — or stayed underwater longer — than its own history ever did? |
| **M3** Edge vs Buy & Hold | Is the *timing* alpha alive, or is absolute P&L just the asset rallying? |
| **M4** Trade expectancy | Are the last 20 trades consistent with the sleeve's own trade distribution? |

Each monitor reports 🟢 healthy · 🟡 warning · 🔴 alarm · ⬜ warming-up (not
enough data — deliberately *not* green), with thresholds fixed **ex-ante** and
each breach's first date persisted in the committed artifact, so a one-day
flicker never escalates and every flag's history is auditable in git. The
worst state surfaces as the one-line badge under this app's title. **The
monitor never changes a weight** — the adaptivity eval's penalty-box variant
showed auto-de-rating cold sleeves was neutral-to-negative — so an alarm
triggers the *human* review protocol: re-run the sleeve's honest-fill re-sweep
and decide (retune, de-rate, or retire). With ~18 monitored sleeves about one
🟡 at any time is expected by chance; act on 🔴, or on a 🟡 that persists.
Full design + thresholds: `STRATEGY_HEALTH.md`.

**Honest caveats.**
- The back-test's *allocation layer* is walk-forward (anchors fit on prior data
  only, as-of priority inputs, no overlay), but each sleeve's **strategy
  parameters** (thresholds, stops, MA windows) were tuned on history, and the
  BTC CT model's training window extends into the displayed period — the
  replay removes the weight-level look-ahead, not parameter-tuning bias.
- No transaction costs or slippage are charged, and the daily-rebalanced book
  trades far more often than a fixed blend.
- SATA is modelled (per the BTC app's framing) as always having existed, flat at
  $100 par, paying its ~13% daily dividend across every period — an assumption,
  not a market-tested series.
- Leveraged sleeves (MSTU, UGL, NUGT, ERX 2× and SOXL 3×) and high-beta names
  compound decay and gap risk; the caps bound but don't remove that.
- This is a **daily** engine. The BTC and Gold apps' canonical **hourly**
  Pure-Regime signals live in those apps — open them from the sidebar.
- Nothing here is investment advice.
        """)


st.caption(f"Overall Trading · unified daily engine · {len(results)} instruments · "
           f"data to {as_of.strftime('%Y-%m-%d')} · not investment advice.")
