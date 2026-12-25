"""Would adding a CIBR (First Trust NASDAQ Cybersecurity ETF) sleeve improve the
Overall back-test — over the full out-of-sample window and calendar-YTD?

Read-only: CIBR is registered at RUNTIME only (``ticker_config.CONFIGS`` /
``overall_core.ASSET_META``); no repo config, universe or book is touched.

Method
  * Sleeve rule picked on a TRAIN window (2021-2024) by Sharpe over the repo's
    trend families, then judged on the 2025+ hold-out (selection is not on YTD).
  * Portfolio: the repo's real V2 ``walkforward_gated_replay`` (adds-only band,
    30 % cluster cap, SATA cap, fixed crypto split) for all three risk profiles
    and two optimiser seeds, baseline universe vs baseline + CIBR.

    python scripts/eval_cibr_sleeve.py
"""
from __future__ import annotations

import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

warnings.filterwarnings("ignore")
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "app"))
sys.path.insert(0, str(_REPO))

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402
import ticker_config as tc  # noqa: E402
import overall_core as oc   # noqa: E402

SEEDS = (7, 11)
YTD = "2026-01-01"
WINDOWS = {"Full OOS": None, "Since 2025": "2025-01-01", "YTD 2026": YTD}
RULES = {   # name -> TickerConfig overrides (fixed_stop 1.0 = signal-exit only)
    "dual50/200 (train pick)": dict(strategy_mode="dual_ma", ma_fast=50, ma_slow=200, ma_window=200),
    "ma200":                   dict(strategy_mode="ma", ma_window=200),
    "ma100":                   dict(strategy_mode="ma", ma_window=100),
    "macd12/26/9":             dict(strategy_mode="macd", macd_fast=12, macd_slow=26, macd_signal=9, ma_window=50),
    "dual10/50 (hold-out best, in-sample)": dict(strategy_mode="dual_ma", ma_fast=10, ma_slow=50, ma_window=50),
}

# Divergence Pure-Regime candidates (scripts' `--divergence` mode).  Thresholds are
# multiples of the signal's own OOS error std (sweep: top-3 by 2021-24 train Sharpe).
_DIV = dict(strategy_mode="divergence", ma_window=50, use_d1_exit=True, d1_errlo_min=0.233)
DIV_RULES = {
    "div U.385/D-.577/V.97 (train pick)": dict(_DIV, u1_errhi_min=0.385, d2_errhi_max=-0.577, v_errlo_min=0.97),
    "div U.385/D-.577/V1.29":             dict(_DIV, u1_errhi_min=0.385, d2_errhi_max=-0.577, v_errlo_min=1.29),
    "div U.192/D-.577/V.97":              dict(_DIV, u1_errhi_min=0.192, d2_errhi_max=-0.577, v_errlo_min=0.97),
}


def cibr_cfg(**kw):
    return replace(tc.CONFIGS["ARTY"], key="CIBR", name="First Trust NASDAQ Cybersecurity ETF",
                   primary_symbol="CIBR", traded_assets=[("CIBR", "px_close")],
                   asset_labels={"px_close": "CIBR · Cybersecurity"}, fixed_stop=1.0,
                   fetch_start="2018-06-28", oos_start="2021-01-01", **kw)


def metrics(eq: pd.Series, start):
    return oc.curve_metrics(eq) if start is None else oc.slice_metrics(eq, start)


def replays(results, tag):
    out = {}
    for pname, prof in oc.RISK_PROFILES.items():
        for seed in SEEDS:
            print(f"  {tag} · {pname} · seed {seed}", flush=True)
            rep = oc.walkforward_gated_replay(
                results, caps=oc.caps_for(pname), mdd_floor=prof["mdd_floor"],
                objective=prof["objective"], seed=seed, version="v2",
                cluster_mix=oc.cluster_mix_for(pname, "v2"),
                adds_only_cluster=oc.cluster_adds_band_for(pname, "v2"),
                sata_cap=oc.sata_cap_for("v2"))
            out[(pname, seed)] = rep
    return out


def summarise(reps):
    tab = {}
    for pname in oc.RISK_PROFILES:
        for w, start in WINDOWS.items():
            ms = [metrics(oc._equity(reps[(pname, s)]["ret"]), start) for s in SEEDS]
            tab[(pname, w)] = {k: float(np.mean([m[k] for m in ms])) for k in ("total_ret", "mdd", "sharpe")}
    return tab


def main():
    print("V2 baseline universe…", flush=True)
    base = oc.run_universe("v2")
    assert "CIBR" not in {r["key"] for r in base}
    base_tab = summarise(replays(base, "baseline"))
    out = dict(asof=str(oc.returns_matrix(base).index[-1])[:10], base={f"{p}|{w}": v for (p, w), v in base_tab.items()},
               rules={})
    oc.ASSET_META["CIBR"] = dict(name="Cybersecurity", kind="core")
    rules = DIV_RULES if "--divergence" in sys.argv else RULES
    for name, kw in rules.items():
        cfg = cibr_cfg(**kw)
        tc.CONFIGS["CIBR"] = cfg
        sl = oc.run_asset(cfg, version="v2")
        r = sl[0]
        ret = pd.Series(r["ret"]); ret.index = pd.to_datetime(ret.index)
        sm = {w: metrics((1 + ret.loc[start:] if start else 1 + ret).cumprod(), None) for w, start in WINDOWS.items()}
        print(f"[{name}] sleeve: " + " | ".join(f"{w} {m['total_ret']*100:+.0f}% mdd {m['mdd']*100:.0f}% sh {m['sharpe']:.2f}" for w, m in sm.items()), flush=True)
        reps = replays(base + sl, name)
        tab = summarise(reps)
        wts = {p: float(np.mean([reps[(p, s)]["weights"]["CIBR"].mean() for s in SEEDS])) for p in oc.RISK_PROFILES}
        wts_ytd = {p: float(np.mean([reps[(p, s)]["weights"]["CIBR"].loc[YTD:].mean() for s in SEEDS])) for p in oc.RISK_PROFILES}
        out["rules"][name] = dict(sleeve={w: m for w, m in sm.items()}, n_trades=r["n_trades"],
                                  port={f"{p}|{w}": v for (p, w), v in tab.items()},
                                  avg_w=wts, avg_w_ytd=wts_ytd)
    Path([a for a in sys.argv[1:] if not a.startswith("--")][0] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "cibr_eval.json").write_text(json.dumps(out, indent=1, default=float))
    print("saved")


if __name__ == "__main__":
    main()
