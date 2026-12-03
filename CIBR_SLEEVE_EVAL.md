# Adding a CIBR (cybersecurity ETF) sleeve to the Overall strategy — evaluation

*Reproduce: `python scripts/eval_cibr_sleeve.py [out.json]` · data through **2026-12-02** · analysis only — no config, universe, book or changelog entry was changed (CIBR is registered at runtime inside the script).*

**Question.** Would a CIBR (First Trust NASDAQ Cybersecurity) sleeve improve the Overall back-test over the full out-of-sample window and calendar-YTD 2026?

**Verdict: no — not on the evidence here.** It is a weak stand-alone sleeve and it lowers full-window return and Sharpe in every profile. YTD results are mixed and only marginally positive in Growth.

## Method
* **Sleeve rule** chosen on a **train window (2021–2024)** by Sharpe across the repo's trend families (MA 20/50/100/200, dual-MA, MACD, MA+vol; signal-exit only and 8 % stop), then judged on the 2025+ hold-out, so YTD was not used for selection. Train pick: **dual-MA 50/200** (the REMX-style golden cross). Four other rules are shown as sensitivity; `dual10/50` was best on the hold-out, so it is in-sample there and flattering.
* **Portfolio:** the repo's real V2 `walkforward_gated_replay` (adds-only band, 30 % cluster cap, SATA cap, quarterly walk-forward anchors, fixed crypto split), all three risk profiles, two optimiser seeds averaged, baseline universe vs baseline + CIBR (kind `core`, own cluster). No transaction costs, like the other published replays.

## The sleeve on its own (V2 engine)
| Rule | Trades | Full OOS 2021→ | Since 2025 | YTD 2026 |
|---|---:|---|---|---|
| dual50/200 (train pick) | 2 | +109 % / −24 % / Sh 0.73 | +29 % / −20 % / 0.66 | +16 % / −17 % / 0.75 |
| ma200 | 16 | +65 % / −31 % / 0.53 | +28 % / −22 % / 0.66 | +35 % / −17 % / 1.31 |
| ma100 | 41 | +49 % / −30 % / 0.46 | +39 % / −17 % / 0.88 | +33 % / −17 % / 1.30 |
| macd12/26/9 | 56 | +33 % / −27 % / 0.37 | +24 % / −20 % / 0.69 | +16 % / −20 % / 0.82 |
| dual10/50 (hold-out best) | 20 | +51 % / −25 % / 0.47 | +51 % / −17 % / 1.10 | +37 % / −17 % / 1.40 |

The best train rule rests on **two trades**. Nothing here approaches the existing book's sleeves (SOXX/ARTY/GRID), and it is highly correlated with them (tech beta), so it mostly dilutes.

## Portfolio impact — Δ vs baseline (train-pick rule, dual50/200)
| Profile | Window | Baseline (ret / MDD / Sharpe) | Δ return | Δ MDD | Δ Sharpe |
|---|---|---|---:|---:|---:|
| Balanced | Full OOS | +994 % / −16.4 % / 1.80 | **−177 pp** | +2.6 pt | **−0.13** |
| Balanced | YTD 2026 | +78 % / −10.3 % / 2.12 | −5.5 pp | −0.4 pt | −0.23 |
| Growth | Full OOS | +1370 % / −20.1 % / 1.71 | −105 pp | −1.4 pt | −0.04 |
| Growth | YTD 2026 | +89 % / −17.6 % / 1.84 | +5.6 pp | +0.5 pt | +0.01 |
| Aggressive | Full OOS | +1580 % / −24.7 % / 1.61 | −185 pp | +0.4 pt | −0.05 |
| Aggressive | YTD 2026 | +116 % / −19.6 % / 1.88 | −16.3 pp | +1.6 pt | −0.12 |

(Δ MDD: positive = shallower drawdown.)

**Across all five rules:** Full-OOS return is lower in **15 of 15** profile×rule cells and Sharpe is lower in 13 of 15 (one tie-ish, one +0.01). YTD return is up only in **Growth** (+4.9 to +9.1 pp; Sharpe +0.01 to +0.15) and down in Aggressive for every rule; Balanced is mixed (−9.5 to +1.6 pp) with Sharpe down for all rules. The optimiser gives CIBR ~7–13 % average weight (up to ~15 % in 2026), displacing better sleeves.

## Caveats
* Two optimiser seeds and one walk-forward path: differences of a few pp are inside replay noise; the full-window shortfalls (−100 to −250 pp) are not.
* `dual10/50` is chosen on the hold-out, so its small YTD gains should not be read as evidence.
* CIBR's 2026-12-03 intraday bar (+9 %) is excluded; data end 2026-12-02.
* Only trend-family signals were tried. A divergence-style (ARTY/GDX) signal was not tuned for CIBR.

## If you still want it
Cleanest candidate is **ma200** (16 trades, Growth YTD +9 pp / Sharpe +0.15, other cells ≈ flat or slightly negative). Adding it would need a `CONFIGS["CIBR"]` entry, `ASSET_META`/`PARENT_KEYS`/`UNIVERSE_CHANGES`, an IBKR symbol mapping, tests, and a changelog entry (CLAUDE.md) — and it would constitute a universe change, which this evaluation does not support.
