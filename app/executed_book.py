"""Execution-report artifact — the reverse of the target book.

After the executor rebalances the IBKR paper account it writes this report and
commits it back to the branch, so the cloud Streamlit app can show what actually
happened (the app itself never connects to IBKR). Same transport and signing as
the target book — just flowing laptop/VM → cloud instead of cloud → laptop.

Schema ``executed-book/v1``:

    {
      "schema": "executed-book/v1",
      "generated_at_utc": "…",     # when the rebalance ran
      "as_of": "…",                # the target book's signal bar it executed
      "profile": "Aggressive",
      "mode": "execute" | "dry-run",
      "account": "DU1234567",
      "net_liq": 100000.0,
      "cash": 42000.0,
      "realized_pnl": 127.6,       # account, this session (null = not recorded)
      "trades":    [ {key, symbol, action, qty, price, value, status, filled,
                      avg_fill_price, order_type, limit_price, reason,
                      broker_msg} … ],
      "positions": [ {key, symbol, shares, avg_cost, market_price, market_value,
                      unrealized_pnl, realized_pnl} … ],
      "signature": { "alg": "HMAC-SHA256", "value": "…" }   # optional
    }

``realized_pnl`` (added after v1 shipped) is what a rebalance actually BANKED.
It matters because a partial trim is otherwise invisible here: IBKR leaves the
remaining shares' ``avg_cost`` untouched when part of a long is sold, so the
position's unrealised P&L just scales down with the share count and the gain on
the sold slice vanishes.  It is carried in two places because neither alone is
complete — per position (what that name's trim booked) and per account (the
only figure that can include a name closed out ENTIRELY, since IBKR drops a
zero-size position from the portfolio read).  Both are **nullable**: reports
written before the field existed omit it, and null must never be read as a real
zero.  The figure is per trading SESSION, not since inception; the executor
snapshots it right after its rebalance, so in normal operation it is that
rebalance's own realised result.

Adding the field needs no schema bump — old readers ignore an unknown key, new
readers use ``.get()`` — and archived records signed before it existed still
verify, since each signature covers the payload as it was written.

Signing/verifying reuses ``target_book.sign`` / ``verify_signature`` (they are
schema-agnostic), so one shared secret covers both artifacts.

Each run also lands a dated copy of the report in
``data/overall/executed_archive/<as_of>[_live].json`` (see the archive section
at the bottom of this module) — the live report file only ever holds the LAST
run, and the app's 🕰️ Historical tab needs the earlier ones.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import freshness as fr

SCHEMA = "executed-book/v1"


def opt_float(raw) -> float | None:
    """A nullable numeric field: the value as a float, else None.

    Used for the P&L fields, where None ("the broker did not report this", or
    "this report predates the field") must stay distinguishable from a genuine
    0.0.  Coercing the two together would let an old record claim a rebalance
    banked nothing when in fact nobody ever asked."""
    if raw is None or raw == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return None if val != val else val          # NaN is not a value either


def build_payload(*, as_of: str, profile: str, mode: str, account: str,
                  net_liq: float, cash: float, trades: list[dict],
                  positions: list[dict], generated_at_utc: str | None = None,
                  account_mode: str = "paper",
                  realized_pnl: float | None = None) -> dict:
    """Assemble a v1 execution-report payload (unsigned).

    ``mode`` is execute/dry-run; ``account_mode`` is paper/live.

    ``realized_pnl`` is the ACCOUNT's session realized P&L at the moment the
    report was written (see ``ibkr_common.IBKRBroker.realized_pnl``); each
    position may carry its own ``realized_pnl`` too.  ``None`` throughout means
    "not recorded" — reports written before the field existed simply omit it,
    and that must never read as a real zero."""
    def _trade(t: dict) -> dict:
        qty = float(t.get("qty") or 0.0)
        price = float(t.get("price") or 0.0)
        return {
            "key": t.get("key"), "symbol": t.get("symbol"),
            "action": t.get("action"), "qty": qty, "price": price,
            "value": qty * price,
            "status": t.get("status"), "filled": float(t.get("filled") or 0.0),
            "avg_fill_price": float(t.get("avg_fill_price") or 0.0),
            # what was actually SENT: marketable-limit / moc / market, plus the
            # limit that capped it (0.0 for market and MOC). Reports written
            # before these existed simply omit them — readers use .get().
            "order_type": t.get("order_type") or "",
            "limit_price": float(t.get("limit_price") or 0.0),
            "reason": t.get("reason"),
            # IBKR's own explanation for an order that did not fill (refusal /
            # cancel text). Empty for fills; older reports omit it.
            "broker_msg": t.get("broker_msg") or "",
        }

    def _pos(p: dict) -> dict:
        return {
            "key": p.get("key"), "symbol": p.get("symbol"),
            "shares": float(p.get("shares") or 0.0),
            "avg_cost": float(p.get("avg_cost") or 0.0),
            "market_price": float(p.get("market_price") or 0.0),
            "market_value": float(p.get("market_value") or 0.0),
            "unrealized_pnl": float(p.get("unrealized_pnl") or 0.0),
            # session realized P&L for this name — what a trim booked. Kept
            # nullable: "IBKR didn't report it" is not "it booked nothing".
            "realized_pnl": opt_float(p.get("realized_pnl")),
        }

    return {
        "schema": SCHEMA,
        "generated_at_utc": generated_at_utc or datetime.now(timezone.utc)
                                                        .isoformat(timespec="seconds"),
        "as_of": as_of,
        "profile": profile,
        "mode": mode,
        "account_mode": account_mode,
        "account": account,
        "net_liq": float(net_liq or 0.0),
        "cash": float(cash or 0.0),
        # account-level session realized P&L: the only figure that can see a
        # name closed out entirely (IBKR drops a zero-size position from the
        # portfolio, so its realized P&L is in no per-position row)
        "realized_pnl": opt_float(realized_pnl),
        "trades": [_trade(t) for t in trades],
        "positions": [_pos(p) for p in positions],
    }


# The executor's daily slot: 2:30 PM CT = 3:30 PM ET, plus a grace window for
# the run itself (connect, place, reconcile, commit, push) to land before its
# absence counts as a missed session.
EXEC_SLOT_ET = (15, 30)
EXEC_GRACE_MINUTES = 45


def _session_date(ts: pd.Timestamp) -> pd.Timestamp:
    """The US trading date an instant belongs to (ET, midnight-normalised)."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("America/New_York").tz_localize(None)
    return ts.normalize()


def _prev_session(day: pd.Timestamp) -> pd.Timestamp:
    """The US trading session strictly before *day* (weekends/holidays skipped)."""
    d = pd.Timestamp(day).normalize() - pd.Timedelta(days=1)
    while not fr.is_us_trading_day(d):
        d -= pd.Timedelta(days=1)
    return d


def expected_report_session(today: pd.Timestamp) -> pd.Timestamp:
    """The session whose execution report should be the newest one on disk.

    Today once today's 2:30-PM-CT slot has come and gone (plus grace);
    otherwise the previous trading session — the newest report that can
    possibly exist right now."""
    now = pd.Timestamp(today)
    if now.tzinfo is not None:
        now = now.tz_convert("America/New_York").tz_localize(None)
    day = now.normalize()
    landed_by = day + pd.Timedelta(hours=EXEC_SLOT_ET[0],
                                   minutes=EXEC_SLOT_ET[1] + EXEC_GRACE_MINUTES)
    if fr.is_us_trading_day(day) and now >= landed_by:
        return day
    return _prev_session(day)


def sessions_behind(ran: pd.Timestamp, want: pd.Timestamp,
                    max_back: int = 20) -> int:
    """How many US trading sessions *ran* sits behind *want* (0 if not behind)."""
    ran, want = pd.Timestamp(ran).normalize(), pd.Timestamp(want).normalize()
    n = 0
    while want > ran and n < max_back:
        want = _prev_session(want)
        n += 1
    return n


def validate(payload: dict, today: pd.Timestamp, *,
             max_sessions_behind: int = 0,
             max_gen_age_hours: float | None = None) -> tuple[bool, str]:
    """(ok, reason) — schema check + how many trading SESSIONS old the report is.

    Age is counted in sessions, not hours, because the executor runs once per
    trading day at 2:30 PM CT: a Friday execution is the newest report that
    *can* exist all weekend and must still read fresh when someone looks on
    Monday morning.  A plain hour window could never express that — Fri 2:30 PM
    CT → Mon 2:30 PM CT is 72 h, so the old 48-hour window turned the badge
    yellow every Sunday afternoon of a flawless week, and a wider one would
    have hidden a genuinely missed midweek session instead.

    Counting sessions does both jobs: the report reads fresh across weekends
    and holidays, and goes stale the moment a session's 2:30-PM-CT slot passes
    without producing a newer one.

    ``max_gen_age_hours`` is an optional extra ceiling in wall-clock hours (off
    by default) for a caller that wants one on top of the session count."""
    if payload.get("schema") != SCHEMA:
        return False, f"unexpected schema {payload.get('schema')!r} (want {SCHEMA})"
    gen = payload.get("generated_at_utc")
    if not gen:
        return True, "no timestamp"
    gen_ts = pd.Timestamp(gen)
    if gen_ts.tzinfo is None:
        gen_ts = gen_ts.tz_localize("UTC")
    now = pd.Timestamp(datetime.now(timezone.utc))
    age_h = (now - gen_ts).total_seconds() / 3600.0
    if max_gen_age_hours is not None and age_h > max_gen_age_hours:
        return False, f"report is {age_h/24:.1f} days old (> {max_gen_age_hours/24:.0f}d)"
    want = expected_report_session(today)
    behind = sessions_behind(_session_date(gen_ts), want)
    if behind > max_sessions_behind:
        return False, (f"no execution report for the last {behind} session(s) — "
                       f"newest ran {_session_date(gen_ts).date()}, expected "
                       f"{want.date()}")
    return True, f"executed {gen} UTC ({age_h:.1f}h ago)"


# ════════════════════════════════════════════════════════════════════════════
# P&L PERCENTAGES  (a dollar figure says nothing without the basis it earned on)
# ════════════════════════════════════════════════════════════════════════════
# Both percentages are "return on the cost basis that produced them", so a
# small position's good trade and a big one's mediocre one stop looking alike:
#
#   unrealised %  =  unrealized_pnl / |shares × avg_cost|
#   realised   %  =  realized_pnl   / |shares SOLD this run × avg_cost|
#
# The realised basis leans on IBKR's average-cost accounting: selling part of a
# long leaves the REMAINING shares' ``avg_cost`` untouched, so that same average
# is what the sold slice cost too — the executed report already carries it, and
# the shares sold come from this run's filled SELL trades.  Everything is
# nullable: no basis (a report with no fills, or one predating ``realized_pnl``)
# means "cannot be expressed as a percentage", never 0 %.


def pct_of_basis(pnl: float | None, basis: float | None) -> float | None:
    """*pnl* as a percentage of *basis*, or None when there is no basis.

    A zero/absent basis is not a 0 % return — it is an unanswerable question,
    so it stays None and the UI renders "—"."""
    pnl = opt_float(pnl)
    basis = opt_float(basis)
    if pnl is None or not basis:
        return None
    return pnl / abs(basis) * 100


def sold_qty(trades: list[dict] | None, key: str | None,
             symbol: str | None = None) -> float:
    """Shares of one instrument SOLD (filled) by this run's trades.

    Matched on ``key`` first — the strategy-side identity, stable across the
    BTC→IBIT style mappings — and on ``symbol`` for a row that carries only
    the broker ticker.  Planned/unfilled orders contribute nothing: ``filled``
    is what actually printed."""
    total = 0.0
    for t in trades or []:
        if (t.get("action") or "").upper() != "SELL":
            continue
        t_key, t_sym = t.get("key"), t.get("symbol")
        if key and t_key and t_key != key:
            continue
        if not (key and t_key):                    # fall back to the ticker
            if not (symbol and t_sym and t_sym == symbol):
                continue
        total += float(t.get("filled") or 0.0)
    return total


def position_pnl_pct(position: dict,
                     trades: list[dict] | None = None) -> tuple[float | None,
                                                                float | None]:
    """``(unrealised %, realised %)`` for one execution-report position."""
    shares = float(position.get("shares") or 0.0)
    avg_cost = float(position.get("avg_cost") or 0.0)
    unreal_pct = pct_of_basis(position.get("unrealized_pnl"), shares * avg_cost)
    sold = sold_qty(trades, position.get("key"), position.get("symbol"))
    real_pct = pct_of_basis(opt_float(position.get("realized_pnl")),
                            sold * avg_cost)
    return unreal_pct, real_pct


def book_pnl_pct(payload: dict | None) -> tuple[float | None, float | None]:
    """``(unrealised %, realised %)`` for the whole execution report.

    The unrealised basis is every held position's cost basis.  The realised one
    is what this run's filled SELLs cost, priced at each name's ``avg_cost``;
    a name closed out ENTIRELY has no position row left to read that from, so
    its proceeds stand in — which understates a winner's percentage slightly
    rather than dropping the sale from the basis and overstating it."""
    payload = payload or {}
    positions = payload.get("positions") or []
    trades = payload.get("trades") or []

    cost = sum(abs(float(p.get("shares") or 0.0) * float(p.get("avg_cost") or 0.0))
               for p in positions)
    unreal = sum(float(p.get("unrealized_pnl") or 0.0) for p in positions)

    avg_by_key = {}
    avg_by_sym = {}
    for p in positions:
        avg = float(p.get("avg_cost") or 0.0)
        if avg <= 0:
            continue
        if p.get("key"):
            avg_by_key[p["key"]] = avg
        if p.get("symbol"):
            avg_by_sym[p["symbol"]] = avg
    sold_cost = 0.0
    for t in trades:
        if (t.get("action") or "").upper() != "SELL":
            continue
        filled = float(t.get("filled") or 0.0)
        if not filled:
            continue
        avg = avg_by_key.get(t.get("key")) or avg_by_sym.get(t.get("symbol"))
        if not avg:                       # closed out entirely — proceeds stand in
            avg = float(t.get("avg_fill_price") or 0.0) or float(t.get("price") or 0.0)
        sold_cost += abs(filled * avg)

    per_pos = [opt_float(p.get("realized_pnl")) for p in positions]
    known = [v for v in per_pos if v is not None]
    acct = opt_float(payload.get("realized_pnl"))
    realized = acct if acct is not None else (sum(known) if known else None)
    return pct_of_basis(unreal, cost), pct_of_basis(realized, sold_cost)

# ════════════════════════════════════════════════════════════════════════════
# DATED ARCHIVE  (executed_archive/<as_of>[_live].json)
# ════════════════════════════════════════════════════════════════════════════
# The live report files (``executed_book.json`` / ``executed_book_live.json``)
# only ever hold the LAST run — every rebalance overwrites them, so the record
# of what was traded on earlier days survived only in git history.  The
# executor now also drops a dated copy next to them, keyed by the signal bar it
# executed (the same key the target book's ``book_archive/`` uses), which the
# Executed Book page's **🕰️ Historical** tab browses.
#
# Paper and live runs are kept apart by the same ``_live`` suffix the report
# files use — a paper fill is not a live fill and the two must never merge.
# A re-run for the same signal bar (a late ``--refresh-report``, a manual
# after-hours top-up) replaces that bar's record: last run wins, matching the
# account's end state.
ARCHIVE_DIRNAME = "executed_archive"


def write_atomic(path, text: str) -> None:
    """Write *text* to *path* so a reader (or a crash) never sees half a file.

    Written to a temp file in the same directory, flushed to disk, then renamed
    over the target in one step (``os.replace`` is atomic on Windows and POSIX).
    A failure leaves the previous file untouched and the temp file removed.  The
    execution report is the account's record of what was traded; a power cut
    mid-write must not leave it truncated."""
    import os
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def variant(report_path) -> str:
    """``''`` for the paper report, ``'_live'`` for the live one."""
    return "_live" if Path(report_path).stem.endswith("_live") else ""


def archive_path(report_path, as_of) -> Path:
    """``…/executed_book_live.json`` + as_of → ``…/executed_archive/<as_of>_live.json``."""
    report_path = Path(report_path)
    return (report_path.parent / ARCHIVE_DIRNAME
            / f"{pd.Timestamp(as_of).date()}{variant(report_path)}.json")


def archive_report(payload: dict, report_path, secret: str | None = None) -> Path | None:
    """Persist *payload* as the dated as-of record next to *report_path*.

    Only an **executed** run is archived.  A dry-run is a preview of orders that
    were never sent, and archiving one would overwrite the record of what the
    account actually traded on that bar with a list of PLANNED trades — which is
    exactly what an after-hours dry-run did to the 2026-08-17 record on
    2026-08-18.  The Historical tab is the record of executions; previews do not
    belong in it.

    Signed with *secret* when given (same HMAC as the live report), so archived
    records stay verifiable.  Best-effort: a failure to archive never fails a
    rebalance.  Returns the path written, or None."""
    try:
        import target_book as tb                     # local: keeps this module
        as_of = payload.get("as_of")                 # importable on its own
        if not as_of:
            return None
        if (payload.get("mode") or "").lower() != "execute":
            return None                              # a preview, not a record
        p = archive_path(report_path, as_of)
        write_atomic(p, tb.dumps(payload, secret))
        return p
    except Exception:
        return None


ACCOUNTS_DIRNAME = "accounts"


def account_report_paths(base_dir) -> list[Path]:
    """Per-account LIVE reports under ``<base_dir>/accounts/<ACCT>/``.

    The multi-account executor gives every account its own directory holding an
    ``executed_book_live.json`` and an ``executed_archive/`` — so each account's
    report, dated history and duplicate-run lock are independent, and every
    function in this module that takes a *report_path* works on one unchanged.
    A directory counts once it has either a current report or archived runs.
    Sorted by account id."""
    root = Path(base_dir) / ACCOUNTS_DIRNAME
    if not root.is_dir():
        return []
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        rep = d / "executed_book_live.json"
        arch = d / ARCHIVE_DIRNAME
        if rep.exists() or (arch.is_dir() and any(arch.glob("*_live.json"))):
            out.append(rep)
    return out


def account_id_of(report_path) -> str | None:
    """The account id a per-account report path belongs to, else None."""
    p = Path(report_path)
    return p.parent.name if p.parent.parent.name == ACCOUNTS_DIRNAME else None


def archive_dir(report_path) -> Path:
    return Path(report_path).parent / ARCHIVE_DIRNAME


def archived_records(report_path) -> list[dict]:
    """Every archived run for *report_path*'s account mode, newest first.

    Each entry is ``{as_of, executed_on, generated_at_utc, path, payload}``,
    where ``executed_on`` is the New-York date the run actually happened (the
    executor trades the morning after the signal bar, so it is normally
    ``as_of`` + 1 session).  Unreadable/foreign records are skipped rather than
    breaking the page."""
    d, want = archive_dir(report_path), variant(report_path)
    if not d.is_dir():
        return []
    reset = read_reset(report_path)
    cutoff = (reset or {}).get("cutoff_as_of") or ""
    out: list[dict] = []
    for p in sorted(d.glob("*.json")):
        stem = p.stem
        if ("_live" if stem.endswith("_live") else "") != want:
            continue
        try:
            payload = json.loads(p.read_text())
        except Exception:
            continue
        if payload.get("schema") != SCHEMA:
            continue
        as_of = payload.get("as_of") or stem.replace("_live", "")
        if cutoff and str(pd.Timestamp(as_of).date()) <= cutoff:
            continue                       # a previous account's run — not ours
        out.append({
            "as_of": str(pd.Timestamp(as_of).date()),
            "executed_on": _executed_on(payload) or str(pd.Timestamp(as_of).date()),
            "generated_at_utc": payload.get("generated_at_utc") or "",
            "path": p,
            "payload": payload,
        })
    out.sort(key=lambda r: (r["executed_on"], r["as_of"]), reverse=True)
    return out


def _executed_on(payload: dict) -> str | None:
    """New-York calendar date of the run, from ``generated_at_utc``."""
    gen = payload.get("generated_at_utc")
    if not gen:
        return None
    try:
        ts = pd.Timestamp(gen)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return str(ts.tz_convert("America/New_York").date())
    except Exception:
        return None


# ── reset marker ─────────────────────────────────────────────────────────────
# Resetting the broker account (a fresh paper account, a wiped balance) makes
# every earlier run a record of a DIFFERENT account: same schema, unrelated
# money. Deleting the files is not enough on its own — the reports live on in
# git history, and ``backfill_executed_archive.py`` would happily restore them.
# A marker records the cutoff so the reset survives: readers ignore anything at
# or before it, and the backfill refuses to re-create it.
RESET_MARKER = "_reset"
RESET_SCHEMA = "executed-archive-reset/v1"


def reset_marker_path(report_path) -> Path:
    """``_reset.json`` for paper, ``_reset_live.json`` for live.

    Paper and live share the archive directory, so the marker carries the same
    ``_live`` suffix its records do — resetting a paper account must never
    retire the live account's history."""
    return archive_dir(report_path) / f"{RESET_MARKER}{variant(report_path)}.json"


def read_reset(report_path) -> dict | None:
    """The reset marker for this account mode, or None."""
    try:
        p = reset_marker_path(report_path)
        if not p.exists():
            return None
        payload = json.loads(p.read_text())
    except Exception:
        return None
    return payload if payload.get("schema") == RESET_SCHEMA else None


def write_reset(report_path, cutoff_as_of, reason: str = "account reset") -> Path:
    """Record that runs up to and including *cutoff_as_of* belong to a previous
    account and must never be shown or restored."""
    p = reset_marker_path(report_path)
    write_atomic(p, json.dumps({
        "schema": RESET_SCHEMA,
        "reset_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cutoff_as_of": str(pd.Timestamp(cutoff_as_of).date()),
        "reason": reason,
    }, indent=1))
    return p


def account_nav(records: list[dict], day=None) -> tuple[float, str] | None:
    """(net liquidation, executed-on date) of an IBKR account's run standing on
    *day* (the latest run when None), from :func:`archived_records` output.
    None when no run qualifies or its net liquidation is not positive.  Used to
    size a Collective2 snapshot against the account whose fills C2 mirrors."""
    rec = record_for(records, day) if day is not None else (
        max(records, key=lambda r: (r["executed_on"], r["as_of"])) if records else None)
    if rec is None:
        return None
    try:
        nav = float((rec.get("payload") or {}).get("net_liq") or 0.0)
    except (TypeError, ValueError):
        return None
    return (nav, rec["executed_on"]) if nav > 0 else None


def record_for(records: list[dict], day) -> dict | None:
    """The run executed ON *day*, else the most recent one BEFORE it.

    The executor runs on trading days only, so a date picker over a plain
    calendar lands on weekends, holidays and skipped cycles; on those the book
    that was standing is the last one executed, which is what this returns.
    None when *day* precedes the whole archive.  *records* is
    :func:`archived_records` output (any order)."""
    ts = pd.Timestamp(day)
    if ts is pd.NaT or pd.isna(ts):        # cleared date input / unparsable day
        return None
    key = str(ts.date())
    on_or_before = [r for r in records if r["executed_on"] <= key]
    if not on_or_before:
        return None
    return max(on_or_before, key=lambda r: (r["executed_on"], r["as_of"]))


def completed_run(report_path, as_of) -> dict | None:
    """The archived execution report for *as_of* on this account mode, if any.

    The executor uses it as a duplicate-run lock: an archived record means the
    book was already traded, so a second execute run for the same signal bar is
    refused (``--force-rerun`` overrides).  Dry-runs place no orders and are not
    treated as an execution.  Returns the payload, or None."""
    try:
        reset = read_reset(report_path)
        cutoff = (reset or {}).get("cutoff_as_of") or ""
        if cutoff and str(pd.Timestamp(as_of).date()) <= cutoff:
            return None                    # pre-reset: a different account
        p = archive_path(report_path, as_of)
        if not p.exists():
            return None
        payload = json.loads(p.read_text())
    except Exception:
        return None
    if payload.get("schema") != SCHEMA:
        return None
    if (payload.get("mode") or "").lower() != "execute":
        return None                        # a dry-run traded nothing
    return payload


# ════════════════════════════════════════════════════════════════════════════
# COST-BASIS POSITIONS  (what the account actually holds, marked to a price)
# ════════════════════════════════════════════════════════════════════════════
# The execution report is the ONLY record of what the account really paid: the
# strategy engines know an entry BAR (a daily close), the broker knows the fill.
# ``current_positions`` turns a report into per-instrument rows whose cost basis
# is the broker's ``avg_cost`` and whose mark is whatever price the caller
# supplies — the live spot on the 🔴 Live tab, that bar's official close on the
# 🕰️ Historical one.  Pure and price-source-agnostic so both tabs (and the
# tests) share one P&L definition.

def _opened_date(v) -> str | None:
    """A position's open date as ``YYYY-MM-DD`` from whatever the source
    recorded (ISO string, timestamp, C2's ``/Date(ms)/``), or None."""
    if v is None or v == "":
        return None
    try:
        s = str(v)
        if s.startswith("/Date(") and s.endswith(")/"):
            ms = int(re.match(r"/Date\((-?\d+)", s).group(1))
            return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d")
        ts = pd.Timestamp(v)
        return None if pd.isna(ts) else ts.strftime("%Y-%m-%d")
    except Exception:
        return None


def current_positions(payload: dict | None, prices: dict | None = None) -> dict:
    """Cost-basis positions from an execution report, marked at *prices*.

    *prices* maps instrument key → either a plain number or a mapping with a
    ``price`` (and optional ``dchg`` day-change %) — so a spot-quote dict and a
    ``{key: close}`` dict both work.  A key with no usable mark falls back to
    the ``market_price`` the report itself carried at execution time, flagged
    ``price_src='report'`` so the UI can say the quote is not current; a
    position with neither is ``price_src='none'`` and contributes no P&L.

    Returns ``{rows, cost, value, pnl, pnl_pct, n, n_live, n_stale, realized,
    realized_account, realized_known, total_pnl, as_of, cash, net_liq,
    account_mode, mode}``; ``rows`` are largest-position-first and each carries
    ``key, symbol, shares, avg_cost, cost_basis, price, price_src, dchg,
    market_value, pnl, pnl_pct, realized, opened`` (``opened`` = the date the
    position was opened as ``YYYY-MM-DD`` when the source records one — C2's
    open date, the replay's entry date — else None).

    On realized P&L: ``realized`` sums what the open positions booked this
    session (a trim's gain), ``realized_account`` is the account-level figure
    that ALSO covers names closed out entirely, and ``total_pnl`` adds the
    better of the two to the open P&L — because a trim-and-re-add cycle
    otherwise reports only the smaller open profit and silently drops what was
    already banked.  ``realized_known`` is False for a report written before
    the field existed, so the UI can say "not recorded" rather than "$0".
    """
    payload = payload or {}
    prices = prices or {}

    def _mark(key: str) -> tuple[float, float | None]:
        """(price, day-change %) for *key* from the caller's price map."""
        q = prices.get(key)
        if q is None:
            return 0.0, None
        if isinstance(q, dict):
            try:
                px = float(q.get("price") or 0.0)
            except (TypeError, ValueError):
                px = 0.0
            d = q.get("dchg")
            try:
                d = float(d) if d is not None else None
            except (TypeError, ValueError):
                d = None
            return px, d
        try:
            return float(q), None
        except (TypeError, ValueError):
            return 0.0, None

    rows = []
    for p in payload.get("positions") or []:
        key = p.get("key") or p.get("symbol") or ""
        shares = float(p.get("shares") or 0.0)
        avg_cost = float(p.get("avg_cost") or 0.0)
        if not shares or avg_cost <= 0:
            continue                        # a closed / unpriced line, not a holding
        # a proxy-traded sleeve (BTC via IBIT) holds the ETF, not the
        # signal's underlying — never mark ETF shares at the underlying's price
        sym_ = p.get("symbol") or key
        px, dchg = _mark(key if sym_ == key else sym_)
        src = "live"
        if px <= 0:                          # no live quote — the report's own mark
            px = float(p.get("market_price") or 0.0)
            src = "report" if px > 0 else "none"
        cost_basis = shares * avg_cost
        mv = shares * px if px > 0 else 0.0
        pnl = (mv - cost_basis) if px > 0 else 0.0
        pnl_pct = (pnl / abs(cost_basis) * 100) if (px > 0 and cost_basis) else None
        rows.append(dict(
            key=key, symbol=p.get("symbol") or key, shares=shares,
            avg_cost=avg_cost, cost_basis=cost_basis, price=px, price_src=src,
            dchg=dchg, market_value=mv, pnl=pnl, pnl_pct=pnl_pct,
            realized=opt_float(p.get("realized_pnl")),
            opened=_opened_date(p.get("opened") or p.get("entry_date"))))

    rows.sort(key=lambda r: -abs(r["market_value"] or r["cost_basis"]))
    cost = sum(r["cost_basis"] for r in rows)
    value = sum(r["market_value"] for r in rows if r["price_src"] != "none")
    priced_cost = sum(r["cost_basis"] for r in rows if r["price_src"] != "none")
    pnl = value - priced_cost

    # realized: per-position sums cover trims of names still held; the
    # account figure additionally covers names closed out entirely (which have
    # no row at all).  Prefer the account figure when it exists — it is the
    # superset — and fall back to the per-position sum when it does not.
    per_pos = [r["realized"] for r in rows if r["realized"] is not None]
    acct = opt_float(payload.get("realized_pnl"))
    realized_sum = sum(per_pos) if per_pos else None
    realized = acct if acct is not None else realized_sum
    return dict(
        rows=rows, cost=cost, value=value, pnl=pnl,
        pnl_pct=(pnl / abs(priced_cost) * 100) if priced_cost else None,
        n=len(rows),
        n_live=sum(1 for r in rows if r["price_src"] == "live"),
        n_stale=sum(1 for r in rows if r["price_src"] != "live"),
        realized=realized, realized_account=acct,
        realized_positions=realized_sum,
        realized_known=realized is not None,
        total_pnl=pnl + (realized or 0.0),
        as_of=payload.get("as_of"), cash=float(payload.get("cash") or 0.0),
        net_liq=float(payload.get("net_liq") or 0.0),
        account_mode=(payload.get("account_mode") or "paper"),
        mode=(payload.get("mode") or ""),
        generated_at_utc=payload.get("generated_at_utc") or "")


# ════════════════════════════════════════════════════════════════════════════
# EXITS SINCE THE REPORT  (published books newer than the last execution run)
# ════════════════════════════════════════════════════════════════════════════
# The execution report only changes when the executor pushes one back.  A
# rebalance that ran but never committed its report (a local run with the push
# skipped or failed) leaves the report showing names the account has since
# SOLD — e.g. a book that said CLOSE on bar D, executed on D+1, while the
# report is still D-1's.  ``exited_since_report`` reads the published books
# newer than the report and names the held keys a book already took to zero.

def exited_since_report(payload: dict | None, books: list[dict] | None) -> dict:
    """Held keys that a published book NEWER than *payload* took flat.

    Only books whose rebalance has provably happened count: a book is executed
    in the session after its signal bar, so a book is treated as traded once a
    later book exists (the later one could only be published after that
    session closed).  The newest book is therefore never used — its exit may
    still be pending.  For each held key the LAST such book decides: flat
    there (absent from ``weights`` while listed in ``actions`` with a zero
    target) means sold; weighted there means (still/again) held.  A key a book
    does not mention at all is left alone.

    Returns ``{key: {"as_of": <book as_of>, "decision": <text>}}``."""
    payload = payload or {}
    rep_as_of = str(payload.get("as_of") or "")
    if not rep_as_of:
        return {}
    held = {(p.get("key") or p.get("symbol") or "")
            for p in payload.get("positions") or []
            if float(p.get("shares") or 0.0)}
    held.discard("")
    newer = sorted((b for b in (books or [])
                    if str(b.get("as_of") or "") > rep_as_of),
                   key=lambda b: str(b.get("as_of")))
    traded = newer[:-1]                      # the newest may not have executed
    out: dict = {}
    for book in traded:
        weights = book.get("weights") or {}
        acts = {a.get("key"): a for a in book.get("actions") or []
                if isinstance(a, dict)}
        for key in held:
            if float(weights.get(key) or 0.0) > 0:
                out.pop(key, None)           # (re-)held after this rebalance
                continue
            a = acts.get(key)
            if a is not None and not float(a.get("target") or 0.0):
                out[key] = dict(as_of=str(book.get("as_of")),
                                decision=a.get("decision") or a.get("action") or "")
    return out


def exiting_positions(payload: dict | None, books: list[dict] | None) -> dict:
    """Held keys the LATEST published book that mentions them wants flat.

    These are exits still waiting on (or not yet confirmed by) an execution
    record: the position is still in the account, so the Current Positions
    section keeps showing it — flagged — rather than hiding it because the
    Targetbook no longer holds it.  Returns ``{key: {"as_of", "decision"}}``."""
    payload = payload or {}
    held = {(p.get("key") or p.get("symbol") or "")
            for p in payload.get("positions") or []
            if float(p.get("shares") or 0.0)}
    held.discard("")
    out: dict = {}
    for book in sorted(books or [], key=lambda b: str(b.get("as_of") or "")):
        weights = book.get("weights") or {}
        acts = {a.get("key"): a for a in book.get("actions") or []
                if isinstance(a, dict)}
        for key in held:
            if float(weights.get(key) or 0.0) > 0:
                out.pop(key, None)
                continue
            a = acts.get(key)
            if a is not None and not float(a.get("target") or 0.0):
                out[key] = dict(as_of=str(book.get("as_of")),
                                decision=a.get("decision") or a.get("action") or "")
    return out


def drop_exited(payload: dict | None, exited: dict) -> dict | None:
    """*payload* with the positions named in *exited* removed (a copy)."""
    if not payload or not exited:
        return payload
    return dict(payload, positions=[
        p for p in payload.get("positions") or []
        if (p.get("key") or p.get("symbol")) not in exited])


# ════════════════════════════════════════════════════════════════════════════
# COLLECTIVE2 MODEL ACCOUNT  (data/overall/c2_positions.json)
# ════════════════════════════════════════════════════════════════════════════
# The C2 publish workflow (scripts/publish_c2.py --snapshot) records what the
# C2 model account holds after each book it mirrors: shares and C2's average
# fill.  It runs entirely in GitHub Actions, so unlike the IBKR report it never
# depends on a local executor pushing back.  ``from_c2_snapshot`` reshapes it
# into an execution-report-like payload so ``current_positions`` (one P&L
# definition) reads it unchanged.

C2_SNAPSHOT_SCHEMA = "c2-positions/v1"


def from_c2_snapshot(snap: dict | None) -> dict | None:
    """A ``c2-positions/v1`` snapshot as a ``current_positions`` payload, or
    None when it is missing/foreign.  C2 reports no cash figure, so ``cash``
    is left unset; ``net_liq`` is the model-account value when C2 gave one."""
    if not snap or snap.get("schema") != C2_SNAPSHOT_SCHEMA:
        return None
    return {
        "schema": C2_SNAPSHOT_SCHEMA,
        "as_of": snap.get("book_as_of"),
        "generated_at_utc": snap.get("fetched_at_utc") or "",
        "account_mode": "c2", "mode": "execute",
        "account": str(snap.get("strategy_id") or ""),
        "net_liq": snap.get("model_account_value") or 0.0,
        "positions": [dict(p, market_price=0.0)
                      for p in snap.get("positions") or []],
    }


def _ny_day(ts) -> str | None:
    """A C2 timestamp (UTC, ``…Z``) → its New-York calendar date ``YYYY-MM-DD``."""
    if not ts:
        return None
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return str(t.tz_convert("America/New_York").date())


def c2_fills(snap: dict | None, upto=None) -> list[dict]:
    """The C2 fills a ``c2-positions/v1`` snapshot implies, newest first.

    C2 reports no order list, only what the model account holds and the trades
    it has closed, so each is read back as fills: an open position is a BUY at
    its average cost on the day it opened; a closed trade is a BUY at its entry
    price and a SELL at its exit price (carrying the trade's net P&L). Shorts
    flip the two sides. Later adds to an open position fold into its average
    cost and do not appear separately. *upto* (a date) drops later fills.

    Rows: ``{date, ts, action, key, symbol, qty, price, pnl, commission}``."""
    if not snap or snap.get("schema") != C2_SNAPSHOT_SCHEMA:
        return []
    rows = []

    def _row(ts, action, p, qty, px, pnl=None, comm=None):
        day = _ny_day(ts)
        if day and qty and px:
            rows.append(dict(date=day, ts=str(ts), action=action,
                             key=p.get("key"), symbol=p.get("symbol"),
                             qty=float(qty), price=float(px), pnl=pnl,
                             commission=comm))

    for p in snap.get("positions") or []:
        short = float(p.get("shares") or 0.0) < 0
        _row(p.get("opened"), "SELL" if short else "BUY", p,
             abs(float(p.get("shares") or 0.0)), p.get("avg_cost"))
    for t in snap.get("closed_trades") or []:
        short = str(t.get("side") or "long").lower() == "short"
        q = abs(float(t.get("quantity") or 0.0))
        _row(t.get("opened"), "SELL" if short else "BUY", t, q, t.get("entry_px"))
        _row(t.get("closed"), "BUY" if short else "SELL", t, q, t.get("exit_px"),
             pnl=t.get("pnl"), comm=t.get("commission"))
    if upto is not None:
        cut = str(pd.Timestamp(upto).date())
        rows = [r for r in rows if r["date"] <= cut]
    rows.sort(key=lambda r: (r["date"], r["action"] == "SELL", r["qty"] * r["price"]),
              reverse=True)
    return rows
