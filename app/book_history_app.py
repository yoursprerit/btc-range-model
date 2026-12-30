"""The Target Book page's **History** tab — a read-only look back at the books
that were actually published, one per signal day, from
``data/overall/book_archive/`` (see ``target_book.archive_book``).

The archive holds the LIVE book; an intraday re-publish for the same ``as_of``
replaced that day's record, so each date shows the last version published.

Named ``*_app.py`` so the P&L snapshot's code fingerprint ignores it: nothing
here feeds the engine.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import freshness as fr
import ibkr_symbols as sym
import overall_core as ov
import target_book as tb

_REPO_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = _REPO_ROOT / "data" / "overall" / tb.ARCHIVE_DIRNAME

_DATE_KEY = "tbh_date"


# ── data helpers (UI-free, unit-tested) ──────────────────────────────────────
def allocation(book: dict) -> dict[str, float]:
    """The whole book by traded instrument, cash included: ``{symbol: weight}``."""
    out: dict[str, float] = {}
    for k, v in (book.get("weights") or {}).items():
        if float(v) > 1e-9:
            s = sym.trade_symbol(k) or k
            out[s] = out.get(s, 0.0) + float(v)
    cash = float(book.get("cash_weight") or 0.0)
    if cash > 1e-9:
        out["CASH"] = cash
    return out


def allocation_changes(book: dict, prev: dict) -> list[dict]:
    """Instruments whose weight differs from the previous book's, biggest first."""
    now, was = allocation(book), allocation(prev)
    rows = [dict(symbol=s, before=was.get(s, 0.0), after=now.get(s, 0.0),
                 change=now.get(s, 0.0) - was.get(s, 0.0))
            for s in set(now) | set(was)]
    rows = [r for r in rows if abs(r["change"]) >= 0.0005]   # shows as ≥0.1 pt
    return sorted(rows, key=lambda r: (-abs(r["change"]), r["symbol"]))


def history_frame(books: list[dict]) -> pd.DataFrame:
    """One row per book (newest first), one column per instrument (+ CASH)."""
    if not books:
        return pd.DataFrame()
    df = pd.DataFrame([allocation(b) for b in books],
                      index=[b["as_of"] for b in books]).fillna(0.0)
    order = sorted(df.columns, key=lambda c: (c == "CASH", c == "SATA",
                                              -df[c].mean(), c))
    return df[order].iloc[::-1]


def traded_day(book: dict) -> bool | None:
    """Was the book published on a US trading day (CT)?  The executor only
    trades on those.  None when the publish time is missing."""
    gen = book.get("generated_at_utc")
    if not gen:
        return None
    ts = pd.Timestamp(gen)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return fr.is_us_trading_day(ts.tz_convert("America/Chicago").date())


# ── rendering ────────────────────────────────────────────────────────────────
def _colors(symbols) -> dict[str, str]:
    """One fixed colour per instrument across the donut and the timeline;
    the idle bucket (SATA, cash) stays grey."""
    palette = px.colors.qualitative.Dark24
    names = sorted(set(symbols) - {"SATA", "CASH"})
    out = {s: palette[i % len(palette)] for i, s in enumerate(names)}
    out.update(SATA="#94a3b8", CASH="#e2e8f0")
    return out

@st.cache_data(ttl=900, show_spinner=False, max_entries=2)
def _load_books(bucket: str) -> tuple[list[dict], dict]:
    return ov.load_published_books(ARCHIVE_DIR), ov.load_book_version_map()


def _step(dates: list[str], by: int) -> None:
    i = dates.index(st.session_state[_DATE_KEY]) + by
    st.session_state[_DATE_KEY] = dates[min(max(i, 0), len(dates) - 1)]


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _render_day(book: dict, prev: dict | None, versions: dict,
                secret: str | None, colors: dict[str, str]) -> None:
    as_of = book["as_of"]
    ver = (book.get("strategy_version")
           or (versions.get(as_of) or {}).get("strategy_version"))
    aud = book.get("signal_audit")

    st.markdown(f"#### 🕒 Published {fr.fmt_ct(book.get('generated_at_utc'))}")
    bits = [f"profile **{book.get('profile', '—')}**",
            f"logic **{str(ver).upper() if ver else 'unstamped'}**"]
    if not aud:
        bits.append("🕵️ audit not stamped")
    else:
        bits.append("🕵️ audit passed" if aud.get("passed") else "🚨 audit FAILED")
    if not book.get("signature"):
        bits.append("🔓 unsigned")
    elif not secret:
        bits.append("🔒 signed (no key to verify)")
    else:
        ok, _ = tb.verify_signature(book, secret)
        bits.append("✅ signature verified" if ok else "⛔ signature MISMATCH")
    st.markdown(" · ".join(bits))
    if traded_day(book) is False:
        st.caption("_Published on a weekend or market holiday — the executor "
                   "did not trade this book._")

    alloc = allocation(book)
    sata, cash = alloc.get("SATA", 0.0), alloc.get("CASH", 0.0)
    risk = {k: float(v) for k, v in (book.get("weights") or {}).items()
            if k != "SATA" and float(v) > 1e-9}
    m = st.columns(4)
    m[0].metric("Risk assets", _pct(sum(risk.values())))
    m[1].metric("SATA", _pct(sata))
    m[2].metric("Cash", _pct(cash))
    m[3].metric("Positions", len(risk))
    if book.get("excluded"):
        st.info(f"Excluded from this publish: **{', '.join(book['excluded'])}**")

    left, right = st.columns([3, 2])
    with left:
        prices = book.get("exec_price") or {}
        rows = []
        for k, w in sorted((book.get("weights") or {}).items(),
                           key=lambda kv: -float(kv[1])):
            if float(w) <= 1e-9:
                continue
            px = prices.get(k)
            rows.append({"Signal": k, "IBKR": sym.trade_symbol(k) or k,
                         "Weight": _pct(float(w)),
                         "Publish price": f"${px:,.2f}" if px else "—"})
        if rows:
            st.markdown("**Positions**")
            st.dataframe(pd.DataFrame(rows), hide_index=True,
                         use_container_width=True)
        else:
            st.info("This book was **fully in cash**.")

        if prev is not None:
            st.markdown(f"**Changes vs the {prev['as_of']} book**")
            changes = allocation_changes(book, prev)
            if changes:
                st.dataframe(pd.DataFrame(
                    [{"IBKR": r["symbol"], "Before": _pct(r["before"]),
                      "After": _pct(r["after"]),
                      "Change": f"{r['change'] * 100:+.1f} pt"} for r in changes]),
                    hide_index=True, use_container_width=True)
            else:
                st.caption("No change in weights.")
    with right:
        if alloc:
            labels = sorted(alloc, key=lambda s: -alloc[s])
            fig = go.Figure(go.Pie(labels=labels,
                                   values=[alloc[s] * 100 for s in labels],
                                   hole=0.55, sort=False,
                                   textinfo="label+percent",
                                   marker=dict(colors=[colors[s] for s in labels])))
            fig.update_layout(height=340, margin=dict(t=10, b=10, l=10, r=10),
                              showlegend=False)
            st.plotly_chart(fig, use_container_width=True, key="tbh_donut")

    actions = book.get("actions") or []
    if actions:
        with st.expander("Per-asset actions"):
            st.dataframe(pd.DataFrame(
                [{"Signal": a.get("key"), "Action": a.get("action"),
                  "Decision": a.get("decision"),
                  "Target": _pct(a.get("target") or 0),
                  "Held": "yes" if a.get("in_pos") else "—"} for a in actions]),
                hide_index=True, use_container_width=True)

    # the archived file's own bytes, so its signature still verifies
    path = tb.archive_path(ARCHIVE_DIR.parent / "target_book_live.json", as_of)
    text = path.read_text() if path.exists() else json.dumps(book, indent=1)
    with st.expander("Raw JSON (as published)"):
        st.code(text, language="json")
    st.download_button("⬇️ Download this book", data=text,
                       file_name=f"target_book_{as_of}.json",
                       mime="application/json", key="tbh_download")


def render(bucket: str, secret: str | None) -> None:
    books, versions = _load_books(bucket)
    if not books:
        st.info("No archived books yet — each publish adds one to "
                "`data/overall/book_archive/`.")
        return
    by_date = {b["as_of"]: b for b in books}
    dates = list(by_date)                                    # oldest → newest
    if st.session_state.get(_DATE_KEY) not in by_date:
        st.session_state[_DATE_KEY] = dates[-1]

    st.caption(f"**{len(dates)}** published books, **{dates[0]}** → "
               f"**{dates[-1]}**, one per signal day (the live book; the last "
               "publish of a day wins). Read-only.")
    c = st.columns([1, 3, 1], vertical_alignment="bottom")
    cur = dates.index(st.session_state[_DATE_KEY])
    c[0].button("◀ Older", on_click=_step, args=(dates, -1), disabled=cur == 0,
                use_container_width=True, key="tbh_older")
    c[1].selectbox(
        "As-of date (signal bar) · publish time", dates[::-1], key=_DATE_KEY,
        format_func=lambda d: f"{d}  ·  published "
                              f"{fr.fmt_ct(by_date[d].get('generated_at_utc'))}")
    c[2].button("Newer ▶", on_click=_step, args=(dates, 1),
                disabled=cur == len(dates) - 1, use_container_width=True,
                key="tbh_newer")

    df = history_frame(books)
    colors = _colors(df.columns)
    i = dates.index(st.session_state[_DATE_KEY])
    _render_day(by_date[dates[i]], by_date[dates[i - 1]] if i else None,
                versions, secret, colors)

    st.markdown("#### Allocation over time")
    fig = go.Figure([go.Bar(x=pd.to_datetime(df.index), y=df[col] * 100, name=col,
                            marker_color=colors[col])
                     for col in df.columns])
    fig.update_layout(barmode="stack", bargap=0, height=460,
                      yaxis_title="Weight %", margin=dict(t=10, b=10, l=10, r=10))
    fig.add_vline(x=pd.Timestamp(dates[i]), line_dash="dot", line_color="#dc2626")
    st.plotly_chart(fig, use_container_width=True, key="tbh_timeline")
    with st.expander("All books as a table (weight %)"):
        table = (df * 100).round(1)
        table.index.name = "As-of"
        table.insert(0, "Published (CT)",
                     [fr.fmt_ct(by_date[d].get("generated_at_utc"))
                      for d in table.index])
        st.dataframe(table, use_container_width=True)
        st.download_button("⬇️ CSV", data=table.to_csv(),
                           file_name="target_book_history.csv", mime="text/csv",
                           key="tbh_csv")
