"""Statistik performa dari catatan (sinyal + hasil). Dipakai untuk live (ledger) dan backtest."""
from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from ..stats import compute_stats, group_stats

CLOSED = {"SL", "TP2", "TP1_BE", "TP1_FULL", "TIMEOUT"}


def session(ts: pd.Timestamp) -> str:
    h = ts.hour
    return "Asia (00-07 UTC)" if h < 8 else "Eropa (08-13 UTC)" if h < 14 else "AS (14-21 UTC)" if h < 22 else "Malam (22-23 UTC)"


def merge(ledger_state) -> List[Dict[str, Any]]:
    return [{**s, **(o or {}), "sig_status": s.get("status")} for s, o in ledger_state]


def performance(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    closed = sorted([r for r in records if r.get("status") in CLOSED and r.get("r") is not None], key=lambda r: r["end_time"])
    for r in closed:
        r["_t"] = pd.Timestamp(r["asof"])
    counts: Dict[str, int] = {}
    for r in records:
        counts[r.get("status", "?")] = counts.get(r.get("status", "?"), 0) + 1
    rs = [float(r["r"]) for r in closed]
    stats = compute_stats(rs, [r["_t"] for r in closed])
    eq, run = [], 0.0
    for r in closed:
        run += float(r["r"])
        eq.append({"t": str(r["end_time"]), "r": round(run, 3)})
    return {
        "stats": stats, "counts": counts, "ambiguous": sum(1 for r in records if r.get("ambiguous")),
        "by_trigger": group_stats(closed, "trigger"), "by_direction": group_stats(closed, "direction"),
        "by_symbol": group_stats(closed, "symbol"), "by_grade": group_stats(closed, "grade"),
        "by_session": group_stats(closed, lambda r: session(r["_t"])),
        "by_hour_wib": group_stats(closed, lambda r: f"{(r['_t'].hour + 7) % 24:02d}"),
        "by_outcome": group_stats(closed, "outcome"), "equity": eq,
        "unfilled": sum(counts.get(k, 0) for k in ("EXPIRED", "CANCELED", "INVALID")),
        "note": "Backtest/forward test bukan bukti edge. Sampel kecil, sinyal berkorelasi, parameter = hipotesis.",
    }
