"""Rencana trade: SL struktural + buffer ATR, target struktural, RR gabungan, biaya fee dalam R, leverage aman."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from .structure import Level
from .triggers import Cand


def build_plan(c: Cand, a1: float, levels: List[Level], cfg: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
    rc = cfg["risk"]
    sg = 1 if c.direction == "LONG" else -1
    entry = c.entry
    sl = c.sl_ref - sg * rc["sl_buffer_atr"] * a1
    notes: List[str] = []
    stop_pct = abs(entry - sl) / entry * 100
    if (sg == 1 and sl >= entry) or (sg == -1 and sl <= entry):
        return None, "SL berada di sisi yang salah"
    if stop_pct < rc["min_stop_pct"]:
        sl = entry - sg * entry * rc["min_stop_pct"] / 100
        stop_pct = rc["min_stop_pct"]
        notes.append(f"SL diperlebar ke minimum {rc['min_stop_pct']}% agar fee tidak memakan edge")
    if stop_pct > rc["max_stop_pct"]:
        return None, f"SL {stop_pct:.2f}% > batas {rc['max_stop_pct']}% (dibuang, bukan dilebarkan)"
    dist = abs(entry - sl)
    fee_r = rc["fee_pct_roundtrip"] / stop_pct
    if fee_r > rc["max_fee_r"]:
        return None, f"fee {fee_r:.2f}R > batas {rc['max_fee_r']}R"
    cands = sorted({round(L.price, 10): L for L in levels if (L.price - entry) * sg > 0.002 * entry}.values(),
                   key=lambda L: abs(L.price - entry))
    def first(min_r: float, beyond: float = entry):
        for L in cands:
            r = (L.price - entry) * sg / dist
            if r >= min_r and (L.price - beyond) * sg > 0.002 * entry:
                return L, r
        return None, 0.0
    t1, r1 = first(rc["tp1_min_r"])
    if not t1:
        return None, "tidak ada target struktural dengan R >= %.1f" % rc["tp1_min_r"]
    t2, r2 = first(rc["tp2_min_r"], beyond=t1.price)
    f = rc["tp1_close_pct"] / 100
    if not t2:
        t2, r2, f = t1, r1, 1.0
    blended = f * r1 + (1 - f) * r2
    if blended < rc["min_rr"]:
        return None, f"RR gabungan {blended:.2f} < {rc['min_rr']}"
    lev = max(1, min(int(rc["max_leverage"]), int(100 / (2 * stop_pct + 0.5))))
    return {
        "entry": entry, "zone": list(c.zone), "stop": sl, "stop_pct": round(stop_pct, 3),
        "tp1": t1.price, "tp1_src": t1.name, "tp2": t2.price, "tp2_src": t2.name,
        "rr1": round(r1, 2), "rr2": round(r2, 2), "blended_rr": round(blended, 2), "tp1_close_pct": round(f * 100, 1),
        "be_stop": entry + sg * entry * rc["be_offset_pct"] / 100, "fee_r": round(fee_r, 3),
        "leverage": lev, "liq_dist_pct": round(100 / lev - 0.5, 2), "notes": notes,
    }, ""


def position_size(equity: float, risk_pct: float, entry: float, stop: float) -> Dict[str, float]:
    """Ukuran posisi berbasis risiko: notional = risiko$ / jarak stop%. Leverage tersirat = notional / equity."""
    risk_usd = equity * risk_pct / 100
    stop_frac = abs(entry - stop) / entry
    notional = risk_usd / stop_frac
    return {"risk_usd": risk_usd, "notional": notional, "qty": notional / entry, "implied_leverage": notional / equity}
