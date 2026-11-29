"""Gerbang anti-noise: dedup zona, cooldown setelah SL, batas sinyal aktif/harian, satu sinyal aktif per koin."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

FINAL = {"TP2", "TP1_BE", "TP1_FULL", "SL", "TIMEOUT", "EXPIRED", "CANCELED", "INVALID"}


def zone_key(sig: Dict[str, Any]) -> str:
    return f"{sig['symbol']}|{sig['direction']}|{round(math.log(sig['entry']) / 0.004)}"


def is_active(out: Optional[Dict[str, Any]], now: pd.Timestamp) -> bool:
    if not out or out.get("status") not in FINAL:
        return True
    end = out.get("end_time")
    return bool(end) and now < pd.Timestamp(end)


def apply_gate(cands: List[Dict[str, Any]], state: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]],
               cfg: Dict[str, Any], now: pd.Timestamp) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    g = cfg["gate"]
    ok: List[Dict[str, Any]] = []
    bad: List[Dict[str, Any]] = []
    active = [(s, o) for s, o in state if is_active(o, now)]
    active_syms = {s["symbol"] for s, _ in active}
    today = now.floor("D")
    n_today = sum(1 for s, _ in state if pd.Timestamp(s["asof"]) >= today)
    seen_ids = {s["id"] for s, _ in state}
    for c in sorted(cands, key=lambda s: (-s["score"], -s["blended_rr"])):
        why = None
        if c["id"] in seen_ids:
            why = "sudah tercatat"
        elif c["symbol"] in active_syms or any(o["symbol"] == c["symbol"] for o in ok):
            why = "sudah ada sinyal aktif untuk koin ini"
        else:
            zk = zone_key(c)
            for s, o in state:
                age = (now - pd.Timestamp(s["asof"])).total_seconds() / 3600
                if zone_key(s) == zk and 0 <= age < g["zone_cooldown_hours"]:
                    why = "zona yang sama baru saja disinyalkan (dedup)"
                    break
                if s["symbol"] == c["symbol"] and s["direction"] == c["direction"] and o and o.get("outcome") == "SL":
                    end = pd.Timestamp(o["end_time"])
                    if end <= now and (now - end).total_seconds() / 3600 < g["sl_cooldown_hours"]:
                        why = "cooldown setelah SL"
                        break
        if why is None and len(active) + len(ok) >= g["max_active"]:
            why = f"batas {g['max_active']} sinyal aktif tercapai"
        if why is None and n_today + len(ok) >= g["max_per_day"]:
            why = f"batas {g['max_per_day']} sinyal per hari tercapai"
        (bad if why else ok).append({**c, "gate_reason": why} if why else c)
    return ok, bad
