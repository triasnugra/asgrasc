"""Skor transparan + veto. Harga tetap pemimpin; indikator/likuiditas hanya penambah kecil."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from ..data.indicators import bear_engulf, bull_engulf, divergence, obv, pin_bar, pivots, rsi
from .bias import ema_flip
from .structure import Level, Range
from .triggers import T1, T2, T3, Cand


def parse_blackouts(items: List[str]) -> List[tuple]:
    out = []
    for it in items or []:
        a, b = str(it).split("/")
        out.append((pd.Timestamp(a), pd.Timestamp(b)))
    return out


def score_cand(c: Cand, plan: Dict[str, Any], frames: Dict[str, pd.DataFrame], a1: float, rng: Optional[Range],
               levels: List[Level], own: Dict[str, Any], btc: Optional[Dict[str, Any]], is_btc: bool,
               cfg: Dict[str, Any], now: pd.Timestamp) -> Dict[str, Any]:
    sc, tc = cfg["scoring"], cfg["triggers"]
    h1, m15 = frames["1h"], frames["15m"]
    long = c.direction == "LONG"
    items: List[Dict[str, Any]] = []
    vetoes: List[str] = []
    warns: List[str] = list(plan.get("notes", []))

    def add(label, pts, note=""):
        items.append({"label": label, "pts": pts, "note": note})

    add("Trigger " + c.trigger, sc["trigger_base"], c.detail)
    confirms = 0
    if c.level_obj is not None:
        d = c.level_obj.decay(sc)
        add("Umur level", d, f"{c.level_obj.bounces} pantulan sebelumnya")
    near_edge = bool(c.level_obj and c.level_obj.kind in ("range_high", "range_low")) or \
        (rng is not None and rng.position(c.entry) in ("demand_edge", "supply_edge"))
    if near_edge:
        add("Di tepi range", sc["at_edge"])
    htf = bool(c.level_obj and c.level_obj.htf) or any(L.htf and abs(L.price - c.entry) <= 0.4 * a1 for L in levels)
    if htf:
        add("Konfluensi level HTF", sc["htf_confluence"])
    # bias
    own_dir = own["direction"]
    btc_dir = btc["direction"] if (btc and not is_btc) else "NEUTRAL"
    opposed = lambda b: b != "NEUTRAL" and b != c.direction
    counter = opposed(own_dir) or opposed(btc_dir)
    aligned = own_dir == c.direction and not opposed(btc_dir)
    if counter:
        add("Melawan bias", sc["bias_counter"], f"bias {own_dir}" + (f", BTC {btc_dir}" if btc_dir != "NEUTRAL" else ""))
    elif aligned:
        add("Searah bias", sc["bias_aligned"], f"bias {own_dir}")
    # konfirmasi (bobot kecil)
    vr = c.feats.get("vol_ratio", 0.0)
    if c.trigger == T2 or vr >= tc["stop_run"]["vol_spike"]:
        add("Volume", sc["volume_spike"], f"{vr:.1f}x rata-rata"); confirms += 1
    if c.feats.get("three_tap"):
        add("Three-tap sebelum sweep", sc["three_tap"]); confirms += 1
    pools = [L for L in levels if L.kind in ("pool_high", "pool_low") and abs(L.price - c.level) <= 0.3 * a1]
    if c.trigger == T1 and (pools or (c.level_obj and c.level_obj.kind.startswith("pool"))):
        add("Likuiditas (equal highs/lows) tersapu [proksi]", sc["pool_swept"]); confirms += 1
    rs, ob = rsi(h1["close"]), obv(h1)
    hi, lo = pivots(h1.tail(120).reset_index(drop=True), 2, 2)
    seg_r, seg_o, seg_c = rs.tail(120).reset_index(drop=True), ob.tail(120).reset_index(drop=True), h1["close"].tail(120).reset_index(drop=True)
    kind = "bull" if long else "bear"
    pv = lo if long else hi
    if divergence(seg_c, seg_r, pv, kind) or divergence(seg_c, seg_o, pv, kind):
        add("Divergensi RSI/OBV", sc["divergence"]); confirms += 1
    if ema_flip(h1, c.direction):
        add("EMA flip", sc["ema_flip"]); confirms += 1
    pat = (bull_engulf(m15) or pin_bar(m15, True)) if long else (bear_engulf(m15) or pin_bar(m15, False))
    if pat:
        add("Pola candle", sc["candle"]); confirms += 1
    total = round(sum(i["pts"] for i in items), 2)
    # ---- veto ----
    if rng is not None and c.trigger != T2 and rng.position(c.entry) == "mid":
        vetoes.append("Entry di tengah range (no-man's land)")
    if counter and not (plan["blended_rr"] >= sc["counter_min_rr"] and confirms >= 2):
        vetoes.append("Melawan bias tanpa RR >= %.1f dan >= 2 konfirmasi" % sc["counter_min_rr"])
    vol = h1["volume"]
    if len(vol) > 80 and vol.tail(4).mean() < cfg["filters"]["low_volume_ratio"] * vol.tail(72).median():
        vetoes.append("Volume rendah (candle H1 terbaru jauh di bawah median)")
    for a, b in parse_blackouts(cfg["filters"].get("event_blackouts", [])):
        if a <= now <= b:
            vetoes.append("Jendela no-trade (event)")
    threshold = sc["min_score"]
    if now.weekday() >= 5:
        threshold += sc["weekend_extra"]
        warns.append("Akhir pekan (likuiditas tipis): ambang skor dinaikkan")
    grade = "A" if total >= sc["grade_a"] else "B" if total >= threshold else "C"
    return {"score": total, "items": items, "vetoes": vetoes, "warnings": warns, "grade": grade, "threshold": threshold,
            "counter": counter, "confirms": confirms}
