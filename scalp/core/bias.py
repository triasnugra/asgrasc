"""Bias multi-timeframe: struktur H4 (HH/HL vs LH/LL), posisi harga vs EMA H1, dan kotak (range) H4.
BTC dipakai sebagai filter altcoin ('di atas red box -> bias long scalp altcoin')."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from ..data.indicators import ema, pivots
from .structure import detect_range


def market_bias(frames: Dict[str, pd.DataFrame], cfg: Dict[str, Any]) -> Dict[str, Any]:
    h1, h4 = frames["1h"], frames["4h"]
    price = float(h1["close"].iloc[-1])
    score, notes = 0, []
    hi, lo = pivots(h4.tail(120), 2, 2)
    if len(hi) >= 2 and len(lo) >= 2:
        if hi[-1][1] > hi[-2][1] and lo[-1][1] > lo[-2][1]:
            score += 1; notes.append("Struktur H4: HH + HL")
        elif hi[-1][1] < hi[-2][1] and lo[-1][1] < lo[-2][1]:
            score -= 1; notes.append("Struktur H4: LH + LL")
        else:
            notes.append("Struktur H4: campuran")
    e26, e100 = ema(h1["close"], 26).iloc[-1], ema(h1["close"], 100).iloc[-1]
    score += 1 if price > e100 else -1
    score += 1 if e26 > e100 else -1
    notes.append(f"Harga {'di atas' if price > e100 else 'di bawah'} EMA100 H1; EMA26 {'>' if e26 > e100 else '<'} EMA100")
    box = detect_range(h4, cfg["range"], "4h")
    key, key_name, regime = float(e100), "EMA100 H1", "trend"
    if box:
        regime = "range"
        key, key_name = box.mid, "EQ kotak H4"
        if price > box.high:
            score += 1; regime = "breakout_up"; notes.append("Harga di atas kotak H4")
        elif price < box.low:
            score -= 1; regime = "breakout_down"; notes.append("Harga di bawah kotak H4")
        else:
            notes.append("Harga di dalam kotak H4")
    direction = "LONG" if score >= 2 else "SHORT" if score <= -2 else "NEUTRAL"
    return {"direction": direction, "score": score, "key_level": key, "key_name": key_name, "regime": regime,
            "notes": notes, "box": [box.low, box.high] if box else None, "price": price}


def ema_flip(h1: pd.DataFrame, direction: str) -> bool:
    """EMA100 H1 yang tadinya jadi penghalang kini ditembus dan bertahan (kontinuasi)."""
    e = ema(h1["close"], 100)
    c = h1["close"]
    if len(c) < 20:
        return False
    if direction == "LONG":
        return bool((c.iloc[-2:] > e.iloc[-2:]).all() and (c.iloc[-14:-2] < e.iloc[-14:-2]).sum() >= 6)
    return bool((c.iloc[-2:] < e.iloc[-2:]).all() and (c.iloc[-14:-2] > e.iloc[-14:-2]).sum() >= 6)
