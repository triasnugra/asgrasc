"""Analisis satu koin: SATU fungsi yang dipakai live DAN backtest (tanpa lookahead: hanya candle tertutup)."""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

import pandas as pd

from ..data.indicators import atr
from .bias import market_bias
from .risk import build_plan
from .scoring import score_cand
from .structure import build_levels, detect_range, monday_range
from .triggers import TRIGGER_LABEL, scan_triggers


def signal_id(symbol: str, direction: str, trigger: str, level: float, event_time: pd.Timestamp) -> str:
    return hashlib.sha1(f"{symbol}|{direction}|{trigger}|{level:.6g}|{event_time.isoformat()}".encode()).hexdigest()[:12]


def display(symbol: str) -> str:
    return symbol[:-4] + "/USDT" if symbol.endswith("USDT") else symbol


def _stale(m15: pd.DataFrame, c_time: pd.Timestamp, direction: str, plan: Dict[str, Any]) -> Optional[str]:
    post = m15[m15.index >= c_time]
    if post.empty:
        return None
    if direction == "LONG":
        if post["high"].max() >= plan["tp1"]:
            return "TP1 sudah tersentuh setelah pemicu (basi)"
        if post["low"].min() <= plan["stop"]:
            return "harga sudah menembus SL setelah pemicu (invalid)"
    else:
        if post["low"].min() <= plan["tp1"]:
            return "TP1 sudah tersentuh setelah pemicu (basi)"
        if post["high"].max() >= plan["stop"]:
            return "harga sudah menembus SL setelah pemicu (invalid)"
    return None


def analyze_symbol(symbol: str, frames: Dict[str, pd.DataFrame], btc_bias: Optional[Dict[str, Any]], cfg: Dict[str, Any],
                   now: pd.Timestamp, chash: str = "") -> Dict[str, Any]:
    h1, h4, d1, m15 = frames["1h"], frames["4h"], frames["1d"], frames["15m"]
    price = float(m15["close"].iloc[-1])
    a1 = float(atr(h1).iloc[-1])
    rng1, rng4 = detect_range(h1, cfg["range"], "1h"), detect_range(h4, cfg["range"], "4h")
    mon = monday_range(d1)
    levels = build_levels(frames, rng1, rng4, mon, cfg)
    bias = market_bias(frames, cfg)
    is_btc = symbol == "BTCUSDT"
    signals, watch, rejected = [], [], []
    for c in scan_triggers(frames, levels, cfg):
        plan, why = build_plan(c, a1, levels, cfg)
        if plan is None:
            rejected.append({"trigger": c.trigger, "direction": c.direction, "level": c.level_name, "reason": why})
            continue
        st = _stale(m15, c.time, c.direction, plan)
        if st:
            rejected.append({"trigger": c.trigger, "direction": c.direction, "level": c.level_name, "reason": st})
            continue
        sc = score_cand(c, plan, frames, a1, rng1, levels, bias, btc_bias, is_btc, cfg, now)
        sig = {
            "id": signal_id(symbol, c.direction, c.trigger, c.level, c.time), "symbol": symbol, "display": display(symbol),
            "direction": c.direction, "trigger": c.trigger, "trigger_label": TRIGGER_LABEL[c.trigger], "kind": c.kind,
            "tf": c.tf, "status": c.status, "asof": now.isoformat(),
            "expires_at": (now + pd.Timedelta(hours=cfg["gate"]["pending_expiry_hours"])).isoformat(),
            "event_time": c.time.isoformat(), "price": price, "level_name": c.level_name, "level": c.level,
            **{k: plan[k] for k in ("entry", "zone", "stop", "stop_pct", "tp1", "tp1_src", "tp2", "tp2_src", "rr1", "rr2",
                                    "blended_rr", "tp1_close_pct", "be_stop", "fee_r", "leverage", "liq_dist_pct")},
            "score": sc["score"], "grade": sc["grade"], "score_items": sc["items"], "threshold": sc["threshold"],
            "reasons": [c.detail], "warnings": sc["warnings"], "vetoes": sc["vetoes"],
            "bias": bias["direction"], "bias_score": bias["score"], "btc_bias": (btc_bias or {}).get("direction", "-"),
            "config_hash": chash,
        }
        if sc["vetoes"] or sc["grade"] == "C":
            if sc["score"] >= sc["threshold"] - 1.5 or sc["vetoes"]:
                watch.append({"type": "KANDIDAT", "symbol": symbol, "display": display(symbol), "direction": c.direction,
                              "trigger": c.trigger_label if hasattr(c, "trigger_label") else TRIGGER_LABEL[c.trigger],
                              "score": sc["score"], "text": c.detail,
                              "why_not": sc["vetoes"] or [f"skor {sc['score']} < ambang {sc['threshold']}"], "level": c.level_name})
            continue
        signals.append(sig)
    # WATCHING: harga dekat tepi range H1 tetapi belum ada trigger
    if rng1 and not signals:
        if abs(price - rng1.low) <= 0.7 * a1:
            watch.append({"type": "WATCHING", "symbol": symbol, "display": display(symbol), "direction": "LONG", "score": None,
                          "text": f"Dekat range low {rng1.low:.6g}: tunggu sweep + close kembali atau retest", "level": "Range H1 low", "why_not": []})
        elif abs(price - rng1.high) <= 0.7 * a1:
            watch.append({"type": "WATCHING", "symbol": symbol, "display": display(symbol), "direction": "SHORT", "score": None,
                          "text": f"Dekat range high {rng1.high:.6g}: tunggu sweep + close kembali atau retest", "level": "Range H1 high", "why_not": []})
    signals.sort(key=lambda s: (-s["score"], -s["blended_rr"]))
    return {"symbol": symbol, "display": display(symbol), "price": price, "atr_h1": a1, "atr_pct": a1 / price * 100,
            "range_h1": {"low": rng1.low, "high": rng1.high, "touches": [rng1.touches_l, rng1.touches_h]} if rng1 else None,
            "range_h4": {"low": rng4.low, "high": rng4.high} if rng4 else None,
            "range_pos": rng1.position(price) if rng1 else None,
            "monday": ({"high": mon["high"], "low": mon["low"]} if mon else None), "bias": bias,
            "levels": [{"name": L.name, "price": L.price, "kind": L.kind, "bounces": L.bounces} for L in levels],
            "signals": signals, "watch": watch, "rejected": rejected[:8]}
