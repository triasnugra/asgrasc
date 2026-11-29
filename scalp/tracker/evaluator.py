"""Evaluator TP/SL pada candle 1 MENIT (pengganti simulator 15m lama).
Aturan konservatif:
 - Semua entry = limit di harga `entry`; terisi hanya jika harga menyentuhnya.
 - TP1 tercapai sebelum terisi -> CANCELED (bukan hasil). SL tersentuh sebelum terisi -> INVALID. Lewat masa berlaku -> EXPIRED.
 - Candle pengisian hanya dicek SL-nya. SL & TP di candle 1m yang sama -> dianggap SL (setelah TP1: BE) dan ditandai ambiguous.
 - TP1 menutup tp1_close_pct, sisanya SL ke BE+offset lalu ke TP2. Timeout -> mark-to-market.
 - Fee+slippage dikurangkan dalam R (fee% / stop%)."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from ..core.gate import FINAL

log = logging.getLogger("scalp.eval")
MIN = pd.Timedelta(minutes=1)


def simulate(sig: Dict[str, Any], c1m: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    long = sig["direction"] == "LONG"
    sg = 1 if long else -1
    entry, stop, tp1, tp2, be = (float(sig[k]) for k in ("entry", "stop", "tp1", "tp2", "be_stop"))
    dist = abs(entry - stop)
    f = float(sig["tp1_close_pct"]) / 100
    single = f >= 0.999 or abs(tp2 - tp1) < 1e-12
    r1, r2 = abs(tp1 - entry) / dist, abs(tp2 - entry) / dist
    be_r = (be - entry) * sg / dist
    cost = float(cfg["risk"]["fee_pct_roundtrip"]) / float(sig["stop_pct"])
    asof = pd.Timestamp(sig["asof"])
    asof = asof.tz_localize("UTC") if asof.tzinfo is None else asof.tz_convert("UTC")
    cs = c1m[c1m.index >= asof.ceil("1min")]
    expiry = pd.Timestamp(sig["expires_at"])
    hold = pd.Timedelta(hours=float(cfg["gate"]["max_hold_hours"]))
    T, H, L, C = cs.index, cs["high"].to_numpy(), cs["low"].to_numpy(), cs["close"].to_numpy()
    res: Dict[str, Any] = {"status": "ARMED", "outcome": "", "r": None, "fill_time": None, "end_time": None,
                           "ambiguous": False, "reason": "", "filled": False}

    def final(status: str, r: Optional[float], ts, reason: str = "", amb: bool = False, filled: bool = True):
        res.update(status=status, outcome=status, r=None if r is None else round(r - (cost if filled else 0), 4),
                   end_time=str(ts), ambiguous=amb, reason=reason, filled=filled)
        return res

    stage, fill_t, last = 0, None, entry
    for i in range(len(T)):
        ts, hi, lo, cl = T[i], H[i], L[i], C[i]
        hit_stop = lo <= stop if long else hi >= stop
        hit_tp1 = hi >= tp1 if long else lo <= tp1
        if stage == 0:
            if ts >= expiry:
                return final("EXPIRED", None, expiry, "masa berlaku habis sebelum entry terisi", filled=False)
            hit_entry = lo <= entry if long else hi >= entry
            if hit_entry:
                res["fill_time"], fill_t, res["filled"] = str(ts), ts, True
                if hit_stop:
                    return final("SL", -1.0, ts, "terisi lalu SL di candle yang sama", amb=True)
                stage, last, res["status"] = 1, cl, "ENTRY"
            elif hit_tp1:
                return final("CANCELED", None, ts, "TP1 tercapai sebelum entry terisi", filled=False)
            elif hit_stop:
                return final("INVALID", None, ts, "harga menembus SL sebelum entry terisi", filled=False)
            continue
        if stage == 1:
            if hit_stop:
                return final("SL", -1.0, ts, "SL" + (" (ambigu: TP1 di candle sama)" if hit_tp1 else ""), amb=bool(hit_tp1))
            if hit_tp1:
                if single:
                    return final("TP1_FULL", r1, ts)
                stage, res["status"] = 2, "TP1"
                last = cl
                if (ts + MIN) - fill_t >= hold:
                    return final("TIMEOUT", f * r1 + (1 - f) * (cl - entry) * sg / dist, ts + MIN)
                continue
        else:
            hit_be = lo <= be if long else hi >= be
            hit_tp2 = hi >= tp2 if long else lo <= tp2
            if hit_be:
                return final("TP1_BE", f * r1 + (1 - f) * be_r, ts, amb=bool(hit_tp2))
            if hit_tp2:
                return final("TP2", f * r1 + (1 - f) * r2, ts)
        last = cl
        if (ts + MIN) - fill_t >= hold:
            m = (cl - entry) * sg / dist
            return final("TIMEOUT", m if stage == 1 else f * r1 + (1 - f) * m, ts + MIN)
    if stage == 0:
        return res
    m = (last - entry) * sg / dist
    res["r"] = round((m if stage == 1 else f * r1 + (1 - f) * m) - cost, 4)       # R mengambang (belum final)
    res["reason"] = "TP1 tercapai, sisa berjalan" if stage == 2 else "posisi berjalan"
    return res


def update_outcomes(ledger, hub, cfg: Dict[str, Any], now: pd.Timestamp) -> int:
    """Evaluasi ulang hanya sinyal yang belum final. Mengembalikan jumlah yang berubah."""
    changed = 0
    by_sym: Dict[str, list] = {}
    for s in ledger.pending():
        by_sym.setdefault(s["symbol"], []).append(s)
    for sym, sigs in by_sym.items():
        since = min(pd.Timestamp(s["asof"]) for s in sigs)
        try:
            c1 = hub.candles_1m(sym, since, now)
        except Exception as exc:  # noqa: BLE001
            log.error("%s: 1m gagal, evaluasi ditunda: %s", sym, exc)
            continue
        for s in sigs:
            out = simulate(s, c1, cfg)
            if ledger.outcomes.get(s["id"]) != out and ledger.set_outcome(s["id"], out):
                changed += 1
    return changed
