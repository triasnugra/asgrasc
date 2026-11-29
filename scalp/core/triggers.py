"""Tiga trigger (tanpa trigger = tanpa sinyal):
  T1_STOP_RUN        : sweep/deviation di tepi range/level lalu close kembali ke dalam, entry di retest.
  T2_BREAK_RETEST    : breakout dengan CLOSE + volume, bertahan, entry di retest (bukan di breakout).
  T3_RECLAIM         : harga merebut kembali level yang sempat hilang (atau pullback ke zona Fibonacci
                       setelah impuls, dengan konfirmasi candle).
Semua logika ditulis sekali dalam orientasi 'kanonik' lalu dibalik (s=-1) untuk sisi sebaliknya."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..data.indicators import atr, bear_engulf, bull_engulf, pin_bar, pivots
from .structure import Level, Range, fib_pullback

T1, T2, T3 = "T1_STOP_RUN", "T2_BREAK_RETEST", "T3_RECLAIM"
TRIGGER_LABEL = {T1: "Stop-run / sweep", T2: "Breakout close + retest", T3: "Reclaim"}


@dataclass
class Cand:
    direction: str
    trigger: str
    tf: str
    level: float
    level_name: str
    level_obj: Optional[Level]
    entry: float
    sl_ref: float
    zone: Tuple[float, float]
    status: str                      # ENTRY | ARMED
    time: pd.Timestamp               # waktu kejadian pemicu (close candle)
    detail: str = ""
    kind: str = ""
    feats: Dict[str, Any] = field(default_factory=dict)


def _flip(df: pd.DataFrame, s: int) -> pd.DataFrame:
    if s == 1:
        return df
    return pd.DataFrame({"open": -df["open"], "high": -df["low"], "low": -df["high"], "close": -df["close"],
                         "volume": df["volume"]}, index=df.index)


# ---------------------------------------------------------------- T1
def find_stop_run(m15: pd.DataFrame, a1: float, p: float, s: int, tc: Dict[str, Any], tol_pct: float, max_dist: float) -> Optional[Dict[str, Any]]:
    """Kanonik: sweep DI ATAS level p (SHORT). s=-1 membalik data untuk sweep ke bawah (LONG)."""
    f = _flip(m15, s)
    pp = s * p
    H, C, V = f["high"].to_numpy(), f["close"].to_numpy(), f["volume"].to_numpy()
    n = len(f)
    W, rb = int(tc["window_bars"]), int(tc["reclaim_bars"])
    pmin, pmax = tc["min_pen_atr"] * a1, tc["max_pen_atr"] * a1
    tol_abs = tol_pct / 100 * abs(p)
    for j in range(n - 1, max(1, n - W) - 1, -1):
        if not (H[j] > pp and C[j - 1] <= pp):
            continue
        k = next((x for x in range(j, min(n, j + rb)) if C[x] <= pp), None)
        if k is None:
            continue
        ext = float(H[j:k + 1].max())
        if not (pmin <= ext - pp <= pmax):
            continue
        if k + 1 < n and (C[k + 1:] > pp).any():
            continue
        entry = pp - 0.5 * tol_abs
        price = float(C[-1])
        in_zone = entry - tol_abs <= price <= pp
        touched = k + 1 < n and (H[k + 1:] >= entry).any()
        if touched and not in_zone:
            continue                               # retest sudah terjadi & harga pergi: terlambat
        if not in_zone and (entry - price) > max_dist * a1:
            continue                               # terlalu jauh dari entry: basi / belum waktunya
        if price > pp:
            continue
        base = V[max(0, j - 20):j]
        vr = float(V[j:k + 1].max() / np.median(base)) if len(base) >= 5 and np.median(base) > 0 else 0.0
        look = f.iloc[max(0, j - int(tc["three_tap_lookback"])):j]
        hi, _ = pivots(look, 3, 3) if len(look) > 12 else ([], [])
        near = [x for _, x in hi if pp - 1.5 * a1 <= x <= pp + pmin]
        tap3 = len(near) >= 3 and near[-1] >= near[-2] >= near[-3] * 0.999
        return {"entry": s * entry, "ext": s * ext, "zone": tuple(sorted((s * (entry - tol_abs), s * pp))),
                "status": "ENTRY" if in_zone else "ARMED", "time": m15.index[k] + pd.Timedelta(minutes=15),
                "pen_atr": (ext - pp) / a1, "vol_ratio": vr, "three_tap": bool(tap3), "bars": k - j + 1}
    return None


# ---------------------------------------------------------------- T2 / T3 (kanonik LONG: harga di atas level, retest dari atas)
def _retest_state(m15f: pd.DataFrame, pp: float, after: pd.Timestamp, a1: float, tol_abs: float, max_dist: float) -> Optional[Tuple[float, Tuple[float, float], str]]:
    entry = pp + 0.5 * tol_abs
    price = float(m15f["close"].iloc[-1])
    if price <= pp:
        return None                                # close kembali di bawah level: setup gugur
    post = m15f[m15f.index >= after]
    if len(post):
        hit = np.where(post["low"].to_numpy() <= entry)[0]
        if len(hit) and price - entry > 0.5 * a1:
            return None                            # retest sudah terjadi & harga pergi (consumed)
    in_zone = price <= entry + 0.5 * tol_abs
    if not in_zone and price - entry > max_dist * a1:
        return None
    return entry, (pp, pp + tol_abs), "ENTRY" if in_zone else "ARMED"


def find_break_retest(h1: pd.DataFrame, m15: pd.DataFrame, a1: float, p: float, s: int, bc: Dict[str, Any], tol_pct: float, max_dist: float) -> Optional[Dict[str, Any]]:
    f, g = _flip(h1, s), _flip(m15, s)
    pp = s * p
    O, C, V = f["open"].to_numpy(), f["close"].to_numpy(), f["volume"].to_numpy()
    n, hold = len(f), int(bc["hold_bars"])
    tol_abs = tol_pct / 100 * abs(p)
    for b in range(n - 1 - hold, max(21, n - int(bc["window_bars"])) - 1, -1):
        if not (C[b] > pp + bc["min_break_atr"] * a1 and C[b - 1] <= pp):
            continue
        if abs(C[b] - O[b]) < bc["min_body_atr"] * a1:
            continue
        base = V[b - 20:b].mean()
        if base <= 0 or V[b] < bc["vol_mult"] * base:
            continue
        if (C[b + 1:] <= pp).any():
            continue                                # tidak bertahan -> itu deviation, bukan breakout
        after = h1.index[b] + pd.Timedelta(hours=1 + hold)
        st = _retest_state(g, pp, after, a1, tol_abs, max_dist)
        if st is None:
            continue
        entry, zone, status = st
        return {"entry": s * entry, "sl_ref": p, "zone": tuple(sorted((s * zone[0], s * zone[1]))), "status": status,
                "time": h1.index[b] + pd.Timedelta(hours=1), "vol_ratio": float(V[b] / base), "body_atr": float(abs(C[b] - O[b]) / a1)}
    return None


def find_reclaim(h1: pd.DataFrame, m15: pd.DataFrame, a1: float, p: float, s: int, rc: Dict[str, Any], tol_pct: float, max_dist: float) -> Optional[Dict[str, Any]]:
    f, g = _flip(h1, s), _flip(m15, s)
    pp = s * p
    C, L = f["close"].to_numpy(), f["low"].to_numpy()
    n = len(f)
    tol_abs = tol_pct / 100 * abs(p)
    for r in range(n - 1, max(2, n - int(rc["window_bars"])) - 1, -1):
        if not (C[r] > pp + 0.15 * a1 and C[r - 1] < pp):
            continue
        run = 0
        while r - 1 - run >= 0 and C[r - 1 - run] < pp:
            run += 1
        if not (rc["min_lost_bars"] <= run <= rc["max_lost_bars"]):
            continue
        if (C[r + 1:] <= pp).any():
            continue
        ext = float(L[r - run:r].min())
        after = h1.index[r] + pd.Timedelta(hours=1)
        st = _retest_state(g, pp, after, a1, tol_abs, max_dist)
        if st is None:
            continue
        entry, zone, status = st
        sl_ref = max(ext, pp - rc.get("sl_cap_atr", 1.5) * a1)
        return {"entry": s * entry, "sl_ref": s * sl_ref, "zone": tuple(sorted((s * zone[0], s * zone[1]))), "status": status,
                "time": after, "lost_bars": run}
    return None


def find_pullback(h1: pd.DataFrame, m15: pd.DataFrame, a1: float, cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Momentum -> pullback ke zona (Fib 0.5-0.75) -> tunggu konfirmasi candle 15m -> entry."""
    lc = cfg["levels"]
    fp = fib_pullback(h1, lc["impulse_min_pct"], tuple(lc["fib_zone"]))
    if not fp or not fp["in_zone"]:
        return None
    long = fp["dir"] == "LONG"
    last, prev = m15.iloc[-1], m15.iloc[-2]
    if long:
        confirm = bull_engulf(m15) or pin_bar(m15, True) or (last.close > last.open and last.close > prev.high)
    else:
        confirm = bear_engulf(m15) or pin_bar(m15, False) or (last.close < last.open and last.close < prev.low)
    if cfg["triggers"]["reclaim"].get("pullback_confirm", True) and not confirm:
        return None
    price = float(last.close)
    z = fp["zone"]
    return {"direction": fp["dir"], "entry": price, "sl_ref": fp["leg_extreme"], "zone": (min(z), max(z)),
            "status": "ENTRY", "time": m15.index[-1] + pd.Timedelta(minutes=15), "fib": fp}


# ---------------------------------------------------------------- pemindai
TRIGGER_KINDS = ("range_high", "range_low", "monday_high", "monday_low", "prev_high", "prev_low", "swing", "pool_high", "pool_low")


def scan_triggers(frames: Dict[str, pd.DataFrame], levels: List[Level], cfg: Dict[str, Any]) -> List[Cand]:
    h1, m15 = frames["1h"], frames["15m"]
    a1 = float(atr(h1).iloc[-1])
    tcfg = cfg["triggers"]
    tol, md = tcfg["entry_tol_pct"], tcfg["max_entry_dist_atr"]
    price = float(m15["close"].iloc[-1])
    out: List[Cand] = []
    for L in levels:
        if L.kind not in TRIGGER_KINDS or abs(L.price - price) / price > 0.08:
            continue
        # T1: sweep di atas level = SHORT ; sweep di bawah level = LONG
        for s, d in ((1, "SHORT"), (-1, "LONG")):
            r = find_stop_run(m15, a1, L.price, s, tcfg["stop_run"], tol, md)
            if r:
                out.append(Cand(d, T1, "15m", L.price, L.name, L, r["entry"], r["ext"], r["zone"], r["status"], r["time"],
                                f"Sweep {r['pen_atr']:.2f} ATR di {L.name}, close kembali ke dalam ({r['bars']} candle 15m)", "sweep",
                                {"vol_ratio": r["vol_ratio"], "three_tap": r["three_tap"]}))
        # T2: breakout ke atas = LONG ; ke bawah = SHORT
        for s, d in ((1, "LONG"), (-1, "SHORT")):
            r = find_break_retest(h1, m15, a1, L.price, s, tcfg["break_retest"], tol, md)
            if r:
                out.append(Cand(d, T2, "15m", L.price, L.name, L, r["entry"], r["sl_ref"], r["zone"], r["status"], r["time"],
                                f"Breakout close H1 melewati {L.name} (volume {r['vol_ratio']:.1f}x), entry di retest", "break",
                                {"vol_ratio": r["vol_ratio"]}))
            r = find_reclaim(h1, m15, a1, L.price, s, tcfg["reclaim"], tol, md)
            if r:
                out.append(Cand(d, T3, "15m", L.price, L.name, L, r["entry"], r["sl_ref"], r["zone"], r["status"], r["time"],
                                f"Reclaim {L.name} setelah {r['lost_bars']} close H1 di sisi salah, entry di retest", "level_reclaim", {}))
    pb = find_pullback(h1, m15, a1, cfg)
    if pb:
        fp = pb["fib"]
        out.append(Cand(pb["direction"], T3, "15m", fp["b"], "Pullback Fib 0.5-0.75", None, pb["entry"], pb["sl_ref"], pb["zone"],
                        pb["status"], pb["time"], f"Pullback ke zona Fib setelah impuls {abs(fp['b']-fp['a'])/min(fp['a'],fp['b'])*100:.1f}%, ada konfirmasi candle",
                        "pullback_zone", {"fib": fp}))
    return out
