"""Struktur pasar: range/kotak, key level (swing, Monday, hari sebelumnya, pool likuiditas, FVG, bulat),
zona pullback Fibonacci, dan peluruhan nilai level (pantulan pertama > kedua > ketiga)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..data.indicators import atr, pivots


@dataclass
class Range:
    tf: str
    high: float
    low: float
    touches_h: int
    touches_l: int
    start: pd.Timestamp
    end: pd.Timestamp
    edge_frac: float = 0.25

    @property
    def mid(self) -> float:
        return (self.high + self.low) / 2

    @property
    def height(self) -> float:
        return self.high - self.low

    def position(self, price: float) -> str:
        if price > self.high:
            return "outside_up"
        if price < self.low:
            return "outside_down"
        if price <= self.low + self.edge_frac * self.height:
            return "demand_edge"
        if price >= self.high - self.edge_frac * self.height:
            return "supply_edge"
        return "mid"


@dataclass
class Level:
    name: str
    price: float
    kind: str          # range_high|range_low|eq|monday_high|monday_low|prev_high|prev_low|swing|pool_high|pool_low|round|fvg
    tf: str = "1h"
    bounces: int = 0
    htf: bool = False  # level dari timeframe tinggi (H4/D1/mingguan) = konfluensi

    def decay(self, sc: Dict[str, float]) -> float:
        return sc["fresh_level"] if self.bounces == 0 else sc["second_level"] if self.bounces == 1 else sc["worn_level"]


def detect_range(df: pd.DataFrame, rc: Dict[str, Any], tf: str = "1h") -> Optional[Range]:
    if len(df) < 60:
        return None
    a = float(atr(df).iloc[-1])
    if not a > 0:
        return None
    ex, L, R = int(rc["exclude_recent"]), int(rc["pivot_left"]), int(rc["pivot_right"])
    best: Optional[Tuple[float, Range]] = None
    for w in rc["windows"]:
        if len(df) < w + ex + 5:
            continue
        seg = df.iloc[-(w + ex):-ex] if ex else df.iloc[-w:]
        hi, lo = pivots(seg, L, R)
        if len(hi) < 2 or len(lo) < 2:
            continue
        rh, rl = max(p for _, p in hi), min(p for _, p in lo)
        tol = rc["touch_tol_atr"] * a
        th, tl = sum(1 for _, p in hi if p >= rh - tol), sum(1 for _, p in lo if p <= rl + tol)
        height = rh - rl
        if th < rc["min_touches"] or tl < rc["min_touches"]:
            continue
        if not (rc["min_height_atr"] * a <= height <= rc["max_height_atr"] * a):
            continue
        if ((seg["close"] <= rh + tol) & (seg["close"] >= rl - tol)).mean() < rc["min_inside_frac"]:
            continue
        if abs(seg["close"].iloc[-1] - seg["close"].iloc[0]) > rc["max_drift_frac"] * height:
            continue
        score = th + tl + w / 400
        if best is None or score > best[0]:
            best = (score, Range(tf, float(rh), float(rl), th, tl, seg.index[0], seg.index[-1], rc["edge_frac"]))
    return best[1] if best else None


def monday_range(d1: pd.DataFrame) -> Optional[Dict[str, Any]]:
    mon = d1[d1.index.weekday == 0]
    if mon.empty:
        return None
    r = mon.iloc[-1]
    return {"high": float(r.high), "low": float(r.low), "date": mon.index[-1]}


def cluster(prices: List[float], pct: float) -> List[Tuple[float, int]]:
    out: List[List[float]] = []
    for p in sorted(prices):
        if out and abs(p - np.mean(out[-1])) / np.mean(out[-1]) * 100 <= pct:
            out[-1].append(p)
        else:
            out.append([p])
    return [(float(np.mean(c)), len(c)) for c in out]


def swing_levels(df: pd.DataFrame, pct: float, tf: str = "4h") -> List[Level]:
    hi, lo = pivots(df.tail(200), 3, 3)
    res = []
    for p, n in cluster([x for _, x in hi] + [x for _, x in lo], pct):
        res.append(Level(f"Swing {tf.upper()} {p:.6g}", p, "swing", tf, htf=True))
    return res


def liquidity_pools(df: pd.DataFrame, pct: float, lookback: int = 150) -> List[Level]:
    """Proksi likuiditas: equal highs/lows (>=2 pivot berdekatan) yang BELUM tersapu."""
    seg = df.tail(lookback)
    hi, lo = pivots(seg, 2, 2)
    res = []
    for kind, pv in (("pool_high", hi), ("pool_low", lo)):
        for p, n in cluster([x for _, x in pv], pct):
            if n < 2:
                continue
            members = [i for i, x in pv if abs(x - p) / p * 100 <= pct * 1.5]
            after = seg.iloc[max(members) + 1:] if members else seg.iloc[0:0]
            swept = (after["high"].max() > p * 1.0005) if kind == "pool_high" and len(after) else \
                    (after["low"].min() < p * 0.9995) if kind == "pool_low" and len(after) else False
            if not swept:
                res.append(Level(f"Equal {'highs' if kind == 'pool_high' else 'lows'} {p:.6g}", p, kind, "1h"))
    return res


def fvg_zones(df: pd.DataFrame, a: float, min_atr: float, lookback: int = 80) -> List[Dict[str, Any]]:
    seg = df.tail(lookback)
    h, l = seg["high"].to_numpy(), seg["low"].to_numpy()
    res = []
    for i in range(2, len(seg)):
        if l[i] - h[i - 2] >= min_atr * a and l[i:].min() > h[i - 2]:
            res.append({"dir": "LONG", "lo": float(h[i - 2]), "hi": float(l[i]), "time": seg.index[i]})
        if l[i - 2] - h[i] >= min_atr * a and h[i:].max() < l[i - 2]:
            res.append({"dir": "SHORT", "lo": float(h[i]), "hi": float(l[i - 2]), "time": seg.index[i]})
    return res[-6:]


def count_bounces(df: pd.DataFrame, price: float, tol: float, a: float, move_atr: float, win: int) -> int:
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    n, i, cnt = len(df), 0, 0
    while i < n - 1:
        if l[i] <= price + tol and h[i] >= price - tol:
            nxt = c[i + 1:i + 1 + win]
            if len(nxt) and np.max(np.abs(nxt - price)) >= move_atr * a:
                cnt += 1
                i += win
                continue
        i += 1
    return cnt


def fib_pullback(df: pd.DataFrame, impulse_min_pct: float, zone: Tuple[float, float]) -> Optional[Dict[str, Any]]:
    """Impuls terbaru >= impulse_min_pct lalu harga kini retrace ke zona [zone[0], zone[1]] dari impuls."""
    seg = df.tail(140)
    hi, lo = pivots(seg, 3, 3)
    pv = sorted([(i, p, "H") for i, p in hi] + [(i, p, "L") for i, p in lo])
    price = float(seg["close"].iloc[-1])
    for k in range(len(pv) - 1, 0, -1):
        (i1, p1, t1), (i2, p2, t2) = pv[k - 1], pv[k]
        if t1 == t2 or len(seg) - i2 > 60:
            continue
        move = abs(p2 - p1) / min(p1, p2) * 100
        if move < impulse_min_pct:
            continue
        h = abs(p2 - p1)
        if t1 == "L" and t2 == "H":
            direction, a_px, b_px = "LONG", p1, p2
            lo_z, hi_z = b_px - zone[1] * h, b_px - zone[0] * h
            broken = seg["close"].iloc[i2:].min() < a_px
            ret = (b_px - price) / h
        else:
            direction, a_px, b_px = "SHORT", p1, p2
            lo_z, hi_z = b_px + zone[0] * h, b_px + zone[1] * h
            broken = seg["close"].iloc[i2:].max() > a_px
            ret = (price - b_px) / h
        if broken:
            continue
        leg_low = float(seg["low"].iloc[i2:].min()) if direction == "LONG" else float(seg["high"].iloc[i2:].max())
        return {"dir": direction, "a": a_px, "b": b_px, "zone": (lo_z, hi_z), "ret": ret, "leg_extreme": leg_low,
                "in_zone": bool(lo_z <= seg["low"].iloc[-3:].min() <= hi_z or lo_z <= price <= hi_z) if direction == "LONG"
                else bool(lo_z <= seg["high"].iloc[-3:].max() <= hi_z or lo_z <= price <= hi_z)}
    return None


def round_levels(price: float) -> List[float]:
    mag = 10 ** math.floor(math.log10(price))
    step = mag / 2
    lo = math.floor(price / step) * step
    return [lo, lo + step]


def build_levels(frames: Dict[str, pd.DataFrame], rng_h1: Optional[Range], rng_h4: Optional[Range],
                 mon: Optional[Dict[str, Any]], cfg: Dict[str, Any]) -> List[Level]:
    lc = cfg["levels"]
    h1, h4, d1 = frames["1h"], frames["4h"], frames["1d"]
    a1 = float(atr(h1).iloc[-1])
    price = float(h1["close"].iloc[-1])
    tol = 0.35 * a1
    older = h1.iloc[:-6]
    lv: List[Level] = []
    if rng_h1:
        lv += [Level(f"Range H1 high {rng_h1.high:.6g}", rng_h1.high, "range_high", "1h"),
               Level(f"Range H1 low {rng_h1.low:.6g}", rng_h1.low, "range_low", "1h"),
               Level(f"EQ range H1 {rng_h1.mid:.6g}", rng_h1.mid, "eq", "1h")]
    if rng_h4:
        lv += [Level(f"Range H4 high {rng_h4.high:.6g}", rng_h4.high, "range_high", "4h", htf=True),
               Level(f"Range H4 low {rng_h4.low:.6g}", rng_h4.low, "range_low", "4h", htf=True)]
    if mon:
        lv += [Level(f"Monday high {mon['high']:.6g}", mon["high"], "monday_high", "1d", htf=True),
               Level(f"Monday low {mon['low']:.6g}", mon["low"], "monday_low", "1d", htf=True)]
    if len(d1):
        p = d1.iloc[-1]
        lv += [Level(f"High hari lalu {p.high:.6g}", float(p.high), "prev_high", "1d", htf=True),
               Level(f"Low hari lalu {p.low:.6g}", float(p.low), "prev_low", "1d", htf=True)]
    lv += swing_levels(h4, lc["cluster_pct"])
    lv += liquidity_pools(h1, lc["pool_pct"])
    for z in fvg_zones(h1, a1, lc["fvg_min_atr"]):
        lv.append(Level(f"FVG {z['dir']} {z['lo']:.6g}-{z['hi']:.6g}", z["lo"] if z["dir"] == "LONG" else z["hi"], "fvg", "1h"))
    for r in round_levels(price):
        lv.append(Level(f"Level bulat {r:.6g}", r, "round", "1h"))
    for L in lv:
        if L.kind not in ("eq", "round", "fvg", "pool_high", "pool_low"):
            L.bounces = count_bounces(older, L.price, tol, a1, lc["bounce_move_atr"], int(lc["bounce_window"]))
    # buang level duplikat (<0.1% berdekatan); prioritas: range/monday > swing/prev > pool/fvg > bulat
    rank = {"range_high": 0, "range_low": 0, "monday_high": 0, "monday_low": 0, "eq": 1, "swing": 1, "prev_high": 1,
            "prev_low": 1, "pool_high": 2, "pool_low": 2, "fvg": 2, "round": 3}
    lv.sort(key=lambda x: (x.price, rank.get(x.kind, 9)))
    out: List[Level] = []
    for L in lv:
        if out and abs(L.price - out[-1].price) / L.price < 0.001:
            if rank.get(L.kind, 9) < rank.get(out[-1].kind, 9):
                out[-1] = L
            continue
        out.append(L)
    return out
