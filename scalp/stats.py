"""Statistik R-multiple (dipakai ulang dari kerangka lama, ditambah CI berbasis klaster harian).
Status UNVERIFIABLE sampai sampel cukup: jangan menyimpulkan apa pun dari sampel kecil."""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

TARGETS = {"min_trades": 150, "min_weeks": 20.0, "min_profit_factor": 1.2}


def compute_stats(rs: List[float], times: Optional[List] = None, targets: Optional[dict] = None) -> Dict:
    tg = {**TARGETS, **(targets or {})}
    n = len(rs)
    out: Dict = {"n": n, "status": "NO DATA"}
    if n == 0:
        return out
    a = np.array(rs, float)
    mean = float(a.mean())
    std = float(a.std(ddof=1)) if n > 1 else 0.0
    wins, losses = a[a > 0], a[a < 0]
    pf = float(wins.sum() / abs(losses.sum())) if losses.sum() < 0 else None
    sqn = float(math.sqrt(n) * mean / std) if std > 0 else None
    ci = (mean - 1.96 * std / math.sqrt(n), mean + 1.96 * std / math.sqrt(n)) if n > 1 else (None, None)
    eq = np.cumsum(a)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    weeks = 0.0
    day_ci = (None, None)
    if times:
        ts = pd.to_datetime(pd.Series(times), utc=True)
        weeks = float((ts.max() - ts.min()).total_seconds() / 604800)
        daily = pd.Series(a, index=ts.dt.floor("D").values).groupby(level=0).sum()
        if len(daily) > 2:
            m, s = float(daily.mean()), float(daily.std(ddof=1))
            h = 1.96 * s / math.sqrt(len(daily))
            day_ci = (m - h, m + h)   # CI per hari: sinyal sehari saling berkorelasi, ini lebih jujur
    ready = {
        "trades": n >= tg["min_trades"], "weeks": weeks >= tg["min_weeks"],
        "ci_lower_positive": ci[0] is not None and ci[0] > 0,
        "profit_factor": pf is not None and pf >= tg["min_profit_factor"],
    }
    status = "UNVERIFIABLE" if not (ready["trades"] and ready["weeks"]) else ("PASS" if all(ready.values()) else "FAIL")
    out.update({
        "wins": int((a > 0).sum()), "losses": int((a < 0).sum()), "win_rate": float((a > 0).mean()),
        "avg_r": mean, "median_r": float(np.median(a)), "std_r": std, "total_r": float(a.sum()),
        "profit_factor": pf, "sqn": sqn, "ci_low": ci[0], "ci_high": ci[1],
        "daily_ci_low": day_ci[0], "daily_ci_high": day_ci[1],
        "max_drawdown_r": dd, "weeks": weeks, "best_r": float(a.max()), "worst_r": float(a.min()),
        "readiness": ready, "status": status, "targets": tg,
    })
    return out


def group_stats(trades: List[dict], key, min_n: int = 1) -> Dict[str, Dict]:
    groups: Dict[str, List[float]] = {}
    for t in trades:
        k = key(t) if callable(key) else t.get(key, "?")
        groups.setdefault(str(k), []).append(float(t["r"]))
    res = {}
    for k, rs in groups.items():
        if len(rs) < min_n:
            continue
        st = compute_stats(rs)
        res[k] = {"n": st["n"], "win_rate": st.get("win_rate"), "avg_r": st.get("avg_r"),
                  "profit_factor": st.get("profit_factor"), "total_r": st.get("total_r")}
    return res
