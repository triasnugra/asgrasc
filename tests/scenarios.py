"""Pembangun skenario sintetis deterministik untuk menguji trigger (bukan data pasar)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scalp.data.fixture import resample

END = pd.Timestamp("2026-11-26 12:00", tz="UTC")   # Kamis


def _bars(prices, vol=10.0, noise=0.0004, seed=1):
    rng = np.random.default_rng(seed)
    n = len(prices)
    close = np.asarray(prices, float) * (1 + rng.normal(0, noise, n))
    open_ = np.roll(close, 1); open_[0] = close[0]
    hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, noise / 2, n)))
    lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, noise / 2, n)))
    v = np.full(n, vol) * rng.lognormal(0, 0.15, n)
    return open_, hi, lo, close, v


def ranging_base(n_min=60 * 24 * 12, lo=100.0, hi=104.0, period=600, seed=3):
    """Osilasi segitiga antara lo..hi dengan jeda di tepi -> kotak dengan banyak sentuhan."""
    t = np.arange(n_min)
    ph = (t % period) / period
    tri = np.where(ph < 0.5, ph * 2, (1 - ph) * 2)
    tri = np.clip(tri * 1.25 - 0.125, 0, 1)             # plateau di tepi
    return lo + (hi - lo) * tri


def to_frames(prices, vols=None, seed=1, end=END):
    n = len(prices)
    o, h, l, c, v = _bars(prices, seed=seed)
    if vols is not None:
        v = vols
    idx = pd.date_range(end=end - pd.Timedelta(minutes=1), periods=n, freq="1min", tz="UTC", name="time")
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=idx)
    return df, {tf: resample(df, tf) for tf in ("15m", "1h", "4h", "1d")}


def with_sweep_high(base, lo=100.0, hi=104.0, pen=0.9):
    """Akhiri data dengan sweep di atas range high lalu close kembali (SHORT stop-run)."""
    p = np.array(base, float)
    p = p[:-60]
    # naik ke tepi atas, wick sweep, kembali ke dalam
    tail = list(np.linspace(hi - 1.2, hi - 0.1, 25)) + [hi + pen, hi + pen * 0.4, hi - 0.2, hi - 0.35] + list(np.linspace(hi - 0.4, hi - 0.9, 31))
    return np.concatenate([p, tail])[-len(base):]
