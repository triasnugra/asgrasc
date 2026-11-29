"""Sumber data SINTETIS deterministik untuk tes offline / mode demo. Bukan data pasar."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .providers import COLS, TF_MS, Provider

AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def synth_1m(n_min: int, seed: int, start_price: float = 100.0, end: Optional[pd.Timestamp] = None,
             amp: float = 0.012, period_min: int = 900) -> pd.DataFrame:
    """Harga bergerak di dalam range (sinus + noise) agar ada kotak, tepi, dan sapuan."""
    rng = np.random.default_rng(seed)
    end = end or pd.Timestamp("2026-11-28 12:00", tz="UTC")
    idx = pd.date_range(end=end - pd.Timedelta(minutes=1), periods=n_min, freq="1min", tz="UTC", name="time")
    t = np.arange(n_min)
    base = start_price * (1 + amp * np.sin(2 * np.pi * t / period_min) + 0.2 * amp * np.sin(2 * np.pi * t / (period_min / 3.7)))
    close = base * (1 + rng.normal(0, 0.0005, n_min))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0003, n_min)))
    lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0003, n_min)))
    vol = rng.lognormal(3, 0.4, n_min)
    return pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close, "volume": vol}, index=idx)


def resample(df1m: pd.DataFrame, tf: str) -> pd.DataFrame:
    if tf == "1m":
        return df1m
    rule = {"15m": "15min", "1h": "1h", "4h": "4h", "1d": "1D"}[tf]
    out = df1m.resample(rule, label="left", closed="left").agg(AGG).dropna()
    return out


class FixtureProvider(Provider):
    """Melayani klines dari DataFrame 1m yang sudah ada (diagregasi on-the-fly)."""
    name = "fixture"

    def __init__(self, data_1m: Dict[str, pd.DataFrame]):
        self.d = data_1m
        self.cache: Dict[Tuple[str, str], pd.DataFrame] = {}

    def tickers(self) -> List[Tuple[str, float]]:
        return [(s, 1e9 - i * 1e6) for i, s in enumerate(self.d)]

    def _page(self, symbol, tf, end_ms, limit):
        key = (symbol, tf)
        if key not in self.cache:
            self.cache[key] = resample(self.d[symbol], tf)
        df = self.cache[key]
        df = df[df.index <= pd.Timestamp(end_ms, unit="ms", tz="UTC")]
        return df.tail(limit)

    def klines(self, symbol, tf, n, end_ms=None):
        end = end_ms if end_ms is not None else int(self.d[symbol].index[-1].value // 1_000_000) + 60_000
        return self._page(symbol, tf, end, n)


def demo_data(symbols: List[str], days: int = 40, seed: int = 7) -> Dict[str, pd.DataFrame]:
    out = {}
    for i, s in enumerate(symbols):
        out[s] = synth_1m(days * 1440, seed + i, start_price=100.0 * (i + 1), amp=0.01 + 0.002 * (i % 3), period_min=700 + 90 * i)
    return out
