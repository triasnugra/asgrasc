"""Indikator inti (pandas/numpy murni, tanpa dependensi eksternal)."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=max(2, n // 2)).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out = out.where(~((dn == 0) & (up > 0)), 100.0)
    return out.fillna(50)


def obv(df: pd.DataFrame) -> pd.Series:
    return (np.sign(df["close"].diff().fillna(0)) * df["volume"]).cumsum()


def pivots(df: pd.DataFrame, left: int, right: int) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    """Pivot terkonfirmasi: (posisi, harga). Butuh `right` candle sesudahnya."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    hi, lo = [], []
    for i in range(left, len(df) - right):
        if h[i] >= h[i - left:i + right + 1].max() and h[i] > h[i - 1]:
            hi.append((i, float(h[i])))
        if l[i] <= l[i - left:i + right + 1].min() and l[i] < l[i - 1]:
            lo.append((i, float(l[i])))
    return hi, lo


def divergence(price: pd.Series, ind: pd.Series, pivs: List[Tuple[int, float]], kind: str) -> bool:
    """Divergensi pivot-ke-pivot. kind='bear': harga HH tapi indikator LH. 'bull': harga LL, indikator HL."""
    if len(pivs) < 2:
        return False
    (i1, p1), (i2, p2) = pivs[-2], pivs[-1]
    a, b = float(ind.iloc[i1]), float(ind.iloc[i2])
    return (p2 > p1 and b < a) if kind == "bear" else (p2 < p1 and b > a)


def bull_engulf(df: pd.DataFrame) -> bool:
    if len(df) < 2:
        return False
    p, c = df.iloc[-2], df.iloc[-1]
    return bool(p.close < p.open and c.close > c.open and c.close >= p.open and c.open <= p.close)


def bear_engulf(df: pd.DataFrame) -> bool:
    if len(df) < 2:
        return False
    p, c = df.iloc[-2], df.iloc[-1]
    return bool(p.close > p.open and c.close < c.open and c.close <= p.open and c.open >= p.close)


def pin_bar(df: pd.DataFrame, bullish: bool) -> bool:
    c = df.iloc[-1]
    rng = c.high - c.low
    if rng <= 0:
        return False
    body = abs(c.close - c.open)
    wick = (min(c.open, c.close) - c.low) if bullish else (c.high - max(c.open, c.close))
    return bool(wick >= 0.6 * rng and body <= 0.35 * rng)
