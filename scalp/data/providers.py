"""Provider data publik: Binance -> Bitget -> OKX -> Bybit -> Gate (fallback otomatis, tanpa API key).
Semua provider dinormalisasi ke DataFrame UTC [open, high, low, close, volume] urut naik.
CATATAN: parser ditulis berdasarkan dokumentasi API publik dan diuji dengan payload contoh (tests/),
bukan dengan koneksi live dari lingkungan pengembangan."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

log = logging.getLogger("scalp.data")
TF_MS = {"1m": 60_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
COLS = ["open", "high", "low", "close", "volume"]


class ProviderError(Exception):
    pass


def make_df(rows: List[Tuple[int, float, float, float, float, float]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], tz="UTC", name="time"))
    df = pd.DataFrame(rows, columns=["t"] + COLS)
    df.index = pd.to_datetime(df.pop("t"), unit="ms", utc=True)
    df.index.name = "time"
    return df.astype(float).sort_index()[~df.index.duplicated()]


class Provider:
    name = ""
    bases: List[str] = []
    page_limit = 1000

    def __init__(self, retries: int = 3, backoff: float = 1.5, timeout: int = 15, session: Optional[requests.Session] = None):
        self.retries, self.backoff, self.timeout = retries, backoff, timeout
        self.s = session or requests.Session()
        self.s.headers.update({"User-Agent": "eliz-scalp/1.0"})

    # ---- jaringan ----
    def _get(self, path: str, params: Optional[dict] = None) -> Any:
        last = "tidak ada host"
        for attempt in range(self.retries):
            for base in self.bases:
                try:
                    r = self.s.get(base + path, params=params, timeout=self.timeout)
                    if r.status_code in (403, 451):
                        last = f"diblokir HTTP {r.status_code} ({base})"
                        continue
                    if r.status_code == 429:
                        last = "rate limit 429"
                        time.sleep(self.backoff * (attempt + 1))
                        continue
                    r.raise_for_status()
                    return r.json()
                except (requests.RequestException, ValueError) as exc:
                    last = f"{type(exc).__name__}: {exc}"
            time.sleep(self.backoff * (attempt + 1))
        raise ProviderError(f"{self.name}: {last}")

    # ---- API yang harus diimplementasi ----
    def tickers(self) -> List[Tuple[str, float]]:
        raise NotImplementedError

    def _page(self, symbol: str, tf: str, end_ms: int, limit: int) -> pd.DataFrame:
        raise NotImplementedError

    # ---- paging mundur ----
    def klines(self, symbol: str, tf: str, n: int, end_ms: Optional[int] = None) -> pd.DataFrame:
        end = int(end_ms if end_ms is not None else time.time() * 1000)
        parts: List[pd.DataFrame] = []
        got = 0
        for _ in range(200):
            df = self._page(symbol, tf, end, min(self.page_limit, n - got + 2))
            if df.empty:
                break
            parts.append(df)
            got += len(df)
            new_end = int(df.index[0].value // 1_000_000) - 1
            if got >= n or new_end >= end:
                break
            end = new_end
        if not parts:
            raise ProviderError(f"{self.name}: tidak ada candle {symbol} {tf}")
        out = pd.concat(parts).sort_index()
        return out[~out.index.duplicated()].tail(n)


class Binance(Provider):
    name = "binance"
    bases = ["https://api.binance.com", "https://api1.binance.com", "https://data-api.binance.vision"]

    def tickers(self):
        return [(d["symbol"], float(d["quoteVolume"])) for d in self._get("/api/v3/ticker/24hr")]

    def _page(self, symbol, tf, end_ms, limit):
        j = self._get("/api/v3/klines", {"symbol": symbol, "interval": tf, "endTime": end_ms, "limit": limit})
        return make_df([(int(k[0]), k[1], k[2], k[3], k[4], k[5]) for k in j])


class Bitget(Provider):
    name = "bitget"
    bases = ["https://api.bitget.com"]
    G = {"1m": "1min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1day"}

    def tickers(self):
        j = self._get("/api/v2/spot/market/tickers")["data"]
        return [(d["symbol"], float(d.get("usdtVolume") or d.get("quoteVolume") or 0)) for d in j]

    def _page(self, symbol, tf, end_ms, limit):
        j = self._get("/api/v2/spot/market/candles",
                      {"symbol": symbol, "granularity": self.G[tf], "endTime": end_ms, "limit": min(limit, 1000)})["data"]
        return make_df([(int(k[0]), k[1], k[2], k[3], k[4], k[5]) for k in j])


class OKX(Provider):
    name = "okx"
    bases = ["https://www.okx.com", "https://aws.okx.com"]
    page_limit = 100
    B = {"1m": "1m", "15m": "15m", "1h": "1H", "4h": "4H", "1d": "1D"}

    @staticmethod
    def _inst(symbol):
        return symbol[:-4] + "-USDT"

    def tickers(self):
        j = self._get("/api/v5/market/tickers", {"instType": "SPOT"})["data"]
        return [(d["instId"].replace("-", ""), float(d.get("volCcy24h") or 0)) for d in j if d["instId"].endswith("-USDT")]

    def _page(self, symbol, tf, end_ms, limit):
        j = self._get("/api/v5/market/history-candles",
                      {"instId": self._inst(symbol), "bar": self.B[tf], "after": end_ms + 1, "limit": min(limit, 100)})["data"]
        return make_df([(int(k[0]), k[1], k[2], k[3], k[4], k[5]) for k in j])


class Bybit(Provider):
    name = "bybit"
    bases = ["https://api.bybit.com", "https://api.bytick.com"]
    I = {"1m": "1", "15m": "15", "1h": "60", "4h": "240", "1d": "D"}

    def tickers(self):
        j = self._get("/v5/market/tickers", {"category": "spot"})["result"]["list"]
        return [(d["symbol"], float(d.get("turnover24h") or 0)) for d in j]

    def _page(self, symbol, tf, end_ms, limit):
        j = self._get("/v5/market/kline", {"category": "spot", "symbol": symbol, "interval": self.I[tf],
                                           "end": end_ms, "limit": min(limit, 1000)})["result"]["list"]
        return make_df([(int(k[0]), k[1], k[2], k[3], k[4], k[5]) for k in j])


class Gate(Provider):
    name = "gate"
    bases = ["https://api.gateio.ws"]

    @staticmethod
    def _pair(symbol):
        return symbol[:-4] + "_USDT"

    def tickers(self):
        j = self._get("/api/v4/spot/tickers")
        return [(d["currency_pair"].replace("_", ""), float(d.get("quote_volume") or 0)) for d in j if d["currency_pair"].endswith("_USDT")]

    def _page(self, symbol, tf, end_ms, limit):
        j = self._get("/api/v4/spot/candlesticks", {"currency_pair": self._pair(symbol), "interval": tf,
                                                    "to": end_ms // 1000, "limit": min(limit, 1000)})
        # baris: [t(detik), quoteVol, close, high, low, open, baseVol, closed]
        return make_df([(int(k[0]) * 1000, k[5], k[3], k[4], k[2], k[6]) for k in j])


REGISTRY = {c.name: c for c in (Binance, Bitget, OKX, Bybit, Gate)}


class DataHub:
    """Rantai provider dengan fallback. Satu koin diambil dari SATU provider untuk semua TF."""

    def __init__(self, dcfg: Dict, providers: Optional[List[Provider]] = None):
        self.providers = providers or [REGISTRY[n](dcfg.get("retries", 3), dcfg.get("backoff_seconds", 1.5),
                                                     dcfg.get("timeout_seconds", 15)) for n in dcfg["providers"] if n in REGISTRY]
        self.used: Dict[str, int] = {}
        self.errors: List[str] = []
        self.active: Optional[str] = None

    def _record(self, msg: str):
        log.warning(msg)
        if len(self.errors) < 50:
            self.errors.append(msg)

    def tickers(self) -> Tuple[List[Tuple[str, float]], str]:
        for p in self.providers:
            try:
                t = p.tickers()
                if t:
                    self.active = p.name
                    log.info("Universe dari provider: %s (%d pasangan)", p.name, len(t))
                    return t, p.name
            except Exception as exc:  # noqa: BLE001
                self._record(f"tickers {p.name}: {exc}")
        raise ProviderError("semua provider gagal untuk tickers")

    def _ordered(self) -> List[Provider]:
        return sorted(self.providers, key=lambda p: 0 if p.name == self.active else 1)

    def frames(self, symbol: str, spec: Dict[str, int], now: pd.Timestamp) -> Tuple[Dict[str, pd.DataFrame], str]:
        now_ms = int(now.value // 1_000_000)
        for p in self._ordered():
            try:
                out = {}
                for tf, n in spec.items():
                    df = p.klines(symbol, tf, n + 1, end_ms=now_ms)
                    out[tf] = df[df.index + pd.Timedelta(milliseconds=TF_MS[tf]) <= now]   # hanya candle TERTUTUP
                    if len(out[tf]) < min(30, n // 2):
                        raise ProviderError(f"{p.name}: {symbol} {tf} hanya {len(out[tf])} candle")
                self.used[p.name] = self.used.get(p.name, 0) + 1
                return out, p.name
            except Exception as exc:  # noqa: BLE001
                self._record(f"{symbol} via {p.name}: {exc}")
        raise ProviderError(f"{symbol}: semua provider gagal")

    def candles_1m(self, symbol: str, since: pd.Timestamp, now: pd.Timestamp, limit: int = 6000) -> pd.DataFrame:
        n = int((now - since).total_seconds() // 60) + 5
        now_ms = int(now.value // 1_000_000)
        for p in self._ordered():
            try:
                df = p.klines(symbol, "1m", min(n, limit), end_ms=now_ms)
                return df[df.index + pd.Timedelta(minutes=1) <= now]
            except Exception as exc:  # noqa: BLE001
                self._record(f"1m {symbol} via {p.name}: {exc}")
        raise ProviderError(f"{symbol}: 1m gagal di semua provider")
