"""Backtest walk-forward: replay per jam memakai KODE YANG SAMA dengan live (analyze_symbol, apply_gate, simulate 1m).
Tanpa lookahead: pada tiap titik waktu mesin hanya melihat candle yang SUDAH tertutup. Parameter TIDAK disetel di sini.
Jalankan: python -m scalp.backtest.run --days 30 [--demo] [--sensitivity]"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ..config import config_hash, load_config, with_overrides
from ..core.bias import market_bias
from ..core.gate import apply_gate
from ..core.pipeline import analyze_symbol
from ..data.fixture import FixtureProvider, demo_data
from ..data.providers import TF_MS, DataHub
from ..data.universe import build_universe
from ..logging_setup import setup_logging
from ..report.performance import CLOSED, performance
from ..stats import compute_stats
from ..tracker.evaluator import simulate

log = logging.getLogger("scalp.backtest")
SENS = {"scoring.min_score": [5.0, 6.0], "risk.sl_buffer_atr": [0.15, 0.5], "triggers.entry_tol_pct": [0.1, 0.35], "risk.min_rr": [1.3, 2.0]}


def asof_slice(df: pd.DataFrame, tf: str, t: pd.Timestamp, n: int) -> pd.DataFrame:
    k = df.index.searchsorted(t - pd.Timedelta(milliseconds=TF_MS[tf]), side="right")
    return df.iloc[max(0, k - n):k]


def replay(cfg: Dict[str, Any], frames: Dict[str, Dict[str, pd.DataFrame]], c1: Dict[str, pd.DataFrame],
           times: List[pd.Timestamp]) -> List[Dict[str, Any]]:
    chash = config_hash(cfg)
    spec = cfg["candles"]
    state: List[tuple] = []
    for t in times:
        view = {s: {tf: asof_slice(fr[tf], tf, t, spec[tf]) for tf in spec} for s, fr in frames.items()}
        view = {s: v for s, v in view.items() if all(len(v[tf]) >= 60 for tf in v if tf != "1d") and len(v["1d"]) >= 8}
        btc = market_bias(view["BTCUSDT"], cfg) if "BTCUSDT" in view else None
        cands: List[Dict[str, Any]] = []
        for s, v in view.items():
            try:
                cands += analyze_symbol(s, v, btc, cfg, t, chash)["signals"]
            except Exception as exc:  # noqa: BLE001
                log.warning("%s @%s: %s", s, t, exc)
        ok, _ = apply_gate(cands, state, cfg, t)
        for sg in ok:
            state.append((sg, simulate(sg, c1[sg["symbol"]], cfg)))     # hasil memakai masa depan, tetapi gate hanya memakai end_time
    return [{**s, **o} for s, o in state]


def _brief(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    cl = [r for r in records if r.get("status") in CLOSED and r.get("r") is not None]
    st = compute_stats([r["r"] for r in cl], [pd.Timestamp(r["asof"]) for r in cl])
    return {k: st.get(k) for k in ("n", "win_rate", "avg_r", "profit_factor", "total_r", "max_drawdown_r", "daily_ci_low", "daily_ci_high", "status")}


def folds(records: List[Dict[str, Any]], k: int = 3) -> Dict[str, Any]:
    cl = sorted([r for r in records if r.get("status") in CLOSED], key=lambda r: r["asof"])
    if not cl:
        return {}
    t0, t1 = pd.Timestamp(cl[0]["asof"]), pd.Timestamp(cl[-1]["asof"])
    span = (t1 - t0) / k
    out = {f"fold_{i + 1}": _brief([r for r in cl if t0 + span * i <= pd.Timestamp(r["asof"]) <= t0 + span * (i + 1)]) for i in range(k)}
    cut = t0 + (t1 - t0) * 0.6
    out["in_sample_60"] = _brief([r for r in cl if pd.Timestamp(r["asof"]) <= cut])
    out["out_of_sample_40"] = _brief([r for r in cl if pd.Timestamp(r["asof"]) > cut])
    return out


def run(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="data/backtest")
    ap.add_argument("--days", type=int, default=0)
    ap.add_argument("--step-hours", type=int, default=0)
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--sensitivity", action="store_true")
    a = ap.parse_args(argv)
    setup_logging(os.getenv("LOG_LEVEL", "INFO"))
    cfg = load_config(a.config)
    bc = cfg["backtest"]
    days, step, top = a.days or bc["days"], a.step_hours or bc["step_hours"], a.top or bc["top_n"]
    t0 = time.time()
    if a.demo:
        syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT"]
        fx = demo_data(syms, days=days + 30)
        hub = DataHub(cfg["data"], providers=[FixtureProvider(fx)])
        now = fx["BTCUSDT"].index[-1] + pd.Timedelta(minutes=1)
    else:
        hub = DataHub(cfg["data"])
        now = pd.Timestamp.now(tz="UTC").floor("h")
    tick, prov = hub.tickers()
    ucfg = {**cfg["universe"], "top_n": top}
    symbols = build_universe(tick, ucfg)
    spec = {"15m": days * 96 + cfg["candles"]["15m"] + 20, "1h": days * 24 + cfg["candles"]["1h"] + 10,
            "4h": days * 6 + cfg["candles"]["4h"] + 10, "1d": days + cfg["candles"]["1d"] + 5}
    frames, c1 = {}, {}
    for s in symbols:
        try:
            frames[s], _ = hub.frames(s, spec, now)
            c1[s] = hub.candles_1m(s, now - pd.Timedelta(days=days + 2), now, limit=(days + 2) * 1440 + 10)
        except Exception as exc:  # noqa: BLE001
            log.warning("lewati %s: %s", s, exc)
            frames.pop(s, None)
    start = now - pd.Timedelta(days=days)
    end = now - pd.Timedelta(hours=cfg["gate"]["max_hold_hours"] / 3)     # sisakan ruang evaluasi
    times = list(pd.date_range(start.ceil("h"), end, freq=f"{step}h"))
    log.info("Backtest %d koin, %d titik waktu, provider %s", len(frames), len(times), prov)
    recs = replay(cfg, frames, c1, times)
    perf = performance([dict(r) for r in recs])
    summary: Dict[str, Any] = {
        "generated": now.isoformat(), "demo": a.demo, "days": days, "step_hours": step, "symbols": list(frames),
        "period": [str(times[0]), str(times[-1])] if times else [], "config_hash": config_hash(cfg), "provider": prov,
        "performance": {k: v for k, v in perf.items() if k != "equity"}, "equity": perf["equity"][::max(1, len(perf["equity"]) // 300)],
        "walk_forward": folds(recs),
        "notes": ["Parameter tidak disetel pada data ini; bagian in-sample/out-of-sample hanya pembagian waktu untuk melihat konsistensi.",
                  "Backtest bukan bukti edge: sampel kecil, sinyal berkorelasi, regime pasar tunggal.",
                  "Evaluasi memakai candle 1 menit; SL/TP dalam candle yang sama dihitung SL dan ditandai ambiguous."],
    }
    if a.sensitivity:
        sens = {}
        for path, vals in SENS.items():
            for v in vals:
                r = replay(with_overrides(cfg, {path: v}), frames, c1, times)
                sens[f"{path}={v}"] = _brief(r)
        summary["sensitivity"] = {"base": _brief(recs), **sens}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keep = ("id", "asof", "symbol", "direction", "trigger", "grade", "score", "entry", "stop", "tp1", "tp2", "status", "r", "fill_time", "end_time", "ambiguous", "reason")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (out / "trades.json").write_text(json.dumps([{k: r.get(k) for k in keep} for r in recs], ensure_ascii=False, default=str), encoding="utf-8")
    log.info("Backtest selesai %.0fs: %d sinyal, %d tertutup", time.time() - t0, len(recs), perf["stats"].get("n", 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
