"""Run live: universe -> data -> analisis -> gerbang -> ledger -> evaluasi 1m -> data/latest.json.
Jalankan: python -m scalp.main [--demo] [--symbols BTCUSDT,ETHUSDT]"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .config import config_hash, load_config
from .core.bias import market_bias
from .core.gate import apply_gate, is_active
from .core.pipeline import analyze_symbol
from .data.fixture import FixtureProvider, demo_data
from .data.providers import DataHub, ProviderError
from .data.universe import build_universe
from .logging_setup import setup_logging
from .tracker.evaluator import update_outcomes
from .tracker.store import Ledger, validate_signal

log = logging.getLogger("scalp.main")


def _chart(frames: Dict[str, pd.DataFrame], res: Dict[str, Any], sigs: List[Dict[str, Any]]) -> Dict[str, Any]:
    def pack(df, n):
        d = df.tail(n)
        return [[int(t.timestamp()), round(r.open, 8), round(r.high, 8), round(r.low, 8), round(r.close, 8)] for t, r in d.iterrows()]
    return {"symbol": res["symbol"], "display": res["display"], "h1": pack(frames["1h"], 160), "m15": pack(frames["15m"], 200),
            "range_h1": res["range_h1"], "range_h4": res["range_h4"], "levels": res["levels"], "signals": sigs, "watch": res["watch"],
            "rejected": res["rejected"], "bias": res["bias"], "monday": res["monday"]}


def run(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--demo", action="store_true", help="data sintetis; TIDAK menulis ledger")
    ap.add_argument("--symbols", default="")
    a = ap.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    setup_logging(os.getenv("LOG_LEVEL", "INFO"))
    cfg = load_config(a.config)
    chash = config_hash(cfg)
    t0 = time.time()
    data_dir = Path(a.data_dir if not a.demo else a.data_dir + "/_demo")
    if a.demo:
        syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT"]
        fx = demo_data(syms)
        hub = DataHub(cfg["data"], providers=[FixtureProvider(fx)])
        now = fx["BTCUSDT"].index[-1] + pd.Timedelta(minutes=1)
    else:
        hub = DataHub(cfg["data"])
        now = pd.Timestamp.now(tz="UTC").floor("min")
    errors: List[str] = []
    try:
        tick, prov = hub.tickers()
        symbols = build_universe(tick, cfg["universe"])
    except ProviderError as exc:
        log.error("Universe gagal: %s", exc)
        symbols, prov = [], "-"
        errors.append(str(exc))
    if a.symbols:
        symbols = [s.strip().upper() for s in a.symbols.split(",") if s.strip()]
    log.info("Universe %d koin dari %s", len(symbols), prov)
    spec = {tf: n for tf, n in cfg["candles"].items()}
    frames: Dict[str, Dict[str, pd.DataFrame]] = {}
    skipped: List[str] = []
    deadline = t0 + cfg["data"]["max_run_seconds"]
    with ThreadPoolExecutor(max_workers=int(cfg["data"]["workers"])) as ex:
        futs = {ex.submit(hub.frames, s, spec, now): s for s in symbols}
        for f in as_completed(futs):
            s = futs[f]
            try:
                frames[s] = f.result()[0]
            except Exception as exc:  # noqa: BLE001
                skipped.append(s)
                errors.append(f"{s}: {exc}")
            if time.time() > deadline:
                log.warning("Anggaran waktu habis; sisa koin dilewati")
                break
    btc_bias = market_bias(frames["BTCUSDT"], cfg) if "BTCUSDT" in frames else None
    results: Dict[str, Dict[str, Any]] = {}
    for s, fr in frames.items():
        try:
            results[s] = analyze_symbol(s, fr, btc_bias, cfg, now, chash)
        except Exception as exc:  # noqa: BLE001
            log.exception("analisis %s gagal", s)
            skipped.append(s)
            errors.append(f"analisis {s}: {exc}")
    ledger = Ledger(data_dir)
    bad_hash = ledger.verify()
    if bad_hash:
        errors.append(f"INTEGRITAS: {len(bad_hash)} sinyal punya parameter yang berubah ({bad_hash[:3]})")
    update_outcomes(ledger, hub, cfg, now)
    cands = [sg for r in results.values() for sg in r["signals"]]
    accepted, rejected = apply_gate(cands, ledger.state(), cfg, now)
    invalid = 0
    for sg in accepted:
        err = validate_signal(sg)
        if err:
            invalid += 1
            errors.append(f"sinyal {sg.get('id')} ditolak skema: {err}")
            continue
        ledger.append(sg)
    ledger.save()
    state = ledger.state()
    active = [{**s, "outcome_state": o} for s, o in state if is_active(o, now) and (o is None or o.get("status") not in ("EXPIRED", "CANCELED", "INVALID"))]
    watch = [w for r in results.values() for w in r["watch"]]
    watch += [{"type": "DITAHAN", "symbol": r["symbol"], "display": r["display"], "direction": r["direction"], "trigger": r["trigger_label"],
               "score": r["score"], "text": r["reasons"][0], "why_not": [r["gate_reason"]], "level": r["level_name"]} for r in rejected]
    latest = {
        "generated": now.isoformat(), "demo": a.demo, "config_hash": chash,
        "engine": {"provider": prov, "providers_used": hub.used, "symbols_scanned": len(results), "symbols_requested": len(symbols),
                   "skipped": skipped[:30], "errors": (errors + hub.errors)[:30], "duration_s": round(time.time() - t0, 1),
                   "new_signals": len(accepted) - invalid, "gate_rejected": len(rejected), "invalid_rejected": invalid,
                   "ledger_total": len(ledger.signals), "ledger_integrity_ok": not bad_hash},
        "market": {"btc": btc_bias, "weekend": now.weekday() >= 5, "ranging": [r["display"] for r in results.values() if r["range_h1"]][:40],
                   "no_trade_notes": ["Akhir pekan: ambang skor dinaikkan"] if now.weekday() >= 5 else []},
        "active": active, "watch": watch[:80],
        "symbols": [{"symbol": r["symbol"], "display": r["display"], "price": r["price"], "atr_pct": round(r["atr_pct"], 3),
                     "bias": r["bias"]["direction"], "bias_score": r["bias"]["score"], "range_pos": r["range_pos"],
                     "has_range": bool(r["range_h1"]), "n_signals": len(r["signals"])} for r in results.values()],
    }
    out = Path(a.data_dir if not a.demo else str(data_dir))
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest.json").write_text(json.dumps(latest, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "charts").mkdir(exist_ok=True)
    for s, r in results.items():
        sigs = [x for x in active if x["symbol"] == s]
        (out / "charts" / f"{s}.json").write_text(json.dumps(_chart(frames[s], r, sigs), ensure_ascii=False, default=str), encoding="utf-8")
    log.info("Selesai %.1fs: %d koin, %d sinyal baru, %d aktif, %d ditahan gate", time.time() - t0, len(results), len(accepted) - invalid, len(active), len(rejected))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
