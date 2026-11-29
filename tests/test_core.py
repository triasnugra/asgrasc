import json
import numpy as np
import pandas as pd
import pytest
from helpers import *  # noqa
from scalp.config import with_overrides
from scalp.core.gate import apply_gate
from scalp.core.pipeline import analyze_symbol
from scalp.core.risk import build_plan, position_size
from scalp.core.structure import detect_range
from scalp.data.indicators import atr, ema, pivots, rsi
from scalp.data.providers import Binance, Bitget, Bybit, Gate, OKX
from scalp.data.universe import build_universe
from scalp.stats import compute_stats
from scalp.tracker.evaluator import simulate
from scalp.tracker.store import Ledger, validate_signal


def test_indicators_basic():
    s = pd.Series(np.arange(1, 60, dtype=float))
    assert ema(s, 10).iloc[-1] < s.iloc[-1]
    assert rsi(s).iloc[-1] > 90
    df = pd.DataFrame({"high": s + 1, "low": s - 1, "close": s, "open": s, "volume": 1.0})
    assert atr(df).iloc[-1] == pytest.approx(2.0, abs=0.2)
    hi, lo = pivots(pd.DataFrame({"high": [1, 2, 5, 2, 1, 2, 1], "low": [1, 2, 3, 2, 0, 2, 1]}), 2, 2)
    assert hi and hi[0][1] == 5


def test_universe_filters():
    t = [("BTCUSDT", 9e9), ("USDCUSDT", 8e9), ("ETHUPUSDT", 7e9), ("SOLUSDT", 6e9), ("LOWUSDT", 1e3), ("XRPUSDT", 5e9), ("BTCUSDC", 9e9)]
    u = build_universe(t, {"top_n": 2, "min_quote_volume_usd": 1e6, "context": ["BTCUSDT"], "stable_bases": ["USDC"], "blacklist": ["XRPUSDT"]})
    assert u == ["BTCUSDT", "SOLUSDT"]


def test_range_detected_in_ranging_data():
    _, fr = to_frames(ranging_base())
    r = detect_range(fr["1h"], CFG["range"])
    assert r and r.touches_h >= 2 and r.touches_l >= 2 and r.low < r.mid < r.high
    assert r.position(r.mid) == "mid" and r.position(r.high - 0.01) == "supply_edge"


def test_trigger_stop_run_short():
    cs, _, _ = cands(sweep_high())
    assert any(c.trigger == "T1_STOP_RUN" and c.direction == "SHORT" for c in cs)


def test_trigger_break_retest_long():
    p, v = breakout_up()
    cs, _, _ = cands(p, v)
    assert any(c.trigger == "T2_BREAK_RETEST" and c.direction == "LONG" for c in cs)


def test_breakout_without_volume_is_not_trigger():
    p, _ = breakout_up()
    cs, _, _ = cands(p, np.full(len(p), 10.0))
    assert not any(c.trigger == "T2_BREAK_RETEST" for c in cs)


def test_trigger_reclaim_long():
    cs, _, _ = cands(reclaim_up())
    assert any(c.trigger == "T3_RECLAIM" and c.direction == "LONG" and c.kind == "level_reclaim" for c in cs)


def test_no_trigger_in_plain_range():
    cs, _, _ = cands(ranging_base())
    assert not [c for c in cs if c.trigger in ("T1_STOP_RUN", "T2_BREAK_RETEST")]


def test_plan_rejects_wide_stop_and_bad_rr():
    cs, fr, lv = cands(sweep_high())
    c = cs[0]
    a1 = float(atr(fr["1h"]).iloc[-1])
    plan, why = build_plan(c, a1, lv, CFG)
    assert plan and plan["stop_pct"] <= CFG["risk"]["max_stop_pct"] and plan["blended_rr"] >= CFG["risk"]["min_rr"]
    assert plan["stop"] > plan["entry"] > plan["tp1"]
    wide = with_overrides(CFG, {"risk.max_stop_pct": 0.5, "risk.min_stop_pct": 0.1})
    assert build_plan(c, a1, lv, wide)[0] is None
    hard = with_overrides(CFG, {"risk.min_rr": 50})
    assert "RR" in build_plan(c, a1, lv, hard)[1]


def test_pipeline_counter_bias_vetoed_and_never_mid_range():
    _, fr = to_frames(sweep_high())
    res = analyze_symbol("TESTUSDT", fr, None, CFG, END)
    assert not res["signals"] and any(w["type"] == "KANDIDAT" for w in res["watch"])
    _, fr2 = to_frames(ranging_base())
    assert not analyze_symbol("TESTUSDT", fr2, None, CFG, END)["signals"]


def test_pipeline_signal_when_not_counter():
    cfg = with_overrides(CFG, {"scoring.bias_counter": 0.0, "scoring.counter_min_rr": 0.0})
    _, fr = to_frames(sweep_high())
    res = analyze_symbol("TESTUSDT", fr, None, cfg, END)
    # bias dari data uji mungkin LONG (counter) -> dengan veto dimatikan harus lolos jika skor cukup
    sc = [s for s in res["signals"]] + res["watch"]
    assert sc


def sig(**kw):
    s = {"id": "a1", "symbol": "BTCUSDT", "direction": "LONG", "trigger": "T1_STOP_RUN", "asof": "2026-11-28T10:00:00+00:00",
         "expires_at": "2026-11-28T16:00:00+00:00", "entry": 100.0, "stop": 98.5, "stop_pct": 1.5, "tp1": 102.0, "tp2": 104.0,
         "tp1_close_pct": 50, "be_stop": 100.1, "status": "ARMED", "score": 6, "grade": "B", "price": 100.5}
    s.update(kw)
    return s


def c1m(rows):
    idx = pd.date_range("2026-11-28 10:00", periods=len(rows), freq="1min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1.0)


def test_eval_full_tp2_with_fee():
    o = simulate(sig(), c1m([(101, 101.2, 100.8, 101), (101, 101, 99.9, 100.5), (100.5, 102.5, 100.4, 102), (102, 104.5, 101.9, 104)]), CFG)
    assert o["status"] == "TP2" and o["r"] == pytest.approx(2.0 - 0.14 / 1.5, abs=1e-3)


def test_eval_sl_ambiguous_same_candle():
    o = simulate(sig(), c1m([(101, 101, 99.9, 100.5), (100.5, 102.5, 98.0, 100)]), CFG)
    assert o["status"] == "SL" and o["ambiguous"] and o["r"] < -1


def test_eval_tp1_then_be():
    o = simulate(sig(), c1m([(101, 101, 99.9, 100.5), (100.5, 102.2, 100.3, 102), (102, 102.1, 100.0, 100.5)]), CFG)
    assert o["status"] == "TP1_BE" and o["r"] > 0


def test_eval_canceled_if_tp1_before_fill():
    o = simulate(sig(), c1m([(101, 102.5, 100.5, 102)]), CFG)
    assert o["status"] == "CANCELED" and o["r"] is None


def test_eval_invalid_and_expired():
    assert simulate(sig(entry=100, price=101), c1m([(101, 101, 97, 98)]), CFG)["status"] in ("SL", "INVALID")
    s = sig(expires_at="2026-11-28T10:05:00+00:00")
    assert simulate(s, c1m([(101, 101.5, 100.5, 101)] * 10), CFG)["status"] == "EXPIRED"


def test_eval_short_symmetry():
    s = sig(direction="SHORT", entry=100, stop=101.5, tp1=98, tp2=96, be_stop=99.9)
    o = simulate(s, c1m([(99, 100.2, 98.9, 99.5), (99.5, 99.6, 95.5, 96), (96, 96.5, 95.5, 96)]), CFG)
    assert o["status"] == "TP2" and o["r"] > 1.5


def test_validate_signal():
    assert validate_signal(sig()) == []
    assert validate_signal(sig(symbol="")) and validate_signal(sig(stop=101)) and validate_signal(sig(asof="bukan-waktu"))
    assert validate_signal(sig(expires_at="2026-11-28T09:00:00+00:00"))


def test_ledger_append_only(tmp_path):
    L = Ledger(tmp_path)
    assert L.append(sig()) and not L.append(sig(entry=999))
    L.set_outcome("a1", {"status": "SL", "r": -1})
    assert not L.set_outcome("a1", {"status": "TP2", "r": 3})        # final tidak boleh ditimpa
    L.save()
    before = (tmp_path / "signals.jsonl").read_text()
    L2 = Ledger(tmp_path); L2.append(sig(id="b2")); L2.save()
    assert (tmp_path / "signals.jsonl").read_text().startswith(before)
    assert L2.verify() == []
    lines = (tmp_path / "signals.jsonl").read_text().splitlines()
    tampered = json.loads(lines[0]); tampered["stop"] = 90.0
    (tmp_path / "signals.jsonl").write_text(json.dumps(tampered) + "\n" + lines[1] + "\n")
    assert Ledger(tmp_path).verify() == ["a1"]


def test_gate_dedup_cap_cooldown():
    now = pd.Timestamp("2026-11-28 12:00", tz="UTC")
    a = sig(id="x1", asof=now.isoformat(), score=7, blended_rr=2)
    ok, bad = apply_gate([a, {**a, "id": "x2"}], [], CFG, now)
    assert len(ok) == 1 and len(bad) == 1
    st = [(sig(id="old", asof=(now - pd.Timedelta(hours=2)).isoformat()), {"status": "SL", "outcome": "SL", "end_time": str(now - pd.Timedelta(hours=1))})]
    ok, bad = apply_gate([sig(id="n1", asof=now.isoformat(), score=7, blended_rr=2, entry=120.0, stop=118, tp1=123, tp2=125)], st, CFG, now)
    assert not ok and "cooldown" in bad[0]["gate_reason"]
    many = [sig(id=f"m{i}", symbol=f"C{i}USDT", asof=now.isoformat(), score=7, blended_rr=2) for i in range(9)]
    ok, _ = apply_gate(many, [], CFG, now)
    assert len(ok) == CFG["gate"]["max_active"]


def test_stats_unverifiable_small_sample():
    st = compute_stats([1.0, -1.0, 2.0, 3.0], [pd.Timestamp("2026-11-01", tz="UTC")] * 4)
    assert st["status"] == "UNVERIFIABLE"


def test_position_size():
    p = position_size(1000, 1.0, 100, 98)
    assert p["risk_usd"] == 10 and p["notional"] == pytest.approx(500) and p["implied_leverage"] == pytest.approx(0.5)


# ---- parser provider dengan payload contoh (bukan koneksi live) ----
class Fake:
    def __init__(self, cls, payload):
        self.p = cls(); self.p._get = lambda path, params=None: payload


def test_provider_parsers():
    row = [1700000000000, "1", "2", "0.5", "1.5", "10", 1700000059999, "15"]
    assert Binance._page(Fake(Binance, [row]).p, "BTCUSDT", "1m", 1, 10).close.iloc[0] == 1.5
    assert Bitget._page(Fake(Bitget, {"data": [["1700000000000", "1", "2", "0.5", "1.5", "10", "15", "15"]]}).p, "BTCUSDT", "1m", 1, 10).high.iloc[0] == 2
    okx = {"data": [["1700000060000", "1", "2", "0.5", "1.5", "10", "1", "1", "1"], ["1700000000000", "1", "2", "0.5", "1.4", "10", "1", "1", "1"]]}
    d = OKX._page(Fake(OKX, okx).p, "BTCUSDT", "1m", 1, 10)
    assert len(d) == 2 and d.index.is_monotonic_increasing
    by = {"result": {"list": [["1700000060000", "1", "2", "0.5", "1.5", "10", "1"], ["1700000000000", "1", "2", "0.5", "1.4", "10", "1"]]}}
    assert Bybit._page(Fake(Bybit, by).p, "BTCUSDT", "1m", 1, 10).index.is_monotonic_increasing
    g = Gate._page(Fake(Gate, [["1700000000", "15", "1.5", "2", "0.5", "1", "10", "true"]]).p, "BTCUSDT", "1m", 1000, 10)
    assert g.open.iloc[0] == 1 and g.close.iloc[0] == 1.5 and g.high.iloc[0] == 2 and g.low.iloc[0] == 0.5
    assert dict(Gate.tickers(Fake(Gate, [{"currency_pair": "BTC_USDT", "quote_volume": "5"}]).p)) == {"BTCUSDT": 5.0}


def test_end_to_end_demo(tmp_path):
    from scalp.main import run
    assert run(["--demo", "--data-dir", str(tmp_path)]) == 0
    assert (tmp_path / "_demo" / "latest.json").exists()
