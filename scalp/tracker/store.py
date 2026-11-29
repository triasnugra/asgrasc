"""Ledger APPEND-ONLY: signals.jsonl (hanya menambah baris, tiap baris punya hash parameter) dan
outcomes.json (status per sinyal; status FINAL tidak pernah ditimpa). Tidak ada API untuk mengedit/menghapus sinyal."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ..core.gate import FINAL

IMMUTABLE = ("id", "symbol", "direction", "trigger", "asof", "expires_at", "entry", "stop", "stop_pct", "tp1", "tp2",
             "tp1_close_pct", "be_stop")
REQUIRED = IMMUTABLE + ("status", "score", "grade", "price")


def param_hash(sig: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps({k: sig[k] for k in IMMUTABLE}, sort_keys=True, default=str).encode()).hexdigest()[:16]


def validate_signal(sig: Dict[str, Any]) -> List[str]:
    """Validasi skema sebelum disimpan/ditampilkan: tangkap sinyal INVALID sejak awal."""
    err: List[str] = []
    for k in REQUIRED:
        if sig.get(k) in (None, ""):
            err.append(f"field kosong: {k}")
    if err:
        return err
    if not re.fullmatch(r"[A-Z0-9]{2,20}USDT", str(sig["symbol"])):
        err.append("simbol tidak valid")
    if sig["direction"] not in ("LONG", "SHORT"):
        err.append("arah tidak valid")
    try:
        t0, t1 = pd.Timestamp(sig["asof"]), pd.Timestamp(sig["expires_at"])
        if pd.isna(t0) or pd.isna(t1) or t1 <= t0:
            err.append("waktu tidak valid / kedaluwarsa sebelum dibuat")
    except Exception:  # noqa: BLE001
        err.append("format waktu tidak dikenal")
    nums = {k: sig[k] for k in ("entry", "stop", "tp1", "tp2", "price", "stop_pct", "be_stop", "tp1_close_pct")}
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in nums.values()):
        err.append("harga/angka tidak valid")
        return err
    e, s, t1p, t2p = sig["entry"], sig["stop"], sig["tp1"], sig["tp2"]
    ok = (s < e < t1p <= t2p) if sig["direction"] == "LONG" else (s > e > t1p >= t2p)
    if not ok:
        err.append("urutan SL/entry/TP salah untuk arah ini")
    return err


class Ledger:
    def __init__(self, directory: str | Path = "data"):
        self.dir = Path(directory)
        self.sig_path = self.dir / "signals.jsonl"
        self.out_path = self.dir / "outcomes.json"
        self.signals: List[Dict[str, Any]] = []
        self.outcomes: Dict[str, Dict[str, Any]] = {}
        self._new: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.sig_path.exists():
            for line in self.sig_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.signals.append(json.loads(line))
        if self.out_path.exists():
            self.outcomes = json.loads(self.out_path.read_text(encoding="utf-8"))

    def ids(self) -> set:
        return {s["id"] for s in self.signals}

    def append(self, sig: Dict[str, Any]) -> bool:
        if sig["id"] in self.ids():
            return False
        rec = {**sig, "h": param_hash(sig)}
        self.signals.append(rec)
        self._new.append(rec)
        return True

    def set_outcome(self, sid: str, out: Dict[str, Any]) -> bool:
        cur = self.outcomes.get(sid)
        if cur and cur.get("status") in FINAL:
            return False                       # final tidak boleh diubah
        self.outcomes[sid] = out
        return True

    def state(self) -> List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
        return [(s, self.outcomes.get(s["id"])) for s in self.signals]

    def pending(self) -> List[Dict[str, Any]]:
        return [s for s in self.signals if self.outcomes.get(s["id"], {}).get("status") not in FINAL]

    def verify(self) -> List[str]:
        return [s["id"] for s in self.signals if s.get("h") != param_hash(s)]

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        if self._new:
            with open(self.sig_path, "a", encoding="utf-8") as fh:
                for r in self._new:
                    fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            self._new = []
        self.out_path.write_text(json.dumps(self.outcomes, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
