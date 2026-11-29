"""Pembentukan universe: Top-N volume USDT dengan filter likuiditas (fungsi murni, mudah diuji)."""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

LEVERAGED = re.compile(r"(\d+[LS]|UP|DOWN|BULL|BEAR)$")


def base_of(sym: str) -> str:
    return sym[:-4] if sym.endswith("USDT") else sym


def build_universe(tickers: List[Tuple[str, float]], ucfg: Dict) -> List[str]:
    stables = set(ucfg.get("stable_bases", []))
    black = set(ucfg.get("blacklist", []))
    white = [w for w in ucfg.get("whitelist", [])]
    ctx = list(ucfg.get("context", []))
    minv = float(ucfg.get("min_quote_volume_usd", 0))
    vol = {s: v for s, v in tickers if s.endswith("USDT")}
    ranked = []
    for s, v in sorted(vol.items(), key=lambda kv: kv[1], reverse=True):
        b = base_of(s)
        if b in stables or s in black or not b or LEVERAGED.search(b) and len(b) > 4:
            continue
        if v < minv:
            continue
        ranked.append(s)
    out: List[str] = []
    for s in ctx + white + ranked[: int(ucfg.get("top_n", 30))]:
        if s in vol and s not in black and s not in out:
            out.append(s)
    return out
