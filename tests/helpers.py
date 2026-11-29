import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenarios import END, ranging_base, to_frames  # noqa: E402
from scalp.config import load_config  # noqa: E402
from scalp.core.structure import build_levels, detect_range, monday_range  # noqa: E402
from scalp.core.triggers import scan_triggers  # noqa: E402

CFG = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
HI, LO, A = 104.1856, 99.8535, 0.92


def cands(prices, vols=None):
    df, fr = to_frames(prices, vols)
    rng = detect_range(fr["1h"].iloc[:-8], CFG["range"])
    lv = build_levels(fr, detect_range(fr["1h"], CFG["range"]) or rng, detect_range(fr["4h"], CFG["range"], "4h"), monday_range(fr["1d"]), CFG)
    return scan_triggers(fr, lv, CFG), fr, lv


def sweep_high():
    p = np.array(ranging_base(), float)[:-60]
    tail = list(np.linspace(HI - 1.5, HI - 0.05, 28)) + [HI + .6 * A, HI + .3 * A, HI - .05 * A, HI - .15 * A] + list(np.linspace(HI - .2 * A, HI - .35 * A, 28))
    return np.concatenate([p, tail])


def breakout_up():
    base = np.array(ranging_base(), float)
    n = len(base)
    p = base[:-240]
    up = list(np.linspace(HI - 0.3, HI + 2.2, 60))             # jam breakout
    hold = list(np.linspace(HI + 2.2, HI + 2.0, 60))
    back = list(np.linspace(HI + 2.0, HI + 0.12, 90)) + [HI + 0.1] * 30
    prices = np.concatenate([p, up, hold, back])
    vols = np.full(len(prices), 10.0)
    vols[len(p):len(p) + 60] = 80.0
    return prices, vols


def reclaim_up():
    base = np.array(ranging_base(), float)
    p = base[:-560]
    down = list(np.linspace(LO + 0.3, LO - 1.2, 40)) + [LO - 1.2] * 300
    up = list(np.linspace(LO - 1.2, LO + 2.0, 40)) + [LO + 2.0] * 100
    back = list(np.linspace(LO + 2.0, LO + 0.1, 50)) + [LO + 0.1] * 30
    return np.concatenate([p, down, up, back])
