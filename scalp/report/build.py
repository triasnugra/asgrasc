"""Rakit folder site/ (GitHub Pages): index.html + data/*.json. Tidak butuh build step."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ..tracker.store import Ledger
from .performance import merge, performance


def build(data_dir: str = "data", site_dir: str = "site", index: str = "index.html") -> Path:
    data, site = Path(data_dir), Path(site_dir)
    if site.exists():
        shutil.rmtree(site)
    (site / "data").mkdir(parents=True)
    if not Path(index).exists():
        raise FileNotFoundError("index.html tidak ditemukan di root repo")
    shutil.copy(index, site / "index.html")
    (site / ".nojekyll").write_text("")
    for name in ("latest.json",):
        if (data / name).exists():
            shutil.copy(data / name, site / "data" / name)
    if (data / "charts").exists():
        shutil.copytree(data / "charts", site / "data" / "charts")
    led = Ledger(data)
    recs = merge(led.state())
    (site / "data" / "signals.json").write_text(json.dumps(recs, ensure_ascii=False, default=str), encoding="utf-8")
    (site / "data" / "performance.json").write_text(json.dumps(performance(recs), ensure_ascii=False, default=str), encoding="utf-8")
    bt = data / "backtest" / "summary.json"
    if bt.exists():
        shutil.copy(bt, site / "data" / "backtest.json")
    return site


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--site-dir", default="site")
    a = ap.parse_args()
    print("Situs dibangun di:", build(a.data_dir, a.site_dir))
