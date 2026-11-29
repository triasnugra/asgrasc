"""Loader config.yaml + validasi dasar + hash konfigurasi (untuk jejak audit)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict

import yaml


class ConfigError(Exception):
    pass


REQUIRED = ("data", "timeframes", "candles", "universe", "range", "levels", "triggers", "risk", "scoring", "filters", "gate")


def load_config(path: str | Path = "config.yaml", overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"File konfigurasi tidak ditemukan: {p}")
    try:
        cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML tidak valid: {exc}") from exc
    for k in REQUIRED:
        if k not in cfg:
            raise ConfigError(f"config.yaml: section '{k}' wajib ada")
    prov = os.getenv("ENGINE_PROVIDERS", "").strip()
    if prov:
        cfg["data"]["providers"] = [x.strip() for x in prov.split(",") if x.strip()]
    for dotted, val in (overrides or {}).items():
        set_path(cfg, dotted, val)
    return cfg


def set_path(cfg: Dict[str, Any], dotted: str, val: Any) -> None:
    node = cfg
    keys = dotted.split(".")
    for k in keys[:-1]:
        node = node[k]
    node[keys[-1]] = val


def with_overrides(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(cfg)
    for k, v in overrides.items():
        set_path(out, k, v)
    return out


def config_hash(cfg: Dict[str, Any]) -> str:
    """Hash bagian yang memengaruhi sinyal (bukan pengaturan jaringan)."""
    keep = {k: cfg[k] for k in ("timeframes", "range", "levels", "triggers", "risk", "scoring", "filters", "gate")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:12]
