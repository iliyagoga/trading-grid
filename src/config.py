from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Configuration root must be a YAML mapping")
    required = ("data", "trading", "grid", "backtest")
    if any(k not in cfg for k in required):
        raise ValueError(f"Configuration must contain {required}")
    if cfg["trading"]["initial_capital"] <= 0 or cfg["trading"]["order_notional"] <= 0:
        raise ValueError("Capital and order_notional must be positive")
    if cfg["trading"]["leverage"] <= 0 or cfg["grid"]["grid_count"] < 1:
        raise ValueError("Leverage and grid_count must be positive")
    if cfg["grid"]["lookback_candles"] < 1:
        raise ValueError("lookback_candles must be positive")
    return cfg
