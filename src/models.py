from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal
import pandas as pd


@dataclass
class InstrumentSpec:
    inst_id: str
    ct_val: float = 1.0
    ct_val_ccy: str = ""
    lot_sz: float = 1.0
    min_sz: float = 1.0
    tick_sz: float = 0.1
    ct_type: str = "linear"

    def contracts(self, notional: float, price: float) -> float:
        unit = self.ct_val * price if self.ct_type == "linear" else self.ct_val
        raw = notional / unit if unit else 0.0
        qty = math.floor(raw / self.lot_sz + 1e-10) * self.lot_sz
        return float(qty) if qty >= self.min_sz else 0.0

    def base_quantity(self, contracts: float) -> float:
        if self.ct_type == "linear":
            return contracts * self.ct_val
        return contracts * self.ct_val / 1.0


@dataclass
class Order:
    level_index: int
    side: Literal["long", "short"]
    price: float
    qty: float
    created_at: pd.Timestamp
    role: Literal["entry", "exit"] = "entry"
    position_id: int | None = None


@dataclass
class Position:
    position_id: int
    side: Literal["long", "short"]
    entry_level: int
    entry_time: pd.Timestamp
    entry_price: float
    qty: float
    margin: float
    entry_fee: float
    funding: float = 0.0
    cycle_id: int = 0


@dataclass
class Cycle:
    cycle_id: int
    start_time: pd.Timestamp
    lower: float
    upper: float
    step: float
    levels: list[float]
    end_time: pd.Timestamp | None = None
    exit_reason: str = ""
    pnl: float = 0.0
    trades: int = 0
    positions: dict[int, Position] = field(default_factory=dict)
