from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
import math
import warnings
import numpy as np
import pandas as pd

from .grid_strategy import build_grid, profitable_step
from .models import Cycle, InstrumentSpec, Order, Position


class Backtester:
    def __init__(self, cfg: dict, spec: InstrumentSpec, mode: str = "high_first"):
        if mode not in {"high_first", "low_first", "conservative"}:
            raise ValueError(f"Unknown execution model: {mode}")
        self.cfg, self.spec, self.mode = cfg, spec, mode
        self.initial = float(cfg["trading"]["initial_capital"])
        self.capital = self.initial
        self.leverage = float(cfg["trading"]["leverage"])
        self.base_notional = float(cfg["trading"]["order_notional"])
        self.notional = self.base_notional
        self.reinvest = bool(cfg["trading"].get("reinvest", False))
        self.cycle_notionals: list[float] = []
        self.maker = float(cfg["backtest"]["maker_fee"])
        self.taker = float(cfg["backtest"]["taker_fee"])
        self.slippage = float(cfg["backtest"]["slippage_pct"]) / 100
        self.funding_enabled = bool(cfg["backtest"].get("funding_enabled", True))
        self.analysis_timeframe = str(cfg["grid"].get("analysis_timeframe", cfg.get("data", {}).get("timeframe", "5m")))
        self.analysis_minutes = {"5m": 5, "15m": 15, "1h": 60}[self.analysis_timeframe]
        legacy_lookback = int(cfg["grid"].get("lookback_candles", 288))
        self.lookback_hours = float(cfg["grid"].get("lookback_hours", legacy_lookback * self.analysis_minutes / 60))
        self.lookback = max(1, round(self.lookback_hours * 60 / self.analysis_minutes))
        self.grid_count = int(cfg["grid"]["grid_count"])
        self.cooldown = int(cfg["grid"].get("cooldown_minutes", cfg["grid"].get("cooldown_candles", 0)))
        self.boundary_extension_pct = float(cfg["grid"].get("boundary_extension_pct", 0))
        self.positions: dict[int, Position] = {}
        self.entry_orders: dict[int, Order] = {}
        self.exit_orders: dict[int, Order] = {}
        self.cycles: list[Cycle] = []
        self.trades: list[dict] = []
        self.equity_rows: list[dict] = []
        self.current: Cycle | None = None
        self.next_pid = 1
        self.realized_cycle = 0.0
        self.fees = 0.0
        self.funding_total = 0.0
        self.funding_ledger: list[dict] = []
        self.grid_pnl = 0.0
        self.breakout_pnl = 0.0
        self.grid_gross_pnl = 0.0
        self.breakout_gross_pnl = 0.0
        self.max_positions = 0
        self.max_utilization = 0.0
        self.breakouts = defaultdict(int)
        self.funding_events: dict[pd.Timestamp, float] = {}
        self.execution_decisions: list[dict] = []

    def _qty(self, price: float) -> float:
        unit = self.spec.ct_val * price if self.spec.ct_type == "linear" else self.spec.ct_val
        raw = self.notional / unit if unit else 0
        qty = math.floor(raw / self.spec.lot_sz + 1e-10) * self.spec.lot_sz
        return float(qty) if qty >= self.spec.min_sz else 0.0

    def _base_qty(self, qty: float, price: float) -> float:
        return qty * self.spec.ct_val if self.spec.ct_type == "linear" else qty * self.spec.ct_val / price

    def _notional_at(self, qty: float, price: float) -> float:
        return qty * self.spec.ct_val * price if self.spec.ct_type == "linear" else qty * self.spec.ct_val

    def _unrealized(self, price: float) -> float:
        result = 0.0
        for p in self.positions.values():
            delta = price - p.entry_price
            result += (delta if p.side == "long" else -delta) * self._base_qty(p.qty, p.entry_price)
        return result

    def _reserved(self) -> float:
        return sum(p.margin for p in self.positions.values())

    def _equity(self, price: float) -> float:
        return self.capital + self._unrealized(price)

    def _open(self, order: Order, timestamp: pd.Timestamp, raw_price: float) -> None:
        if timestamp <= order.created_at and order.created_at != timestamp:
            return
        if order.role == "entry":
            notional = self._notional_at(order.qty, raw_price)
            margin = notional / self.leverage
            fee = notional * self.maker
            if self._equity(raw_price) - self._reserved() < margin + fee:
                self.execution_decisions.append({"timestamp": timestamp, "event": "rejected_insufficient_capital", "level": order.level_index})
                return
            self.capital -= fee
            self.fees += fee
            self.current.pnl -= fee
            pos = Position(self.next_pid, order.side, order.level_index, timestamp, raw_price, order.qty, margin, fee, cycle_id=self.current.cycle_id)
            self.next_pid += 1
            self.positions[pos.position_id] = pos
            self.current.positions[pos.position_id] = pos
            self.max_positions = max(self.max_positions, len(self.positions))
            self.current.trades += 0
            target_index = order.level_index + (1 if order.side == "long" else -1)
            target = self.current.levels[target_index]
            self.exit_orders[pos.position_id] = Order(order.level_index, order.side, target, order.qty, timestamp, "exit", pos.position_id)
            self.entry_orders.pop(order.level_index, None)
        else:
            pos = self.positions.get(order.position_id)
            if pos is None:
                return
            exit_notional = self._notional_at(pos.qty, raw_price)
            fee = exit_notional * self.maker
            gross = (raw_price - pos.entry_price) * self._base_qty(pos.qty, pos.entry_price) * (1 if pos.side == "long" else -1)
            pnl = gross - fee
            self.capital += gross - fee
            self.fees += fee
            net = pnl - pos.entry_fee + pos.funding
            self.grid_pnl += pnl - pos.entry_fee + pos.funding
            self.grid_gross_pnl += gross
            self.current.pnl += pnl - pos.entry_fee + pos.funding
            self.current.trades += 1
            self.trades.append({"cycle_id": pos.cycle_id, "position_id": pos.position_id, "side": pos.side, "entry_time": pos.entry_time, "exit_time": timestamp, "entry_level": pos.entry_level, "entry_price": pos.entry_price, "exit_price": raw_price, "contracts": pos.qty, "gross_pnl": gross, "entry_fee": pos.entry_fee, "exit_fee": fee, "funding": pos.funding, "net_pnl": net, "exit_type": "grid"})
            self.positions.pop(pos.position_id)
            self.exit_orders.pop(pos.position_id, None)
            qty = self._qty(raw_price)
            if qty:
                self.entry_orders[pos.entry_level] = Order(pos.entry_level, pos.side, self.current.levels[pos.entry_level], qty, timestamp)

    def _path(self, candle: pd.Series, positions_snapshot: int) -> list[float]:
        o, h, l, c = map(float, [candle.open, candle.high, candle.low, candle.close])
        if self.mode == "high_first":
            return [o, h, l, c]
        if self.mode == "low_first":
            return [o, l, h, c]
        # A conservative OHLC-only ordering visits the adverse extreme first for the current book.
        longs = sum(p.side == "long" for p in self.positions.values())
        shorts = positions_snapshot - longs
        if longs > shorts:
            return [o, l, h, c]
        return [o, h, l, c]

    def _close_breakout(self, timestamp: pd.Timestamp, raw_price: float, reason: str) -> None:
        if self.current is None:
            return
        self.entry_orders.clear(); self.exit_orders.clear()
        for pos in list(self.positions.values()):
            px = raw_price * (1 - self.slippage if pos.side == "long" else 1 + self.slippage)
            notional = self._notional_at(pos.qty, px)
            fee = notional * self.taker
            gross = (px - pos.entry_price) * self._base_qty(pos.qty, pos.entry_price) * (1 if pos.side == "long" else -1)
            self.capital += gross - fee
            net = gross - fee - pos.entry_fee + pos.funding
            self.fees += fee
            self.funding_total += 0
            self.breakout_pnl += gross - fee - pos.entry_fee + pos.funding
            self.breakout_gross_pnl += gross
            self.current.pnl += gross - fee - pos.entry_fee + pos.funding
            self.current.trades += 1
            self.trades.append({"cycle_id": pos.cycle_id, "position_id": pos.position_id, "side": pos.side, "entry_time": pos.entry_time, "exit_time": timestamp, "entry_level": pos.entry_level, "entry_price": pos.entry_price, "exit_price": px, "contracts": pos.qty, "gross_pnl": gross, "entry_fee": pos.entry_fee, "exit_fee": fee, "funding": pos.funding, "net_pnl": net, "exit_type": "breakout"})
            self.positions.pop(pos.position_id)
        self.current.end_time = timestamp
        self.current.exit_reason = reason
        self.current = None
        self.breakouts[reason] += 1

    def _execute_segment(self, start: float, end: float, timestamp: pd.Timestamp) -> bool:
        if start == end or self.current is None:
            return False
        direction = 1 if end > start else -1
        while self.current:
            if direction > 0 and end > self.current.upper and start >= self.current.upper:
                self._close_breakout(timestamp, self.current.upper, "upper")
                return True
            if direction < 0 and end < self.current.lower and start <= self.current.lower:
                self._close_breakout(timestamp, self.current.lower, "lower")
                return True
            segment_end = min(end, self.current.upper) if direction > 0 else max(end, self.current.lower)
            candidates: list[tuple[float, Order]] = []
            for order in list(self.entry_orders.values()) + list(self.exit_orders.values()):
                if order.created_at > timestamp:
                    continue
                if direction > 0 and start < order.price <= segment_end:
                    candidates.append((order.price, order))
                elif direction < 0 and segment_end <= order.price < start:
                    candidates.append((order.price, order))
            if not candidates:
                if direction > 0 and end > self.current.upper:
                    self._close_breakout(timestamp, self.current.upper, "upper"); return True
                if direction < 0 and end < self.current.lower:
                    self._close_breakout(timestamp, self.current.lower, "lower"); return True
                return False
            px = min(x[0] for x in candidates) if direction > 0 else max(x[0] for x in candidates)
            # Resolve all resting orders at one level before moving beyond that price.
            same_level = [order for level, order in candidates if level == px]
            for order in same_level:
                if self.current is None:
                    return True
                is_live = self.entry_orders.get(order.level_index) is order if order.role == "entry" else self.exit_orders.get(order.position_id) is order
                if is_live:
                    self._open(order, timestamp, px)
            # Move the cursor to the fill; newly created exits can only fill on a later segment.
            start = px
        return False

    def _execute_gap(self, previous_close: float | None, open_price: float, timestamp: pd.Timestamp) -> None:
        if self.current is None or previous_close is None or open_price == previous_close:
            return
        direction = 1 if open_price > previous_close else -1
        candidates = []
        for order in list(self.entry_orders.values()) + list(self.exit_orders.values()):
            if order.created_at >= timestamp:
                continue
            if direction > 0 and previous_close < order.price <= open_price:
                candidates.append(order)
            elif direction < 0 and open_price <= order.price < previous_close:
                candidates.append(order)
        candidates.sort(key=lambda o: o.price, reverse=direction < 0)
        for order in candidates:
            if self.current is None:
                break
            # A marketable resting limit fills at the opening price in a gap-through.
            self._open(order, timestamp, open_price)
            if order.role == "entry" and self.entry_orders.get(order.level_index) is order:
                self.entry_orders.pop(order.level_index, None)

    def run(self, candles_5m: pd.DataFrame, candles_1m: pd.DataFrame, funding: pd.DataFrame | None = None) -> dict:
        five = candles_5m.copy().sort_values("timestamp").reset_index(drop=True)
        one = candles_1m.copy().sort_values("timestamp").reset_index(drop=True)
        if five.empty or one.empty:
            raise ValueError("Both 5m and 1m candle data are required")
        five["timestamp"] = pd.to_datetime(five.timestamp, utc=True)
        one["timestamp"] = pd.to_datetime(one.timestamp, utc=True)
        funding_lookup = {}
        if funding is not None and not funding.empty:
            funding = funding.copy(); funding["timestamp"] = pd.to_datetime(funding.timestamp, utc=True)
            funding_lookup = {r.timestamp: float(r.fundingRate) for r in funding.itertuples()}
        self.funding_records = len(funding_lookup)
        self.funding_coverage_start = min(funding_lookup).isoformat() if funding_lookup else None
        self.funding_coverage_end = max(funding_lookup).isoformat() if funding_lookup else None
        funded = set()
        cooldown_until = None
        previous_close = None
        for candle in one.itertuples(index=False):
            ts = candle.timestamp
            price_open = float(candle.open)
            # Apply timestamped funding before the price path at that instant.
            if self.funding_enabled and ts in funding_lookup and ts not in funded:
                rate = funding_lookup[ts]
                for p in self.positions.values():
                    amount = self._notional_at(p.qty, price_open) * rate * (1 if p.side == "long" else -1)
                    self.capital -= amount
                    p.funding -= amount
                    self.funding_total -= amount
                    self.funding_ledger.append({"timestamp": ts, "amount": -amount})
                funded.add(ts)
            if self.current is None and (cooldown_until is None or ts >= cooldown_until):
                history = five[five.timestamp + pd.Timedelta(self.analysis_minutes, unit="min") <= ts].tail(self.lookback)
                if len(history) == self.lookback:
                    if self.reinvest:
                        self.notional = self.base_notional * max(self.capital, 0) / self.initial
                    lower, upper, step, levels = build_grid(history, self.lookback, self.grid_count, self.boundary_extension_pct)
                    tick = self.spec.tick_sz
                    levels = [round(round(level / tick) * tick, 12) for level in levels]
                    if any(b <= a for a, b in zip(levels, levels[1:])):
                        previous_close = float(candle.close)
                        continue
                    lower, upper = levels[0], levels[-1]
                    step = (upper - lower) / self.grid_count
                    qty = self._qty(price_open)
                    if qty and profitable_step(step, price_open, self._base_qty(qty, price_open), self.maker, self.slippage):
                        self.cycle_notionals.append(self.notional)
                        cycle = Cycle(len(self.cycles) + 1, ts, lower, upper, step, levels)
                        self.cycles.append(cycle); self.current = cycle; self.realized_cycle = 0
                        for level in levels:
                            if level < price_open:
                                ix = levels.index(level)
                                self.entry_orders[ix] = Order(ix, "long", level, qty, ts)
                            elif level > price_open:
                                ix = levels.index(level)
                                self.entry_orders[ix] = Order(ix, "short", level, qty, ts)
            if self.current:
                # A gap beyond a cycle boundary takes precedence over resting orders crossed on the way.
                if price_open >= self.current.upper:
                    self._close_breakout(ts, price_open, "upper")
                    cooldown_until = ts + pd.Timedelta(self.cooldown, unit="min")
                elif price_open <= self.current.lower:
                    self._close_breakout(ts, price_open, "lower")
                    cooldown_until = ts + pd.Timedelta(self.cooldown, unit="min")
                else:
                    self._execute_gap(previous_close, price_open, ts)
            if self.current:
                path = self._path(pd.Series({"open": candle.open, "high": candle.high, "low": candle.low, "close": candle.close}), len(self.positions))
                for a, b in zip(path, path[1:]):
                    if self._execute_segment(a, b, ts):
                        cooldown_until = ts + pd.Timedelta(self.cooldown, unit="min")
                        break
            mark = float(candle.close)
            reserved = self._reserved()
            equity = self._equity(mark)
            self.max_utilization = max(self.max_utilization, reserved / equity if equity > 0 else 0)
            self.equity_rows.append({"timestamp": ts, "equity": equity, "cash": self.capital, "unrealized_pnl": self._unrealized(mark), "reserved_margin": reserved, "available_equity": equity - reserved})
            previous_close = mark
        if self.current:
            last = one.iloc[-1]
            if self.positions:
                self._close_breakout(last.timestamp, float(last.close), "end_of_test")
            else:
                self.current.end_time = last.timestamp
                self.current.exit_reason = "end_of_test"
                self.current = None
            if self.cycles:
                self.cycles[-1].exit_reason = "end_of_test"
        # Include final cash/equity after forced close.
        if self.equity_rows:
            self.equity_rows[-1]["equity"] = self.capital
            self.equity_rows[-1]["cash"] = self.capital
            self.equity_rows[-1]["unrealized_pnl"] = 0.0
        return self.result()

    def result(self) -> dict:
        trades = pd.DataFrame(self.trades)
        eq = pd.DataFrame(self.equity_rows)
        if trades.empty:
            win_rate, gp, gl, pf = 0.0, 0.0, 0.0, 0.0
            long_count = short_count = 0
        else:
            win_rate = float((trades.net_pnl > 0).mean())
            gp = float(trades.loc[trades.gross_pnl > 0, "gross_pnl"].sum())
            gl = float(trades.loc[trades.gross_pnl < 0, "gross_pnl"].sum())
            pf = gp / abs(gl) if gl else (float("inf") if gp else 0.0)
            long_count = int((trades.side == "long").sum()); short_count = int((trades.side == "short").sum())
        cycles = pd.DataFrame([{"cycle_id": c.cycle_id, "start_time": c.start_time, "end_time": c.end_time, "lower": c.lower, "upper": c.upper, "step": c.step, "exit_reason": c.exit_reason, "pnl": c.pnl, "trade_count": c.trades} for c in self.cycles])
        cycle_win = float((cycles.pnl > 0).mean()) if not cycles.empty else 0.0
        avg_cycle_hours = 0.0
        if not cycles.empty and cycles.end_time.notna().any():
            duration = pd.to_datetime(cycles.end_time, utc=True).sub(pd.to_datetime(cycles.start_time, utc=True)).dt.total_seconds() / 3600
            avg_cycle_hours = float(duration.mean())
        breakout_cycle_ids = cycles.loc[cycles.exit_reason.isin(["upper", "lower"]), "cycle_id"] if not cycles.empty else pd.Series(dtype=int)
        if not trades.empty:
            winning_grid = trades[(trades.exit_type == "grid") & (trades.net_pnl > 0)]
            profitable_grid_trades_before_breakout = winning_grid[winning_grid.cycle_id.isin(breakout_cycle_ids)]
            counts = profitable_grid_trades_before_breakout.groupby("cycle_id").size()
            avg_winning_grid_trades_before_breakout = float(counts.reindex(breakout_cycle_ids, fill_value=0).mean()) if len(breakout_cycle_ids) else 0.0
            forced = trades[trades.exit_type == "breakout"]
            breakout_loss_total = float(forced.loc[forced.net_pnl < 0, "net_pnl"].sum())
            breakout_profit_total = float(forced.loc[forced.net_pnl > 0, "net_pnl"].sum())
            grid_wins_total = float(winning_grid.net_pnl.sum())
        else:
            avg_winning_grid_trades_before_breakout = breakout_loss_total = breakout_profit_total = grid_wins_total = 0.0
        if not eq.empty:
            eq["peak"] = eq.equity.cummax()
            eq["drawdown"] = eq.equity / eq.peak - 1
            daily = eq.assign(day=pd.to_datetime(eq.timestamp, utc=True).dt.floor("D")).groupby("day").equity.last().pct_change().dropna()
            sharpe = float(daily.mean() / daily.std(ddof=1) * np.sqrt(365)) if len(daily) > 1 and daily.std(ddof=1) else 0.0
            max_dd = float(eq.drawdown.min())
        else:
            max_dd = sharpe = 0.0
        return {"initial_capital": self.initial, "final_capital": self.capital, "net_pnl": self.capital - self.initial, "return_pct": (self.capital / self.initial - 1) * 100, "gross_profit": gp, "gross_loss": gl, "profit_factor": pf, "max_drawdown_pct": max_dd * 100, "sharpe_daily": sharpe, "win_rate_trades_pct": win_rate * 100, "win_rate_cycles_pct": cycle_win * 100, "trade_count": len(trades), "long_trades": long_count, "short_trades": short_count, "cycle_count": len(self.cycles), "upper_breakouts": self.breakouts["upper"], "lower_breakouts": self.breakouts["lower"], "fees_total": self.fees, "funding_total": self.funding_total, "funding_records": getattr(self, "funding_records", 0), "funding_coverage_start": getattr(self, "funding_coverage_start", None), "funding_coverage_end": getattr(self, "funding_coverage_end", None), "grid_pnl": self.grid_pnl, "grid_gross_pnl": self.grid_gross_pnl, "grid_wins_total": grid_wins_total, "breakout_pnl": self.breakout_pnl, "breakout_gross_pnl": self.breakout_gross_pnl, "breakout_loss_total": breakout_loss_total, "breakout_profit_total": breakout_profit_total, "avg_profitable_grid_trades_before_breakout": avg_winning_grid_trades_before_breakout, "avg_cycle_hours": avg_cycle_hours, "avg_cycle_minutes": avg_cycle_hours * 60, "max_open_positions": self.max_positions, "max_capital_utilization_pct": self.max_utilization * 100, "analysis_timeframe": self.analysis_timeframe, "lookback_hours": self.lookback_hours, "grid_count": self.grid_count, "boundary_extension_pct": self.boundary_extension_pct, "cooldown_minutes": self.cooldown, "reinvest": self.reinvest, "first_cycle_order_notional": self.cycle_notionals[0] if self.cycle_notionals else 0.0, "last_cycle_order_notional": self.cycle_notionals[-1] if self.cycle_notionals else 0.0, "trades": self.trades, "cycles": cycles.to_dict("records"), "equity": self.equity_rows}
