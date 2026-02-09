"""Event-driven futures backtesting engine with bracket orders."""

from __future__ import annotations

import pandas as pd

from src.futures.models import (
    FuturesBacktestResult,
    FuturesContract,
    FuturesPosition,
    FuturesTrade,
)


class FuturesBacktestEngine:
    """
    Bar-by-bar futures backtest engine.

    Features:
    - Entry at next bar open + slippage
    - Stop-loss checked each bar (before target, conservative)
    - Take-profit checked each bar
    - Trailing stop updated each bar based on ATR
    - Configurable commission and slippage
    - Max 1 concurrent position (configurable)
    """

    def __init__(
        self,
        contract: FuturesContract,
        initial_capital: float = 25000.0,
        slippage_ticks: int = 1,
        max_positions: int = 1,
    ):
        self.contract = contract
        self.initial_capital = initial_capital
        self.slippage_ticks = slippage_ticks
        self.max_positions = max_positions

    def run(self, strategy, data: pd.DataFrame) -> FuturesBacktestResult:
        """
        Run backtest on a strategy with historical data.

        Args:
            strategy: FuturesStrategy instance.
            data: DataFrame with open, high, low, close, volume columns,
                  datetime index.

        Returns:
            FuturesBacktestResult with trades, equity curve, drawdown curve.
        """
        # Generate signals (vectorized)
        df = strategy.generate_signals(data.copy())

        equity = self.initial_capital
        position: FuturesPosition | None = None
        trades: list[FuturesTrade] = []
        equity_values: dict = {}
        pending_signal: dict | None = None

        for i in range(len(df)):
            bar = df.iloc[i]
            timestamp = df.index[i]

            # --- Fill pending entry at this bar's open ---
            if pending_signal is not None and position is None:
                position = self._fill_entry(pending_signal, bar, timestamp)
                pending_signal = None

            # --- Check exits on current position ---
            if position is not None:
                trade = self._check_exits(bar, position, timestamp, df, i)
                if trade is not None:
                    equity += trade.pnl
                    trades.append(trade)
                    position = None

            # --- Record equity ---
            mark_to_market = 0.0
            if position is not None:
                if position.direction == "long":
                    mark_to_market = (
                        (bar["close"] - position.entry_price)
                        * position.contracts
                        * self.contract.multiplier
                    )
                else:
                    mark_to_market = (
                        (position.entry_price - bar["close"])
                        * position.contracts
                        * self.contract.multiplier
                    )
            equity_values[timestamp] = equity + mark_to_market

            # --- Update trailing stop ---
            if position is not None:
                self._update_trailing_stop(bar, position, df, i)

            # --- Check for new entry signal (fill on next bar) ---
            if position is None and pending_signal is None:
                signal_val = bar.get("signal", "hold")
                if signal_val in ("buy_long", "sell_short"):
                    pending_signal = {
                        "action": signal_val,
                        "stop": bar.get("stop", 0.0),
                        "target": bar.get("target", 0.0),
                        "trail_atr": bar.get("trail_atr", 0.0),
                        "contracts": bar.get("contracts", 1),
                        "signal_price": bar["close"],
                    }

        # --- Close any open position at last bar ---
        if position is not None:
            last_bar = df.iloc[-1]
            last_ts = df.index[-1]
            trade = self._close_position(
                position, last_bar["close"], last_ts, "eod"
            )
            equity += trade.pnl
            trades.append(trade)
            equity_values[last_ts] = equity

        equity_curve = pd.Series(equity_values)
        peak = equity_curve.expanding().max()
        drawdown_curve = (peak - equity_curve) / peak

        return FuturesBacktestResult(
            initial_capital=self.initial_capital,
            final_value=equity,
            trades=trades,
            equity_curve=equity_curve,
            drawdown_curve=drawdown_curve,
        )

    def _fill_entry(
        self, signal: dict, bar, timestamp
    ) -> FuturesPosition:
        """Fill a pending entry at bar open + slippage."""
        direction = "long" if signal["action"] == "buy_long" else "short"
        fill_price = self._apply_slippage(bar["open"], direction)

        # Recalculate stop/target relative to fill price if needed
        stop_price = signal["stop"]
        target_price = signal["target"]

        return FuturesPosition(
            direction=direction,
            entry_price=fill_price,
            contracts=max(signal["contracts"], 1),
            stop_price=stop_price,
            target_price=target_price,
            trail_stop=stop_price,  # Initially same as stop
            entry_time=timestamp,
        )

    def _check_exits(
        self,
        bar,
        position: FuturesPosition,
        timestamp,
        df: pd.DataFrame,
        bar_idx: int,
    ) -> FuturesTrade | None:
        """Check stop, target, and trailing stop. Stop checked first."""
        # --- Stop-loss check (priority) ---
        trade = self._check_stop(bar, position, timestamp)
        if trade is not None:
            return trade

        # --- Trailing stop check ---
        trade = self._check_trail(bar, position, timestamp)
        if trade is not None:
            return trade

        # --- Target check ---
        trade = self._check_target(bar, position, timestamp)
        if trade is not None:
            return trade

        return None

    def _check_stop(self, bar, position: FuturesPosition, timestamp) -> FuturesTrade | None:
        if position.direction == "long":
            if bar["low"] <= position.stop_price:
                return self._close_position(
                    position, position.stop_price, timestamp, "stop"
                )
        else:
            if bar["high"] >= position.stop_price:
                return self._close_position(
                    position, position.stop_price, timestamp, "stop"
                )
        return None

    def _check_trail(self, bar, position: FuturesPosition, timestamp) -> FuturesTrade | None:
        # Trail stop only matters if it's tighter than the initial stop
        if position.direction == "long":
            if position.trail_stop > position.stop_price and bar["low"] <= position.trail_stop:
                return self._close_position(
                    position, position.trail_stop, timestamp, "trail"
                )
        else:
            if position.trail_stop < position.stop_price and bar["high"] >= position.trail_stop:
                return self._close_position(
                    position, position.trail_stop, timestamp, "trail"
                )
        return None

    def _check_target(self, bar, position: FuturesPosition, timestamp) -> FuturesTrade | None:
        if position.direction == "long":
            if bar["high"] >= position.target_price:
                return self._close_position(
                    position, position.target_price, timestamp, "target"
                )
        else:
            if bar["low"] <= position.target_price:
                return self._close_position(
                    position, position.target_price, timestamp, "target"
                )
        return None

    def _update_trailing_stop(
        self, bar, position: FuturesPosition, df: pd.DataFrame, bar_idx: int
    ) -> None:
        """Move trailing stop if price has moved favorably."""
        trail_atr = bar.get("trail_atr", 0.0)
        if trail_atr <= 0:
            return

        if position.direction == "long":
            new_trail = bar["high"] - trail_atr
            if new_trail > position.trail_stop:
                position.trail_stop = new_trail
        else:
            new_trail = bar["low"] + trail_atr
            if new_trail < position.trail_stop or position.trail_stop <= 0:
                position.trail_stop = new_trail

    def _close_position(
        self,
        position: FuturesPosition,
        exit_price: float,
        timestamp,
        reason: str,
    ) -> FuturesTrade:
        """Close a position and compute P&L."""
        exit_direction = "short" if position.direction == "long" else "long"
        fill_price = self._apply_slippage(exit_price, exit_direction)

        if position.direction == "long":
            raw_pnl = (fill_price - position.entry_price) * position.contracts * self.contract.multiplier
        else:
            raw_pnl = (position.entry_price - fill_price) * position.contracts * self.contract.multiplier

        commission = self.contract.commission_rt * position.contracts
        slippage_cost = (
            self.slippage_ticks * self.contract.tick_value * 2 * position.contracts
        )  # 2 sides

        net_pnl = raw_pnl - commission - slippage_cost

        return FuturesTrade(
            direction=position.direction,
            entry_price=position.entry_price,
            exit_price=fill_price,
            contracts=position.contracts,
            entry_time=position.entry_time,
            exit_time=timestamp,
            pnl=net_pnl,
            exit_reason=reason,
            commission=commission,
            slippage=slippage_cost,
        )

    def _apply_slippage(self, price: float, direction: str) -> float:
        """Apply slippage: worse fill for the trader."""
        slip = self.slippage_ticks * self.contract.tick_size
        if direction == "long":  # Buying: price goes up
            return price + slip
        else:  # Selling: price goes down
            return price - slip
