"""Paper trading simulator for futures strategies."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.futures.base import FuturesStrategy
from src.futures.engine import FuturesBacktestEngine
from src.futures.models import FuturesContract, FuturesPosition, FuturesTrade

logger = logging.getLogger(__name__)


@dataclass
class PaperTraderState:
    """Serializable state for the paper trader."""

    equity: float
    position: FuturesPosition | None = None
    trades: list[FuturesTrade] = field(default_factory=list)
    equity_history: list[dict] = field(default_factory=list)


class PaperTrader:
    """
    Event-driven paper trading simulator.

    Processes new bars as they arrive, runs strategy.on_bar(),
    simulates bracket order fills, and logs results.
    """

    def __init__(
        self,
        strategy: FuturesStrategy,
        contract: FuturesContract,
        initial_capital: float = 25000.0,
        slippage_ticks: int = 1,
        log_dir: str | None = None,
    ):
        self.strategy = strategy
        self.engine = FuturesBacktestEngine(
            contract=contract,
            initial_capital=initial_capital,
            slippage_ticks=slippage_ticks,
        )
        self.state = PaperTraderState(equity=initial_capital)
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    def process_bar(self, bar: dict) -> FuturesTrade | None:
        """
        Process a single bar through the strategy.

        Args:
            bar: Dict with open, high, low, close, volume, timestamp,
                 and any pre-computed indicator values.

        Returns:
            FuturesTrade if a position was closed, None otherwise.
        """
        trade_result = None

        # Check exits on current position
        if self.state.position is not None:
            trade = self.engine._check_exits(
                bar, self.state.position, bar["timestamp"], None, 0
            )
            if trade is not None:
                self.state.equity += trade.pnl
                self.state.trades.append(trade)
                self.state.position = None
                trade_result = trade
                logger.info(
                    "Closed %s position: P&L=%.2f reason=%s",
                    trade.direction,
                    trade.pnl,
                    trade.exit_reason,
                )

            # Update trailing stop
            if self.state.position is not None:
                self.engine._update_trailing_stop(
                    bar, self.state.position, None, 0
                )

        # Check for new entry
        if self.state.position is None:
            signal = self.strategy.on_bar(bar, None, self.state.equity)
            if signal is not None:
                self.state.position = FuturesPosition(
                    direction="long" if signal.action == "buy_long" else "short",
                    entry_price=self.engine._apply_slippage(
                        signal.price,
                        "long" if signal.action == "buy_long" else "short",
                    ),
                    contracts=signal.contracts,
                    stop_price=signal.stop,
                    target_price=signal.target,
                    trail_stop=signal.stop,
                    entry_time=signal.timestamp,
                )
                logger.info(
                    "Opened %s position: price=%.2f stop=%.2f target=%.2f",
                    self.state.position.direction,
                    self.state.position.entry_price,
                    self.state.position.stop_price,
                    self.state.position.target_price,
                )

        # Record equity
        self.state.equity_history.append(
            {"timestamp": str(bar["timestamp"]), "equity": self.state.equity}
        )

        self._save_state()
        return trade_result

    def run_on_dataframe(self, df: pd.DataFrame) -> list[FuturesTrade]:
        """
        Run paper trading on a historical DataFrame (for testing).

        Args:
            df: DataFrame with OHLCV + indicator columns.

        Returns:
            List of completed trades.
        """
        completed_trades = []
        for i in range(len(df)):
            row = df.iloc[i]
            bar = row.to_dict()
            bar["timestamp"] = df.index[i]
            trade = self.process_bar(bar)
            if trade is not None:
                completed_trades.append(trade)
        return completed_trades

    def get_status(self) -> dict:
        """Return current paper trading status."""
        return {
            "equity": self.state.equity,
            "position": (
                {
                    "direction": self.state.position.direction,
                    "entry_price": self.state.position.entry_price,
                    "contracts": self.state.position.contracts,
                    "stop_price": self.state.position.stop_price,
                    "target_price": self.state.position.target_price,
                    "trail_stop": self.state.position.trail_stop,
                }
                if self.state.position
                else None
            ),
            "total_trades": len(self.state.trades),
            "total_pnl": sum(t.pnl for t in self.state.trades),
        }

    def _save_state(self) -> None:
        """Save state to log directory if configured."""
        if self.log_dir is None:
            return
        state_file = self.log_dir / "paper_trade_state.json"
        state_data = {
            "equity": self.state.equity,
            "position": (
                {
                    "direction": self.state.position.direction,
                    "entry_price": self.state.position.entry_price,
                    "contracts": self.state.position.contracts,
                    "stop_price": self.state.position.stop_price,
                    "target_price": self.state.position.target_price,
                    "trail_stop": self.state.position.trail_stop,
                    "entry_time": str(self.state.position.entry_time),
                }
                if self.state.position
                else None
            ),
            "num_trades": len(self.state.trades),
            "equity_history": self.state.equity_history[-100:],  # Keep last 100
        }
        state_file.write_text(json.dumps(state_data, indent=2))
