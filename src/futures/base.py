"""Base class for futures trading strategies."""

import math
from abc import ABC, abstractmethod

import pandas as pd

from src.futures.models import FuturesContract, FuturesPosition, FuturesSignal
from src.strategies.base import StrategyInfo


class FuturesStrategy(ABC):
    """Abstract base class for futures trading strategies."""

    contract: FuturesContract

    @property
    @abstractmethod
    def info(self) -> StrategyInfo:
        """Return metadata about the strategy."""
        pass

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Vectorized signal generation: add signal columns to df for backtesting.

        Must add at minimum a 'signal' column with values:
        "buy_long", "sell_short", or "hold".

        Also expected: 'stop', 'target', 'trail_atr' columns.

        Args:
            df: DataFrame with open, high, low, close, volume columns.

        Returns:
            DataFrame with signal columns added.
        """
        pass

    @abstractmethod
    def on_bar(
        self,
        bar: dict,
        position: FuturesPosition | None,
        equity: float,
    ) -> FuturesSignal | None:
        """
        Event-driven: process a single bar, return signal or None.

        Args:
            bar: Dict with open, high, low, close, volume, timestamp, and
                 any pre-computed indicator values.
            position: Current open position, or None.
            equity: Current account equity.

        Returns:
            FuturesSignal if a new entry should be taken, None otherwise.
        """
        pass

    def calculate_position_size(
        self,
        equity: float,
        atr: float,
        risk_pct: float = 0.01,
    ) -> int:
        """
        Risk-based position sizing.

        contracts = floor(equity * risk_pct / (atr * multiplier))

        Args:
            equity: Current account equity.
            atr: Current ATR value (in price units).
            risk_pct: Fraction of equity to risk per trade.

        Returns:
            Number of contracts (minimum 1 if equity allows, else 0).
        """
        if atr <= 0 or equity <= 0:
            return 0
        dollar_risk = equity * risk_pct
        risk_per_contract = atr * self.contract.multiplier
        contracts = math.floor(dollar_risk / risk_per_contract)
        return max(contracts, 0)
