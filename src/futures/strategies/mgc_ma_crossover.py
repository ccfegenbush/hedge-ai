"""Dual EMA Crossover + ATR Volatility Filter strategy for MGC."""

import pandas as pd

from src.futures.base import FuturesStrategy
from src.futures.config import MA_CROSSOVER_DEFAULTS, MGC_CONTRACT
from src.futures.models import FuturesPosition, FuturesSignal
from src.strategies.base import StrategyInfo
from src.strategies.indicators import atr, ema


class MGCMACrossoverStrategy(FuturesStrategy):
    """
    Dual EMA crossover with ATR volatility filter.

    Entry: Fast EMA crosses Slow EMA AND ATR within normal range.
    Stop: 2x ATR from entry.
    Target: 2.5R.
    Trail: Move stop after 1.5R profit, trail at 1.5x ATR.
    Filter: Skip if ATR > 2x its 50-period average (avoid spikes).
    """

    def __init__(self, **kwargs):
        params = {**MA_CROSSOVER_DEFAULTS, **kwargs}
        self.contract = MGC_CONTRACT
        self.fast_ema = params["fast_ema"]
        self.slow_ema = params["slow_ema"]
        self.atr_period = params["atr_period"]
        self.atr_filter_period = params["atr_filter_period"]
        self.atr_filter_mult = params["atr_filter_mult"]
        self.stop_atr_mult = params["stop_atr_mult"]
        self.target_r_mult = params["target_r_mult"]
        self.trail_atr_mult = params["trail_atr_mult"]
        self.trail_trigger_r = params["trail_trigger_r"]

    @property
    def info(self) -> StrategyInfo:
        return StrategyInfo(
            name="mgc_ma_crossover",
            description="Dual EMA crossover with ATR volatility filter for MGC futures",
            parameters={
                "fast_ema": "Fast EMA period",
                "slow_ema": "Slow EMA period",
                "atr_period": "ATR period",
                "stop_atr_mult": "ATR multiplier for stop-loss",
                "target_r_mult": "Risk multiple for profit target",
            },
        )

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        fast = ema(df["close"], self.fast_ema)
        slow = ema(df["close"], self.slow_ema)
        atr_val = atr(df["high"], df["low"], df["close"], self.atr_period)
        atr_avg = atr_val.rolling(window=self.atr_filter_period).mean()

        df["fast_ema"] = fast
        df["slow_ema"] = slow
        df["atr"] = atr_val
        df["atr_avg"] = atr_avg

        # Crossover detection
        prev_fast = fast.shift(1)
        prev_slow = slow.shift(1)

        df["signal"] = "hold"
        df["stop"] = 0.0
        df["target"] = 0.0
        df["trail_atr"] = 0.0
        df["contracts"] = 0

        min_period = max(self.slow_ema, self.atr_filter_period) + 1

        for i in range(min_period, len(df)):
            if pd.isna(atr_val.iloc[i]) or pd.isna(atr_avg.iloc[i]):
                continue

            current_atr = atr_val.iloc[i]

            # ATR volatility filter
            if current_atr > self.atr_filter_mult * atr_avg.iloc[i]:
                continue

            close = df["close"].iloc[i]
            risk = self.stop_atr_mult * current_atr

            # Bullish crossover: fast crosses above slow
            if (
                not pd.isna(prev_fast.iloc[i])
                and prev_fast.iloc[i] <= prev_slow.iloc[i]
                and fast.iloc[i] > slow.iloc[i]
            ):
                stop = close - risk
                target = close + risk * self.target_r_mult
                contracts = self.calculate_position_size(equity=0, atr=current_atr)
                df.iloc[i, df.columns.get_loc("signal")] = "buy_long"
                df.iloc[i, df.columns.get_loc("stop")] = stop
                df.iloc[i, df.columns.get_loc("target")] = target
                df.iloc[i, df.columns.get_loc("trail_atr")] = (
                    self.trail_atr_mult * current_atr
                )
                df.iloc[i, df.columns.get_loc("contracts")] = max(contracts, 1)

            # Bearish crossover: fast crosses below slow
            elif (
                not pd.isna(prev_fast.iloc[i])
                and prev_fast.iloc[i] >= prev_slow.iloc[i]
                and fast.iloc[i] < slow.iloc[i]
            ):
                stop = close + risk
                target = close - risk * self.target_r_mult
                contracts = self.calculate_position_size(equity=0, atr=current_atr)
                df.iloc[i, df.columns.get_loc("signal")] = "sell_short"
                df.iloc[i, df.columns.get_loc("stop")] = stop
                df.iloc[i, df.columns.get_loc("target")] = target
                df.iloc[i, df.columns.get_loc("trail_atr")] = (
                    self.trail_atr_mult * current_atr
                )
                df.iloc[i, df.columns.get_loc("contracts")] = max(contracts, 1)

        return df

    def on_bar(
        self,
        bar: dict,
        position: FuturesPosition | None,
        equity: float,
    ) -> FuturesSignal | None:
        if position is not None:
            return None

        current_atr = bar.get("atr", 0)
        atr_avg = bar.get("atr_avg", 0)

        if atr_avg > 0 and current_atr > self.atr_filter_mult * atr_avg:
            return None

        fast = bar.get("fast_ema")
        slow = bar.get("slow_ema")
        prev_fast = bar.get("prev_fast_ema")
        prev_slow = bar.get("prev_slow_ema")

        if any(v is None for v in [fast, slow, prev_fast, prev_slow]):
            return None

        close = bar["close"]
        risk = self.stop_atr_mult * current_atr

        # Bullish crossover
        if prev_fast <= prev_slow and fast > slow:
            contracts = self.calculate_position_size(equity, current_atr)
            return FuturesSignal(
                action="buy_long",
                timestamp=bar["timestamp"],
                price=close,
                stop=close - risk,
                target=close + risk * self.target_r_mult,
                trail_atr=self.trail_atr_mult * current_atr,
                contracts=max(contracts, 1),
            )

        # Bearish crossover
        if prev_fast >= prev_slow and fast < slow:
            contracts = self.calculate_position_size(equity, current_atr)
            return FuturesSignal(
                action="sell_short",
                timestamp=bar["timestamp"],
                price=close,
                stop=close + risk,
                target=close - risk * self.target_r_mult,
                trail_atr=self.trail_atr_mult * current_atr,
                contracts=max(contracts, 1),
            )

        return None
