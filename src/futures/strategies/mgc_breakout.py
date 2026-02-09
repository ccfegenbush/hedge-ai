"""Donchian Channel Breakout + ADX Filter strategy for MGC."""

import pandas as pd

from src.futures.base import FuturesStrategy
from src.futures.config import BREAKOUT_DEFAULTS, MGC_CONTRACT
from src.futures.models import FuturesPosition, FuturesSignal
from src.strategies.base import StrategyInfo
from src.strategies.indicators import adx, atr, donchian_channel


class MGCBreakoutStrategy(FuturesStrategy):
    """
    Donchian Channel Breakout with ADX trend filter.

    Entry: Price breaks above/below N-period Donchian channel AND ADX > threshold.
    Stop: 2x ATR from entry.
    Target: 3R (3x risk).
    Trail: Move stop to breakeven at 1R, then trail at 2x ATR.
    Filter: Skip if ADX < threshold (no trend).
    """

    def __init__(self, **kwargs):
        params = {**BREAKOUT_DEFAULTS, **kwargs}
        self.contract = MGC_CONTRACT
        self.donchian_period = params["donchian_period"]
        self.adx_period = params["adx_period"]
        self.adx_threshold = params["adx_threshold"]
        self.atr_period = params["atr_period"]
        self.stop_atr_mult = params["stop_atr_mult"]
        self.target_r_mult = params["target_r_mult"]
        self.trail_atr_mult = params["trail_atr_mult"]
        self.breakeven_r = params["breakeven_r"]

    @property
    def info(self) -> StrategyInfo:
        return StrategyInfo(
            name="mgc_breakout",
            description="Donchian Channel breakout with ADX trend filter for MGC futures",
            parameters={
                "donchian_period": "Donchian channel lookback period",
                "adx_period": "ADX indicator period",
                "adx_threshold": "Minimum ADX for trend confirmation",
                "stop_atr_mult": "ATR multiplier for stop-loss",
                "target_r_mult": "Risk multiple for profit target",
            },
        )

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        # Compute indicators
        dc_upper, dc_lower, dc_mid = donchian_channel(
            df["high"], df["low"], self.donchian_period
        )
        adx_val, plus_di, minus_di = adx(
            df["high"], df["low"], df["close"], self.adx_period
        )
        atr_val = atr(df["high"], df["low"], df["close"], self.atr_period)

        df["dc_upper"] = dc_upper
        df["dc_lower"] = dc_lower
        df["adx"] = adx_val
        df["atr"] = atr_val

        # Previous bar's Donchian levels for breakout detection
        prev_dc_upper = dc_upper.shift(1)
        prev_dc_lower = dc_lower.shift(1)

        # Signals
        df["signal"] = "hold"
        df["stop"] = 0.0
        df["target"] = 0.0
        df["trail_atr"] = 0.0
        df["contracts"] = 0

        for i in range(self.donchian_period + self.adx_period, len(df)):
            if pd.isna(atr_val.iloc[i]) or pd.isna(adx_val.iloc[i]):
                continue

            current_atr = atr_val.iloc[i]
            current_adx = adx_val.iloc[i]
            close = df["close"].iloc[i]

            if current_adx < self.adx_threshold:
                continue

            risk = self.stop_atr_mult * current_atr

            # Long breakout: close breaks above previous Donchian upper
            if (
                not pd.isna(prev_dc_upper.iloc[i])
                and close > prev_dc_upper.iloc[i]
                and plus_di.iloc[i] > minus_di.iloc[i]
            ):
                stop = close - risk
                target = close + risk * self.target_r_mult
                contracts = self.calculate_position_size(
                    equity=0,  # Filled by engine
                    atr=current_atr,
                )
                df.iloc[i, df.columns.get_loc("signal")] = "buy_long"
                df.iloc[i, df.columns.get_loc("stop")] = stop
                df.iloc[i, df.columns.get_loc("target")] = target
                df.iloc[i, df.columns.get_loc("trail_atr")] = (
                    self.trail_atr_mult * current_atr
                )
                df.iloc[i, df.columns.get_loc("contracts")] = max(contracts, 1)

            # Short breakout: close breaks below previous Donchian lower
            elif (
                not pd.isna(prev_dc_lower.iloc[i])
                and close < prev_dc_lower.iloc[i]
                and minus_di.iloc[i] > plus_di.iloc[i]
            ):
                stop = close + risk
                target = close - risk * self.target_r_mult
                contracts = self.calculate_position_size(
                    equity=0,
                    atr=current_atr,
                )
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
        current_atr = bar.get("atr", 0)
        current_adx = bar.get("adx", 0)

        if position is not None or current_adx < self.adx_threshold:
            return None

        close = bar["close"]
        dc_upper = bar.get("dc_upper")
        dc_lower = bar.get("dc_lower")
        plus_di = bar.get("plus_di", 0)
        minus_di = bar.get("minus_di", 0)

        risk = self.stop_atr_mult * current_atr

        if dc_upper is not None and close > dc_upper and plus_di > minus_di:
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

        if dc_lower is not None and close < dc_lower and minus_di > plus_di:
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
