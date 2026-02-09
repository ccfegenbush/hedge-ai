"""RSI Mean-Reversion + Higher-Timeframe Trend Bias strategy for MGC."""

import pandas as pd

from src.futures.base import FuturesStrategy
from src.futures.config import MGC_CONTRACT, RSI_REVERSION_DEFAULTS
from src.futures.models import FuturesPosition, FuturesSignal
from src.strategies.base import StrategyInfo
from src.strategies.indicators import atr, ema, rsi


class MGCRSIReversionStrategy(FuturesStrategy):
    """
    RSI mean-reversion with higher-timeframe trend bias.

    Entry: RSI < oversold + bullish trend (fast EMA > slow EMA) for long;
           RSI > overbought + bearish trend for short.
    Stop: 1.5x ATR (tighter for mean-reversion).
    Target: 2R.
    Trail: Move to breakeven at 1R, then trail at 1x ATR.
    Filter: Only trade with higher-TF trend (no counter-trend entries).
    """

    def __init__(self, **kwargs):
        params = {**RSI_REVERSION_DEFAULTS, **kwargs}
        self.contract = MGC_CONTRACT
        self.rsi_period = params["rsi_period"]
        self.rsi_oversold = params["rsi_oversold"]
        self.rsi_overbought = params["rsi_overbought"]
        self.trend_fast_ema = params["trend_fast_ema"]
        self.trend_slow_ema = params["trend_slow_ema"]
        self.atr_period = params["atr_period"]
        self.stop_atr_mult = params["stop_atr_mult"]
        self.target_r_mult = params["target_r_mult"]
        self.trail_atr_mult = params["trail_atr_mult"]
        self.breakeven_r = params["breakeven_r"]

    @property
    def info(self) -> StrategyInfo:
        return StrategyInfo(
            name="mgc_rsi_reversion",
            description="RSI mean-reversion with trend bias for MGC futures",
            parameters={
                "rsi_period": "RSI lookback period",
                "rsi_oversold": "RSI oversold threshold",
                "rsi_overbought": "RSI overbought threshold",
                "trend_fast_ema": "Fast EMA for trend detection",
                "trend_slow_ema": "Slow EMA for trend detection",
            },
        )

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        rsi_val = rsi(df["close"], self.rsi_period)
        trend_fast = ema(df["close"], self.trend_fast_ema)
        trend_slow = ema(df["close"], self.trend_slow_ema)
        atr_val = atr(df["high"], df["low"], df["close"], self.atr_period)

        df["rsi"] = rsi_val
        df["trend_fast"] = trend_fast
        df["trend_slow"] = trend_slow
        df["atr"] = atr_val

        df["signal"] = "hold"
        df["stop"] = 0.0
        df["target"] = 0.0
        df["trail_atr"] = 0.0
        df["contracts"] = 0

        min_period = self.trend_slow_ema + 1

        for i in range(min_period, len(df)):
            if pd.isna(rsi_val.iloc[i]) or pd.isna(atr_val.iloc[i]):
                continue

            current_rsi = rsi_val.iloc[i]
            current_atr = atr_val.iloc[i]
            close = df["close"].iloc[i]
            risk = self.stop_atr_mult * current_atr

            bullish_trend = trend_fast.iloc[i] > trend_slow.iloc[i]
            bearish_trend = trend_fast.iloc[i] < trend_slow.iloc[i]

            # Long: RSI oversold + bullish trend
            if current_rsi < self.rsi_oversold and bullish_trend:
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

            # Short: RSI overbought + bearish trend
            elif current_rsi > self.rsi_overbought and bearish_trend:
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

        current_rsi = bar.get("rsi")
        current_atr = bar.get("atr", 0)
        trend_fast = bar.get("trend_fast")
        trend_slow = bar.get("trend_slow")

        if any(v is None for v in [current_rsi, trend_fast, trend_slow]):
            return None

        close = bar["close"]
        risk = self.stop_atr_mult * current_atr

        bullish_trend = trend_fast > trend_slow
        bearish_trend = trend_fast < trend_slow

        if current_rsi < self.rsi_oversold and bullish_trend:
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

        if current_rsi > self.rsi_overbought and bearish_trend:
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
