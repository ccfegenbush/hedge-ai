"""MGC contract specifications and strategy default parameters."""

from src.futures.models import FuturesContract

# MGC (Micro Gold Futures) contract spec
MGC_CONTRACT = FuturesContract(
    symbol="MGC",
    exchange="CME",
    multiplier=10.0,  # 10 troy ounces
    tick_size=0.10,  # $0.10 per troy ounce
    tick_value=1.00,  # $1.00 per tick (0.10 * 10)
    commission_rt=4.00,  # $4 round-turn commission
)

# Default backtest parameters
DEFAULT_INITIAL_CAPITAL = 25000.0
DEFAULT_RISK_PCT = 0.01  # 1% risk per trade
DEFAULT_SLIPPAGE_TICKS = 1  # 1 tick slippage per side
DEFAULT_MAX_POSITIONS = 1  # Max concurrent positions

# Strategy default parameters
BREAKOUT_DEFAULTS = {
    "donchian_period": 20,
    "adx_period": 14,
    "adx_threshold": 25,
    "atr_period": 14,
    "stop_atr_mult": 2.0,
    "target_r_mult": 3.0,
    "trail_atr_mult": 2.0,
    "breakeven_r": 1.0,
}

MA_CROSSOVER_DEFAULTS = {
    "fast_ema": 9,
    "slow_ema": 21,
    "atr_period": 14,
    "atr_filter_period": 50,
    "atr_filter_mult": 2.0,
    "stop_atr_mult": 2.0,
    "target_r_mult": 2.5,
    "trail_atr_mult": 1.5,
    "trail_trigger_r": 1.5,
}

RSI_REVERSION_DEFAULTS = {
    "rsi_period": 14,
    "rsi_oversold": 30,
    "rsi_overbought": 70,
    "trend_fast_ema": 50,
    "trend_slow_ema": 200,
    "atr_period": 14,
    "stop_atr_mult": 1.5,
    "target_r_mult": 2.0,
    "trail_atr_mult": 1.0,
    "breakeven_r": 1.0,
}
