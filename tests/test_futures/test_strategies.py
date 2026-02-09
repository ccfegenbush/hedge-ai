"""Tests for MGC futures strategies."""

import numpy as np
import pandas as pd
import pytest

from src.futures.strategies.mgc_breakout import MGCBreakoutStrategy
from src.futures.strategies.mgc_ma_crossover import MGCMACrossoverStrategy
from src.futures.strategies.mgc_rsi_reversion import MGCRSIReversionStrategy


@pytest.fixture
def trending_up_data():
    """Create uptrending price data with enough history for all strategies."""
    n = 300
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    rng = np.random.default_rng(42)
    base = np.linspace(1800, 2200, n) + rng.normal(0, 5, n)
    high = base + rng.uniform(2, 10, n)
    low = base - rng.uniform(2, 10, n)
    return pd.DataFrame(
        {
            "open": base + rng.normal(0, 2, n),
            "high": high,
            "low": low,
            "close": base,
            "volume": rng.integers(500, 5000, n),
        },
        index=dates,
    )


@pytest.fixture
def trending_down_data():
    """Create downtrending price data."""
    n = 300
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    rng = np.random.default_rng(43)
    base = np.linspace(2200, 1800, n) + rng.normal(0, 5, n)
    high = base + rng.uniform(2, 10, n)
    low = base - rng.uniform(2, 10, n)
    return pd.DataFrame(
        {
            "open": base + rng.normal(0, 2, n),
            "high": high,
            "low": low,
            "close": base,
            "volume": rng.integers(500, 5000, n),
        },
        index=dates,
    )


class TestMGCBreakoutStrategy:
    def test_info(self):
        strategy = MGCBreakoutStrategy()
        info = strategy.info
        assert info.name == "mgc_breakout"
        assert "donchian_period" in info.parameters

    def test_generate_signals_adds_columns(self, trending_up_data):
        strategy = MGCBreakoutStrategy()
        df = strategy.generate_signals(trending_up_data)
        assert "signal" in df.columns
        assert "stop" in df.columns
        assert "target" in df.columns
        assert "trail_atr" in df.columns
        assert "dc_upper" in df.columns
        assert "adx" in df.columns

    def test_signal_values_valid(self, trending_up_data):
        strategy = MGCBreakoutStrategy()
        df = strategy.generate_signals(trending_up_data)
        valid_signals = {"hold", "buy_long", "sell_short"}
        assert set(df["signal"].unique()).issubset(valid_signals)

    def test_generates_some_signals(self, trending_up_data):
        strategy = MGCBreakoutStrategy()
        df = strategy.generate_signals(trending_up_data)
        non_hold = df[df["signal"] != "hold"]
        assert len(non_hold) > 0

    def test_custom_params(self):
        strategy = MGCBreakoutStrategy(donchian_period=10, adx_threshold=20)
        assert strategy.donchian_period == 10
        assert strategy.adx_threshold == 20

    def test_stop_below_entry_for_long(self, trending_up_data):
        strategy = MGCBreakoutStrategy()
        df = strategy.generate_signals(trending_up_data)
        longs = df[df["signal"] == "buy_long"]
        if len(longs) > 0:
            assert (longs["stop"] < longs["close"]).all()

    def test_target_above_entry_for_long(self, trending_up_data):
        strategy = MGCBreakoutStrategy()
        df = strategy.generate_signals(trending_up_data)
        longs = df[df["signal"] == "buy_long"]
        if len(longs) > 0:
            assert (longs["target"] > longs["close"]).all()


@pytest.fixture
def oscillating_data():
    """Create data with multiple trend reversals to trigger EMA crossovers."""
    n = 300
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    rng = np.random.default_rng(44)
    # Oscillating trend: up-down-up-down to create crossovers
    t = np.arange(n)
    base = 2000 + 100 * np.sin(2 * np.pi * t / 60) + rng.normal(0, 3, n)
    return pd.DataFrame(
        {
            "open": base + rng.normal(0, 2, n),
            "high": base + rng.uniform(2, 10, n),
            "low": base - rng.uniform(2, 10, n),
            "close": base,
            "volume": rng.integers(500, 5000, n),
        },
        index=dates,
    )


class TestMGCMACrossoverStrategy:
    def test_info(self):
        strategy = MGCMACrossoverStrategy()
        info = strategy.info
        assert info.name == "mgc_ma_crossover"
        assert "fast_ema" in info.parameters

    def test_generate_signals_adds_columns(self, trending_up_data):
        strategy = MGCMACrossoverStrategy()
        df = strategy.generate_signals(trending_up_data)
        assert "signal" in df.columns
        assert "fast_ema" in df.columns
        assert "slow_ema" in df.columns
        assert "atr" in df.columns

    def test_signal_values_valid(self, trending_up_data):
        strategy = MGCMACrossoverStrategy()
        df = strategy.generate_signals(trending_up_data)
        valid_signals = {"hold", "buy_long", "sell_short"}
        assert set(df["signal"].unique()).issubset(valid_signals)

    def test_generates_some_signals(self, oscillating_data):
        strategy = MGCMACrossoverStrategy()
        df = strategy.generate_signals(oscillating_data)
        non_hold = df[df["signal"] != "hold"]
        assert len(non_hold) > 0

    def test_custom_params(self):
        strategy = MGCMACrossoverStrategy(fast_ema=5, slow_ema=15)
        assert strategy.fast_ema == 5
        assert strategy.slow_ema == 15


class TestMGCRSIReversionStrategy:
    def test_info(self):
        strategy = MGCRSIReversionStrategy()
        info = strategy.info
        assert info.name == "mgc_rsi_reversion"
        assert "rsi_period" in info.parameters

    def test_generate_signals_adds_columns(self, trending_up_data):
        strategy = MGCRSIReversionStrategy()
        df = strategy.generate_signals(trending_up_data)
        assert "signal" in df.columns
        assert "rsi" in df.columns
        assert "trend_fast" in df.columns
        assert "trend_slow" in df.columns

    def test_signal_values_valid(self, trending_up_data):
        strategy = MGCRSIReversionStrategy()
        df = strategy.generate_signals(trending_up_data)
        valid_signals = {"hold", "buy_long", "sell_short"}
        assert set(df["signal"].unique()).issubset(valid_signals)

    def test_custom_params(self):
        strategy = MGCRSIReversionStrategy(rsi_period=10, rsi_oversold=25)
        assert strategy.rsi_period == 10
        assert strategy.rsi_oversold == 25

    def test_position_size_calculation(self):
        strategy = MGCRSIReversionStrategy()
        # equity=25000, atr=10, risk_pct=0.01 → risk=$250 / (10*10)=$100 = 2 contracts
        contracts = strategy.calculate_position_size(25000.0, 10.0, 0.01)
        assert contracts == 2

    def test_position_size_zero_atr(self):
        strategy = MGCRSIReversionStrategy()
        contracts = strategy.calculate_position_size(25000.0, 0, 0.01)
        assert contracts == 0

    def test_position_size_zero_equity(self):
        strategy = MGCRSIReversionStrategy()
        contracts = strategy.calculate_position_size(0, 10.0, 0.01)
        assert contracts == 0
