"""Tests for walk-forward optimization."""

import numpy as np
import pandas as pd
import pytest

from src.futures.config import MGC_CONTRACT
from src.futures.strategies.mgc_ma_crossover import MGCMACrossoverStrategy
from src.futures.walk_forward import walk_forward


@pytest.fixture
def long_data():
    """Create ~500 days of trending data for walk-forward testing."""
    n = 500
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    rng = np.random.default_rng(42)
    base = np.linspace(1800, 2200, n) + rng.normal(0, 5, n)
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


class TestWalkForward:
    def test_returns_windows(self, long_data):
        result = walk_forward(
            strategy_class=MGCMACrossoverStrategy,
            data=long_data,
            contract=MGC_CONTRACT,
            param_grid={"fast_ema": [5, 9], "slow_ema": [15, 21]},
            train_days=200,
            test_days=63,
        )
        assert len(result.windows) > 0

    def test_oos_equity_curve_exists(self, long_data):
        result = walk_forward(
            strategy_class=MGCMACrossoverStrategy,
            data=long_data,
            contract=MGC_CONTRACT,
            param_grid={"fast_ema": [9]},
            train_days=200,
            test_days=63,
        )
        assert len(result.oos_equity_curve) > 0

    def test_oos_metrics_populated(self, long_data):
        result = walk_forward(
            strategy_class=MGCMACrossoverStrategy,
            data=long_data,
            contract=MGC_CONTRACT,
            param_grid={"fast_ema": [9]},
            train_days=200,
            test_days=63,
        )
        assert "sharpe_ratio" in result.oos_metrics

    def test_window_dates_non_overlapping(self, long_data):
        result = walk_forward(
            strategy_class=MGCMACrossoverStrategy,
            data=long_data,
            contract=MGC_CONTRACT,
            param_grid={"fast_ema": [9]},
            train_days=200,
            test_days=63,
        )
        for i in range(1, len(result.windows)):
            # Each test window should start after previous test window
            assert result.windows[i].test_start >= result.windows[i - 1].test_start

    def test_best_params_recorded(self, long_data):
        result = walk_forward(
            strategy_class=MGCMACrossoverStrategy,
            data=long_data,
            contract=MGC_CONTRACT,
            param_grid={"fast_ema": [5, 9], "slow_ema": [15, 21]},
            train_days=200,
            test_days=63,
        )
        for w in result.windows:
            assert "fast_ema" in w.best_params
            assert "slow_ema" in w.best_params

    def test_insufficient_data_returns_empty(self):
        """Not enough data for even one train+test window."""
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        rng = np.random.default_rng(42)
        small_data = pd.DataFrame(
            {
                "open": rng.uniform(1900, 2100, 50),
                "high": rng.uniform(1950, 2150, 50),
                "low": rng.uniform(1850, 2050, 50),
                "close": rng.uniform(1900, 2100, 50),
                "volume": rng.integers(500, 5000, 50),
            },
            index=dates,
        )
        result = walk_forward(
            strategy_class=MGCMACrossoverStrategy,
            data=small_data,
            contract=MGC_CONTRACT,
            param_grid={"fast_ema": [9]},
            train_days=200,
            test_days=63,
        )
        assert len(result.windows) == 0
        assert len(result.oos_equity_curve) == 0
