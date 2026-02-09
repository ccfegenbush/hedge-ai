"""Tests for futures metrics and Monte Carlo simulation."""

from datetime import datetime

import pandas as pd
import pytest

from src.futures.metrics import (
    calmar_ratio,
    calculate_futures_metrics,
    expectancy,
    monte_carlo,
    recovery_factor,
    return_skewness,
)
from src.futures.models import FuturesBacktestResult, FuturesTrade


def _make_trade(pnl: float, direction: str = "long") -> FuturesTrade:
    return FuturesTrade(
        direction=direction,
        entry_price=2000.0,
        exit_price=2000.0 + pnl / 10,
        contracts=1,
        entry_time=datetime(2024, 1, 1),
        exit_time=datetime(2024, 1, 5),
        pnl=pnl,
        exit_reason="target" if pnl > 0 else "stop",
        commission=4.0,
        slippage=2.0,
    )


class TestCalmarRatio:
    def test_positive_cagr_positive_dd(self):
        ratio = calmar_ratio(25000, 30000, 1.0, 0.10)
        assert ratio > 0

    def test_zero_drawdown(self):
        ratio = calmar_ratio(25000, 30000, 1.0, 0.0)
        assert ratio == 0.0

    def test_zero_years(self):
        ratio = calmar_ratio(25000, 30000, 0.0, 0.10)
        assert ratio == 0.0


class TestRecoveryFactor:
    def test_positive(self):
        factor = recovery_factor(5000, 2000)
        assert factor == 2.5

    def test_zero_drawdown(self):
        factor = recovery_factor(5000, 0)
        assert factor == 0.0


class TestExpectancy:
    def test_positive_expectancy(self):
        trades = [_make_trade(100), _make_trade(100), _make_trade(-50)]
        exp = expectancy(trades)
        # (100 * 2/3) - (50 * 1/3) = 50
        assert exp > 0

    def test_negative_expectancy(self):
        trades = [_make_trade(-100), _make_trade(-100), _make_trade(50)]
        exp = expectancy(trades)
        assert exp < 0

    def test_empty_trades(self):
        assert expectancy([]) == 0.0


class TestReturnSkewness:
    def test_positive_skew(self):
        # Big wins, small losses → positive skew
        trades = [_make_trade(-10)] * 5 + [_make_trade(200)]
        skew = return_skewness(trades)
        assert skew > 0

    def test_too_few_trades(self):
        trades = [_make_trade(100), _make_trade(-50)]
        skew = return_skewness(trades)
        assert skew == 0.0


class TestMonteCarlo:
    def test_returns_percentiles(self):
        trades = [_make_trade(100), _make_trade(-50), _make_trade(80), _make_trade(-30)]
        result = monte_carlo(trades, 25000.0, n_simulations=100, seed=42)
        assert "final_equity" in result
        assert "max_drawdown_pct" in result
        assert "sharpe_ratio" in result
        assert "p5" in result["final_equity"]
        assert "p50" in result["final_equity"]
        assert "p95" in result["final_equity"]

    def test_p5_less_than_p95(self):
        trades = [_make_trade(100), _make_trade(-50)] * 10
        result = monte_carlo(trades, 25000.0, n_simulations=200, seed=42)
        assert result["final_equity"]["p5"] <= result["final_equity"]["p95"]

    def test_empty_trades(self):
        result = monte_carlo([], 25000.0)
        assert result["final_equity"]["p50"] == 25000.0

    def test_reproducible_with_seed(self):
        trades = [_make_trade(100), _make_trade(-50)] * 5
        r1 = monte_carlo(trades, 25000.0, n_simulations=100, seed=123)
        r2 = monte_carlo(trades, 25000.0, n_simulations=100, seed=123)
        assert r1["final_equity"]["p50"] == r2["final_equity"]["p50"]


class TestCalculateFuturesMetrics:
    def test_all_metrics_present(self):
        equity = pd.Series(
            [25000, 25100, 25050, 25200, 25300],
            index=pd.date_range("2024-01-01", periods=5),
        )
        dd = pd.Series(
            [0, 0, 0.002, 0, 0],
            index=pd.date_range("2024-01-01", periods=5),
        )
        trades = [_make_trade(100), _make_trade(-50)]
        result = FuturesBacktestResult(
            initial_capital=25000.0,
            final_value=25300.0,
            trades=trades,
            equity_curve=equity,
            drawdown_curve=dd,
        )
        metrics = calculate_futures_metrics(result)

        expected_keys = [
            "total_return_pct",
            "cagr_pct",
            "sharpe_ratio",
            "sortino_ratio",
            "max_drawdown_pct",
            "calmar_ratio",
            "recovery_factor",
            "expectancy",
            "return_skewness",
            "win_rate_pct",
            "profit_factor",
            "num_trades",
            "avg_win",
            "avg_loss",
            "total_commission",
            "total_slippage",
        ]
        for key in expected_keys:
            assert key in metrics, f"Missing metric: {key}"

    def test_win_rate(self):
        equity = pd.Series(
            [25000, 25100, 25200],
            index=pd.date_range("2024-01-01", periods=3),
        )
        dd = pd.Series([0, 0, 0], index=pd.date_range("2024-01-01", periods=3))
        trades = [_make_trade(100), _make_trade(50), _make_trade(-30)]
        result = FuturesBacktestResult(
            initial_capital=25000.0,
            final_value=25200.0,
            trades=trades,
            equity_curve=equity,
            drawdown_curve=dd,
        )
        metrics = calculate_futures_metrics(result)
        # 2 wins out of 3 trades
        assert abs(metrics["win_rate_pct"] - 66.67) < 1
