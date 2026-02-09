"""Tests for futures data models."""

from datetime import datetime

import pandas as pd

from src.futures.models import (
    FuturesBacktestResult,
    FuturesContract,
    FuturesPosition,
    FuturesSignal,
    FuturesTrade,
)


class TestFuturesContract:
    def test_mgc_contract(self):
        contract = FuturesContract(
            symbol="MGC",
            exchange="CME",
            multiplier=10.0,
            tick_size=0.10,
            tick_value=1.00,
            commission_rt=4.00,
        )
        assert contract.symbol == "MGC"
        assert contract.multiplier == 10.0
        assert contract.tick_value == 1.00

    def test_tick_value_matches(self):
        """tick_value should equal tick_size * multiplier for MGC."""
        contract = FuturesContract(
            symbol="MGC",
            exchange="CME",
            multiplier=10.0,
            tick_size=0.10,
            tick_value=1.00,
            commission_rt=4.00,
        )
        assert contract.tick_value == contract.tick_size * contract.multiplier


class TestFuturesSignal:
    def test_buy_long_signal(self):
        signal = FuturesSignal(
            action="buy_long",
            timestamp=datetime(2024, 1, 1),
            price=2000.0,
            stop=1990.0,
            target=2030.0,
            trail_atr=5.0,
            contracts=1,
        )
        assert signal.action == "buy_long"
        assert signal.contracts == 1

    def test_signal_metadata_default(self):
        signal = FuturesSignal(
            action="hold",
            timestamp=datetime(2024, 1, 1),
            price=2000.0,
            stop=0,
            target=0,
            trail_atr=0,
            contracts=0,
        )
        assert signal.metadata == {}


class TestFuturesPosition:
    def test_long_position(self):
        pos = FuturesPosition(
            direction="long",
            entry_price=2000.0,
            contracts=2,
            stop_price=1990.0,
            target_price=2030.0,
            trail_stop=1990.0,
            entry_time=datetime(2024, 1, 1),
        )
        assert pos.direction == "long"
        assert pos.contracts == 2

    def test_short_position(self):
        pos = FuturesPosition(
            direction="short",
            entry_price=2000.0,
            contracts=1,
            stop_price=2010.0,
            target_price=1970.0,
            trail_stop=2010.0,
            entry_time=datetime(2024, 1, 1),
        )
        assert pos.direction == "short"


class TestFuturesTrade:
    def test_winning_long_trade(self):
        trade = FuturesTrade(
            direction="long",
            entry_price=2000.0,
            exit_price=2020.0,
            contracts=1,
            entry_time=datetime(2024, 1, 1),
            exit_time=datetime(2024, 1, 5),
            pnl=196.0,  # (20 * 10) - 4 commission
            exit_reason="target",
            commission=4.0,
            slippage=0.0,
        )
        assert trade.pnl > 0
        assert trade.exit_reason == "target"

    def test_losing_short_trade(self):
        trade = FuturesTrade(
            direction="short",
            entry_price=2000.0,
            exit_price=2010.0,
            contracts=1,
            entry_time=datetime(2024, 1, 1),
            exit_time=datetime(2024, 1, 3),
            pnl=-104.0,
            exit_reason="stop",
            commission=4.0,
            slippage=0.0,
        )
        assert trade.pnl < 0
        assert trade.exit_reason == "stop"


class TestFuturesBacktestResult:
    def test_result_creation(self):
        equity = pd.Series(
            [25000, 25100, 25050, 25200],
            index=pd.date_range("2024-01-01", periods=4),
        )
        dd = pd.Series(
            [0.0, 0.0, 0.002, 0.0],
            index=pd.date_range("2024-01-01", periods=4),
        )
        result = FuturesBacktestResult(
            initial_capital=25000.0,
            final_value=25200.0,
            trades=[],
            equity_curve=equity,
            drawdown_curve=dd,
        )
        assert result.final_value > result.initial_capital
        assert len(result.equity_curve) == 4
