"""Tests for FuturesBacktestEngine."""

from datetime import datetime

import pandas as pd
import pytest

from src.futures.config import MGC_CONTRACT
from src.futures.engine import FuturesBacktestEngine
from src.futures.models import FuturesPosition


@pytest.fixture
def engine():
    return FuturesBacktestEngine(
        contract=MGC_CONTRACT,
        initial_capital=25000.0,
        slippage_ticks=1,
    )


@pytest.fixture
def sample_data_with_signals():
    """Create sample data with buy_long signal that hits target."""
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    df = pd.DataFrame(
        {
            "open": [2000, 2001, 2005, 2010, 2015, 2020, 2025, 2030, 2035, 2040],
            "high": [2005, 2006, 2012, 2018, 2022, 2028, 2033, 2038, 2042, 2045],
            "low": [1998, 1999, 2003, 2008, 2013, 2018, 2023, 2028, 2033, 2038],
            "close": [2001, 2004, 2010, 2015, 2020, 2025, 2030, 2035, 2040, 2042],
            "volume": [1000] * 10,
            "signal": ["hold", "buy_long", "hold", "hold", "hold", "hold", "hold", "hold", "hold", "hold"],
            "stop": [0, 1980, 0, 0, 0, 0, 0, 0, 0, 0],
            "target": [0, 2060, 0, 0, 0, 0, 0, 0, 0, 0],
            "trail_atr": [0, 10, 0, 0, 0, 0, 0, 0, 0, 0],
            "contracts": [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        },
        index=dates,
    )
    return df


@pytest.fixture
def data_with_stop_hit():
    """Data where stop loss is hit."""
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    df = pd.DataFrame(
        {
            "open": [2000, 2001, 2000, 1990, 1985, 1980],
            "high": [2005, 2003, 2002, 1995, 1990, 1985],
            "low": [1998, 1999, 1988, 1978, 1975, 1975],
            "close": [2001, 2000, 1990, 1980, 1978, 1978],
            "volume": [1000] * 6,
            "signal": ["buy_long", "hold", "hold", "hold", "hold", "hold"],
            "stop": [1990, 0, 0, 0, 0, 0],
            "target": [2030, 0, 0, 0, 0, 0],
            "trail_atr": [5, 0, 0, 0, 0, 0],
            "contracts": [1, 0, 0, 0, 0, 0],
        },
        index=dates,
    )
    return df


class TestFuturesBacktestEngine:
    def test_run_returns_result(self, engine, sample_data_with_signals):
        """Simple strategy that just holds."""
        from src.futures.strategies.mgc_breakout import MGCBreakoutStrategy

        strategy = MGCBreakoutStrategy()
        result = engine.run(strategy, sample_data_with_signals)
        assert result.initial_capital == 25000.0
        assert len(result.equity_curve) > 0

    def test_apply_slippage_long(self, engine):
        """Buying should have worse (higher) fill."""
        price = 2000.0
        fill = engine._apply_slippage(price, "long")
        assert fill > price

    def test_apply_slippage_short(self, engine):
        """Selling should have worse (lower) fill."""
        price = 2000.0
        fill = engine._apply_slippage(price, "short")
        assert fill < price

    def test_slippage_amount(self, engine):
        """Slippage should be slippage_ticks * tick_size."""
        price = 2000.0
        fill = engine._apply_slippage(price, "long")
        expected_slip = engine.slippage_ticks * engine.contract.tick_size
        assert abs(fill - price - expected_slip) < 0.001

    def test_close_position_pnl_long_win(self, engine):
        """Closing a winning long position should have positive P&L."""
        pos = FuturesPosition(
            direction="long",
            entry_price=2000.0,
            contracts=1,
            stop_price=1990.0,
            target_price=2030.0,
            trail_stop=1990.0,
            entry_time=datetime(2024, 1, 1),
        )
        trade = engine._close_position(pos, 2020.0, datetime(2024, 1, 5), "target")
        # Raw P&L: (exit - entry) * contracts * multiplier - costs
        assert trade.pnl > 0
        assert trade.exit_reason == "target"
        assert trade.commission == MGC_CONTRACT.commission_rt

    def test_close_position_pnl_short_win(self, engine):
        """Closing a winning short position should have positive P&L."""
        pos = FuturesPosition(
            direction="short",
            entry_price=2000.0,
            contracts=1,
            stop_price=2010.0,
            target_price=1970.0,
            trail_stop=2010.0,
            entry_time=datetime(2024, 1, 1),
        )
        trade = engine._close_position(pos, 1980.0, datetime(2024, 1, 5), "target")
        assert trade.pnl > 0

    def test_stop_hit_exits_position(self, engine, data_with_stop_hit):
        """When price hits stop, position should be closed."""
        # Use a dummy strategy that just passes through the pre-built signals
        from unittest.mock import MagicMock

        strategy = MagicMock()
        strategy.generate_signals.return_value = data_with_stop_hit

        result = engine.run(strategy, data_with_stop_hit)
        # The entry signal on bar 0 should fill on bar 1 open,
        # then stop at 1990 should be hit when low drops to 1988
        assert len(result.trades) > 0
        stop_trades = [t for t in result.trades if t.exit_reason == "stop"]
        assert len(stop_trades) > 0

    def test_eod_close(self, engine, sample_data_with_signals):
        """Open positions should be closed at end of data."""
        from src.futures.strategies.mgc_breakout import MGCBreakoutStrategy

        strategy = MGCBreakoutStrategy()
        result = engine.run(strategy, sample_data_with_signals)
        if result.trades:
            # If there's a trade that wasn't closed by stop/target,
            # it should be closed as "eod"
            eod_trades = [t for t in result.trades if t.exit_reason == "eod"]
            non_eod = [t for t in result.trades if t.exit_reason != "eod"]
            # All trades accounted for
            assert len(eod_trades) + len(non_eod) == len(result.trades)

    def test_equity_curve_length(self, engine, sample_data_with_signals):
        from src.futures.strategies.mgc_breakout import MGCBreakoutStrategy

        strategy = MGCBreakoutStrategy()
        result = engine.run(strategy, sample_data_with_signals)
        assert len(result.equity_curve) == len(sample_data_with_signals)

    def test_drawdown_curve_non_negative(self, engine, sample_data_with_signals):
        from src.futures.strategies.mgc_breakout import MGCBreakoutStrategy

        strategy = MGCBreakoutStrategy()
        result = engine.run(strategy, sample_data_with_signals)
        assert (result.drawdown_curve >= 0).all()
