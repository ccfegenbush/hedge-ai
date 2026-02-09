"""Tests for Donchian and ADX indicators."""

import numpy as np
import pandas as pd
import pytest

from src.strategies.indicators import adx, donchian_channel


@pytest.fixture
def trending_data():
    """Create trending price data for indicator tests."""
    n = 50
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    # Uptrend with noise
    base = np.linspace(100, 120, n) + np.random.default_rng(42).normal(0, 1, n)
    high = base + np.random.default_rng(43).uniform(0.5, 2, n)
    low = base - np.random.default_rng(44).uniform(0.5, 2, n)
    close = base
    return pd.DataFrame(
        {"high": high, "low": low, "close": close},
        index=dates,
    )


class TestDonchianChannel:
    def test_returns_three_series(self, trending_data):
        upper, lower, mid = donchian_channel(
            trending_data["high"], trending_data["low"], period=10
        )
        assert isinstance(upper, pd.Series)
        assert isinstance(lower, pd.Series)
        assert isinstance(mid, pd.Series)

    def test_upper_above_lower(self, trending_data):
        upper, lower, mid = donchian_channel(
            trending_data["high"], trending_data["low"], period=10
        )
        # After warmup period, upper should be >= lower
        valid = ~(upper.isna() | lower.isna())
        assert (upper[valid] >= lower[valid]).all()

    def test_mid_between_upper_and_lower(self, trending_data):
        upper, lower, mid = donchian_channel(
            trending_data["high"], trending_data["low"], period=10
        )
        valid = ~(upper.isna() | lower.isna())
        assert (mid[valid] >= lower[valid]).all()
        assert (mid[valid] <= upper[valid]).all()

    def test_warmup_nans(self, trending_data):
        period = 10
        upper, lower, mid = donchian_channel(
            trending_data["high"], trending_data["low"], period=period
        )
        # First (period-1) values should be NaN
        assert upper.iloc[: period - 1].isna().all()

    def test_upper_equals_rolling_max(self, trending_data):
        period = 10
        upper, _, _ = donchian_channel(
            trending_data["high"], trending_data["low"], period=period
        )
        expected = trending_data["high"].rolling(period).max()
        pd.testing.assert_series_equal(upper, expected)


class TestADX:
    def test_returns_three_series(self, trending_data):
        adx_val, plus_di, minus_di = adx(
            trending_data["high"], trending_data["low"], trending_data["close"], period=14
        )
        assert isinstance(adx_val, pd.Series)
        assert isinstance(plus_di, pd.Series)
        assert isinstance(minus_di, pd.Series)

    def test_adx_positive(self, trending_data):
        adx_val, _, _ = adx(
            trending_data["high"], trending_data["low"], trending_data["close"], period=14
        )
        valid = ~adx_val.isna()
        assert (adx_val[valid] >= 0).all()

    def test_trending_market_adx_above_zero(self, trending_data):
        adx_val, _, _ = adx(
            trending_data["high"], trending_data["low"], trending_data["close"], period=14
        )
        # In a trending market, ADX should be above 0 after warmup
        last_10 = adx_val.iloc[-10:]
        assert (last_10 > 0).all()

    def test_uptrend_plus_di_greater(self, trending_data):
        """In an uptrend, +DI should generally exceed -DI."""
        _, plus_di, minus_di = adx(
            trending_data["high"], trending_data["low"], trending_data["close"], period=14
        )
        # Check the latter portion of the series
        last_10_plus = plus_di.iloc[-10:].mean()
        last_10_minus = minus_di.iloc[-10:].mean()
        assert last_10_plus > last_10_minus
