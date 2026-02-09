"""Interactive Brokers data provider for futures contracts."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.data.provider import DataProvider
from src.models.schemas import OHLCVSeries

logger = logging.getLogger(__name__)

# Bar size mappings for IBKR API
BAR_SIZES = {
    "1min": "1 min",
    "5min": "5 mins",
    "15min": "15 mins",
    "1h": "1 hour",
    "1d": "1 day",
}


class IBKRProvider(DataProvider):
    """
    Data provider using Interactive Brokers TWS/Gateway via ib_insync.

    Falls back to cached CSV files if TWS is not running.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 7497,  # 7497=paper, 7496=live
        client_id: int = 1,
        cache_dir: str = "data/ibkr_cache",
    ):
        self.host = host
        self.port = port
        self.client_id = client_id
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._ib = None

    def _connect(self):
        """Lazily connect to TWS/Gateway."""
        if self._ib is not None:
            return

        try:
            from ib_insync import IB

            self._ib = IB()
            self._ib.connect(self.host, self.port, clientId=self.client_id)
            logger.info("Connected to IBKR at %s:%d", self.host, self.port)
        except Exception as e:
            logger.warning("Could not connect to IBKR: %s. Using cached data.", e)
            self._ib = None

    def _cache_path(self, ticker: str, bar_size: str, start: str, end: str) -> Path:
        safe_bar = bar_size.replace(" ", "_")
        return self.cache_dir / f"{ticker}_{safe_bar}_{start}_{end}.csv"

    def get_historical_data(
        self,
        ticker: str,
        start_date: datetime,
        end_date: datetime | None = None,
        bar_size: str = "1d",
    ) -> OHLCVSeries:
        """
        Fetch historical data from IBKR or cache.

        Args:
            ticker: Futures symbol (e.g., "MGC").
            start_date: Start date.
            end_date: End date (defaults to now).
            bar_size: Bar size key ("1min", "5min", "15min", "1h", "1d").

        Returns:
            OHLCVSeries with the requested data.
        """
        if end_date is None:
            end_date = datetime.now()

        start_str = start_date.strftime("%Y%m%d")
        end_str = end_date.strftime("%Y%m%d")

        # Check cache first
        cache_file = self._cache_path(ticker, bar_size, start_str, end_str)
        if cache_file.exists():
            logger.info("Loading cached data from %s", cache_file)
            df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            return OHLCVSeries(ticker=ticker, data=df)

        # Try IBKR connection
        self._connect()
        if self._ib is None:
            # Try to find any cached file for this ticker
            fallback = self._find_cached(ticker, bar_size)
            if fallback is not None:
                return fallback
            raise ValueError(
                f"No IBKR connection and no cached data for {ticker}"
            )

        df = self._fetch_from_ibkr(ticker, start_date, end_date, bar_size)

        # Cache the result
        df.to_csv(cache_file)
        logger.info("Cached data to %s", cache_file)

        return OHLCVSeries(ticker=ticker, data=df)

    def get_multiple_tickers(
        self,
        tickers: list[str],
        start_date: datetime,
        end_date: datetime | None = None,
    ) -> dict[str, OHLCVSeries]:
        result = {}
        for ticker in tickers:
            try:
                result[ticker] = self.get_historical_data(ticker, start_date, end_date)
            except ValueError:
                continue
        return result

    def get_multiple_timeframes(
        self,
        ticker: str,
        start_date: datetime,
        end_date: datetime | None = None,
    ) -> dict[str, pd.DataFrame]:
        """
        Fetch data at multiple timeframes.

        Returns:
            Dict of bar_size -> DataFrame.
        """
        result = {}
        for bar_size in BAR_SIZES:
            try:
                series = self.get_historical_data(
                    ticker, start_date, end_date, bar_size
                )
                result[bar_size] = series.data
            except ValueError:
                continue
        return result

    def _fetch_from_ibkr(
        self,
        ticker: str,
        start_date: datetime,
        end_date: datetime,
        bar_size: str,
    ) -> pd.DataFrame:
        """Fetch data from IBKR TWS/Gateway."""
        from ib_insync import ContFuture

        contract = ContFuture(ticker, "CME")
        self._ib.qualifyContracts(contract)

        ibkr_bar_size = BAR_SIZES.get(bar_size, "1 day")
        duration_days = (end_date - start_date).days
        duration_str = f"{duration_days} D"

        bars = self._ib.reqHistoricalData(
            contract,
            endDateTime=end_date.strftime("%Y%m%d %H:%M:%S"),
            durationStr=duration_str,
            barSizeSetting=ibkr_bar_size,
            whatToShow="TRADES",
            useRTH=False,
            formatDate=1,
        )

        if not bars:
            raise ValueError(f"No data returned from IBKR for {ticker}")

        df = pd.DataFrame(
            {
                "open": [b.open for b in bars],
                "high": [b.high for b in bars],
                "low": [b.low for b in bars],
                "close": [b.close for b in bars],
                "volume": [b.volume for b in bars],
            },
            index=pd.to_datetime([b.date for b in bars]),
        )

        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        return df

    def _find_cached(self, ticker: str, bar_size: str) -> OHLCVSeries | None:
        """Find any cached file for this ticker/bar_size."""
        safe_bar = bar_size.replace(" ", "_")
        pattern = f"{ticker}_{safe_bar}_*.csv"
        files = sorted(self.cache_dir.glob(pattern))
        if files:
            df = pd.read_csv(files[-1], index_col=0, parse_dates=True)
            logger.info("Using fallback cache: %s", files[-1])
            return OHLCVSeries(ticker=ticker, data=df)
        return None

    def disconnect(self):
        """Disconnect from IBKR."""
        if self._ib is not None:
            self._ib.disconnect()
            self._ib = None
