"""Pydantic schemas for futures API endpoints."""

from pydantic import BaseModel, Field


class FuturesBacktestRequest(BaseModel):
    """Request for running a futures backtest."""

    strategy: str = Field(
        default="mgc_breakout",
        description="Strategy name (mgc_breakout, mgc_ma_crossover, mgc_rsi_reversion)",
    )
    ticker: str = Field(default="MGC", description="Futures symbol")
    start_date: str = Field(..., description="Start date (YYYY-MM-DD)")
    end_date: str | None = Field(default=None, description="End date (YYYY-MM-DD)")
    initial_capital: float = Field(default=25000.0, ge=0)
    params: dict = Field(default_factory=dict, description="Strategy parameter overrides")


class FuturesTradeResponse(BaseModel):
    """A completed futures trade."""

    direction: str
    entry_price: float
    exit_price: float
    contracts: int
    entry_time: str
    exit_time: str
    pnl: float
    exit_reason: str
    commission: float
    slippage: float


class FuturesMetricsResponse(BaseModel):
    """Performance metrics for a futures backtest."""

    total_return_pct: float
    cagr_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    calmar_ratio: float
    recovery_factor: float
    expectancy: float
    return_skewness: float
    win_rate_pct: float
    profit_factor: float | str
    num_trades: int
    avg_win: float
    avg_loss: float
    total_commission: float
    total_slippage: float


class EquityPoint(BaseModel):
    """A single point on the equity curve."""

    date: str
    value: float


class FuturesBacktestResponse(BaseModel):
    """Response from a futures backtest."""

    initial_capital: float
    final_value: float
    metrics: FuturesMetricsResponse
    trades: list[FuturesTradeResponse]
    equity_curve: list[EquityPoint]


class FuturesStrategyInfo(BaseModel):
    """Info about an available futures strategy."""

    name: str
    description: str
    parameters: dict[str, str]


class FuturesStrategiesResponse(BaseModel):
    """List of available futures strategies."""

    strategies: list[FuturesStrategyInfo]


class WalkForwardRequest(BaseModel):
    """Request for walk-forward optimization."""

    strategy: str = Field(default="mgc_breakout")
    ticker: str = Field(default="MGC")
    start_date: str = Field(..., description="Start date (YYYY-MM-DD)")
    end_date: str | None = Field(default=None)
    initial_capital: float = Field(default=25000.0, ge=0)
    train_days: int = Field(default=252, ge=30)
    test_days: int = Field(default=63, ge=10)
    param_grid: dict = Field(default_factory=dict, description="Param name -> list of values")


class WalkForwardWindowResponse(BaseModel):
    """Results for a single walk-forward window."""

    train_start: str
    train_end: str
    test_start: str
    test_end: str
    best_params: dict
    train_sharpe: float
    test_metrics: dict


class WalkForwardResponse(BaseModel):
    """Walk-forward optimization results."""

    windows: list[WalkForwardWindowResponse]
    oos_metrics: dict
    oos_equity_curve: list[EquityPoint]


class MonteCarloRequest(BaseModel):
    """Request for Monte Carlo simulation."""

    strategy: str = Field(default="mgc_breakout")
    ticker: str = Field(default="MGC")
    start_date: str = Field(..., description="Start date (YYYY-MM-DD)")
    end_date: str | None = Field(default=None)
    initial_capital: float = Field(default=25000.0, ge=0)
    n_simulations: int = Field(default=1000, ge=100, le=10000)
    params: dict = Field(default_factory=dict)


class MonteCarloResponse(BaseModel):
    """Monte Carlo simulation results."""

    backtest_metrics: dict
    monte_carlo: dict  # final_equity, max_drawdown_pct, sharpe_ratio percentiles


class PaperTradeStatusResponse(BaseModel):
    """Paper trading status."""

    equity: float
    position: dict | None
    total_trades: int
    total_pnl: float
