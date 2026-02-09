"""Extended performance metrics for futures strategies."""

import numpy as np
import pandas as pd

from src.backtest.metrics import (
    calculate_cagr,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
)
from src.futures.models import FuturesBacktestResult, FuturesTrade


def calmar_ratio(
    initial_capital: float,
    final_value: float,
    years: float,
    max_dd: float,
) -> float:
    """CAGR / Max Drawdown."""
    if max_dd <= 0 or years <= 0:
        return 0.0
    cagr = calculate_cagr(initial_capital, final_value, years)
    return cagr / max_dd


def recovery_factor(net_profit: float, max_dd_dollars: float) -> float:
    """Net Profit / Max Drawdown (in dollars)."""
    if max_dd_dollars <= 0:
        return 0.0
    return net_profit / max_dd_dollars


def expectancy(trades: list[FuturesTrade]) -> float:
    """Average win * win_rate - average loss * loss_rate."""
    if not trades:
        return 0.0

    wins = [t.pnl for t in trades if t.pnl > 0]
    losses = [t.pnl for t in trades if t.pnl <= 0]

    total = len(trades)
    win_rate = len(wins) / total
    loss_rate = len(losses) / total

    avg_win = np.mean(wins) if wins else 0.0
    avg_loss = abs(np.mean(losses)) if losses else 0.0

    return avg_win * win_rate - avg_loss * loss_rate


def return_skewness(trades: list[FuturesTrade]) -> float:
    """Skewness of trade returns."""
    if len(trades) < 3:
        return 0.0
    pnls = [t.pnl for t in trades]
    return float(pd.Series(pnls).skew())


def monte_carlo(
    trades: list[FuturesTrade],
    initial_capital: float,
    n_simulations: int = 1000,
    seed: int | None = None,
) -> dict:
    """
    Monte Carlo simulation by resampling trade sequences.

    Shuffles the order of trades N times to produce confidence intervals
    for key metrics (final equity, max drawdown, Sharpe).

    Args:
        trades: List of completed trades.
        initial_capital: Starting equity.
        n_simulations: Number of random reshuffles.
        seed: Random seed for reproducibility.

    Returns:
        Dict with percentile distributions for final_equity, max_drawdown,
        and sharpe_ratio.
    """
    if not trades:
        return {
            "final_equity": {"p5": initial_capital, "p50": initial_capital, "p95": initial_capital},
            "max_drawdown_pct": {"p5": 0.0, "p50": 0.0, "p95": 0.0},
            "sharpe_ratio": {"p5": 0.0, "p50": 0.0, "p95": 0.0},
        }

    rng = np.random.default_rng(seed)
    pnls = np.array([t.pnl for t in trades])

    final_equities = []
    max_drawdowns = []
    sharpes = []

    for _ in range(n_simulations):
        shuffled = rng.permutation(pnls)
        equity_curve = initial_capital + np.cumsum(shuffled)
        equity_series = pd.Series(equity_curve)

        final_equities.append(equity_curve[-1])

        peak = equity_series.expanding().max()
        dd = (peak - equity_series) / peak
        max_drawdowns.append(dd.max())

        returns = equity_series.pct_change().dropna()
        if len(returns) > 1 and returns.std() > 0:
            sharpes.append(float(returns.mean() / returns.std() * np.sqrt(252)))
        else:
            sharpes.append(0.0)

    def percentiles(arr):
        return {
            "p5": float(np.percentile(arr, 5)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
        }

    return {
        "final_equity": percentiles(final_equities),
        "max_drawdown_pct": percentiles(np.array(max_drawdowns) * 100),
        "sharpe_ratio": percentiles(sharpes),
    }


def calculate_futures_metrics(
    result: FuturesBacktestResult,
    risk_free_rate: float = 0.0,
) -> dict:
    """Calculate all futures-specific metrics."""
    returns = result.equity_curve.pct_change().dropna()

    if len(result.equity_curve) > 1:
        start = result.equity_curve.index[0]
        end = result.equity_curve.index[-1]
        years = (end - start).days / 365.25
    else:
        years = 0

    max_dd = calculate_max_drawdown(result.equity_curve)
    net_profit = result.final_value - result.initial_capital

    # Max DD in dollars
    peak = result.equity_curve.expanding().max()
    dd_dollars = (peak - result.equity_curve).max()

    wins = [t for t in result.trades if t.pnl > 0]
    losses = [t for t in result.trades if t.pnl <= 0]
    total_trades = len(result.trades)

    return {
        "total_return_pct": (
            (result.final_value - result.initial_capital) / result.initial_capital * 100
            if result.initial_capital > 0
            else 0.0
        ),
        "cagr_pct": calculate_cagr(result.initial_capital, result.final_value, years) * 100,
        "sharpe_ratio": calculate_sharpe_ratio(returns, risk_free_rate),
        "sortino_ratio": calculate_sortino_ratio(returns, risk_free_rate),
        "max_drawdown_pct": max_dd * 100,
        "calmar_ratio": calmar_ratio(result.initial_capital, result.final_value, years, max_dd),
        "recovery_factor": recovery_factor(net_profit, dd_dollars),
        "expectancy": expectancy(result.trades),
        "return_skewness": return_skewness(result.trades),
        "win_rate_pct": len(wins) / total_trades * 100 if total_trades > 0 else 0.0,
        "profit_factor": (
            sum(t.pnl for t in wins) / abs(sum(t.pnl for t in losses))
            if losses and sum(t.pnl for t in losses) != 0
            else float("inf") if wins else 0.0
        ),
        "num_trades": total_trades,
        "avg_win": np.mean([t.pnl for t in wins]) if wins else 0.0,
        "avg_loss": np.mean([t.pnl for t in losses]) if losses else 0.0,
        "total_commission": sum(t.commission for t in result.trades),
        "total_slippage": sum(t.slippage for t in result.trades),
    }
