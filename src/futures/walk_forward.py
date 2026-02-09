"""Walk-forward optimization for futures strategies."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import pandas as pd

from src.futures.engine import FuturesBacktestEngine
from src.futures.metrics import calculate_futures_metrics
from src.futures.models import FuturesBacktestResult, FuturesContract


@dataclass
class WalkForwardWindow:
    """Results for a single walk-forward window."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    best_params: dict
    train_sharpe: float
    test_result: FuturesBacktestResult
    test_metrics: dict


@dataclass
class WalkForwardResult:
    """Aggregated walk-forward optimization results."""

    windows: list[WalkForwardWindow]
    oos_equity_curve: pd.Series  # Out-of-sample equity concatenated
    oos_metrics: dict  # Metrics on concatenated OOS results


def walk_forward(
    strategy_class,
    data: pd.DataFrame,
    contract: FuturesContract,
    param_grid: dict[str, list],
    train_days: int = 252,
    test_days: int = 63,
    initial_capital: float = 25000.0,
    optimize_metric: str = "sharpe_ratio",
) -> WalkForwardResult:
    """
    Rolling walk-forward optimization.

    1. Split data into rolling train/test windows.
    2. Grid-search params on train window (optimize by metric).
    3. Run best params on test window.
    4. Roll forward, repeat.
    5. Concatenate all out-of-sample results.

    Args:
        strategy_class: FuturesStrategy subclass to instantiate.
        data: Full DataFrame with OHLCV columns, datetime index.
        contract: Futures contract spec.
        param_grid: Dict of param_name -> list of values to search.
        train_days: Number of bars in training window.
        test_days: Number of bars in test window.
        initial_capital: Starting equity.
        optimize_metric: Metric to maximize during training.

    Returns:
        WalkForwardResult with per-window and aggregated results.
    """
    engine = FuturesBacktestEngine(contract=contract, initial_capital=initial_capital)

    # Generate all param combinations
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    param_combos = [dict(zip(param_names, combo)) for combo in itertools.product(*param_values)]

    windows: list[WalkForwardWindow] = []
    total_bars = len(data)
    start_idx = 0

    while start_idx + train_days + test_days <= total_bars:
        train_end_idx = start_idx + train_days
        test_end_idx = train_end_idx + test_days

        train_data = data.iloc[start_idx:train_end_idx]
        test_data = data.iloc[train_end_idx:test_end_idx]

        # Grid search on training data
        best_sharpe = -float("inf")
        best_params = param_combos[0] if param_combos else {}

        for params in param_combos:
            strategy = strategy_class(**params)
            result = engine.run(strategy, train_data)
            metrics = calculate_futures_metrics(result)
            metric_val = metrics.get(optimize_metric, 0.0)
            if metric_val > best_sharpe:
                best_sharpe = metric_val
                best_params = params

        # Run best params on test data
        best_strategy = strategy_class(**best_params)
        test_result = engine.run(best_strategy, test_data)
        test_metrics = calculate_futures_metrics(test_result)

        windows.append(
            WalkForwardWindow(
                train_start=train_data.index[0],
                train_end=train_data.index[-1],
                test_start=test_data.index[0],
                test_end=test_data.index[-1],
                best_params=best_params,
                train_sharpe=best_sharpe,
                test_result=test_result,
                test_metrics=test_metrics,
            )
        )

        start_idx += test_days  # Roll forward by test window size

    # Concatenate OOS equity curves
    if windows:
        oos_curves = []
        running_equity = initial_capital
        for w in windows:
            # Adjust equity curve to start from running equity
            offset = running_equity - w.test_result.equity_curve.iloc[0]
            adjusted = w.test_result.equity_curve + offset
            oos_curves.append(adjusted)
            running_equity = adjusted.iloc[-1]

        oos_equity = pd.concat(oos_curves)
        # Remove duplicate indices
        oos_equity = oos_equity[~oos_equity.index.duplicated(keep="last")]

        # Compute OOS metrics on the combined curve
        all_trades = []
        for w in windows:
            all_trades.extend(w.test_result.trades)

        peak = oos_equity.expanding().max()
        dd_curve = (peak - oos_equity) / peak

        from src.futures.models import FuturesBacktestResult

        combined_result = FuturesBacktestResult(
            initial_capital=initial_capital,
            final_value=oos_equity.iloc[-1],
            trades=all_trades,
            equity_curve=oos_equity,
            drawdown_curve=dd_curve,
        )
        oos_metrics = calculate_futures_metrics(combined_result)
    else:
        oos_equity = pd.Series(dtype=float)
        oos_metrics = {}

    return WalkForwardResult(
        windows=windows,
        oos_equity_curve=oos_equity,
        oos_metrics=oos_metrics,
    )
