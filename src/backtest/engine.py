# src/backtest/engine.py — Trading backtest engine with performance metrics

import numpy as np
import pandas as pd
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config

logger = logging.getLogger(__name__)


# ─── Backtest Engine ─────────────────────────────────────────────────────────

def run_backtest(df: pd.DataFrame, predictions: np.ndarray,
                 dates_test: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Simulate trading: long when prediction=1, cash when prediction=0.
    Returns a DataFrame with daily portfolio values and trade log.
    """
    test_df = df.loc[dates_test].copy()
    test_df['prediction'] = predictions
    test_df['next_return'] = test_df['Close'].pct_change().shift(-1)

    capital = config.INITIAL_CAPITAL
    position = 0.0       # shares held
    cash = capital
    in_trade = False
    entry_price = 0.0

    portfolio_values = []
    trades = []

    for i, (date, row) in enumerate(test_df.iterrows()):
        pred = row['prediction']
        price = row['Close']

        # Decision: enter long
        if pred == 1 and not in_trade:
            shares = (cash * config.POSITION_SIZE) / price
            cost = shares * price * (1 + config.TRANSACTION_COST)
            if cost <= cash:
                cash -= cost
                position = shares
                entry_price = price
                in_trade = True
                trades.append({
                    'date': date, 'type': 'BUY',
                    'price': price, 'shares': shares,
                    'capital': cash + position * price
                })

        # Decision: exit long
        elif pred == 0 and in_trade:
            proceeds = position * price * (1 - config.TRANSACTION_COST)
            pnl = proceeds - (position * entry_price)
            cash += proceeds
            trades.append({
                'date': date, 'type': 'SELL',
                'price': price, 'shares': position,
                'pnl': pnl,
                'return_pct': (price - entry_price) / entry_price * 100,
                'capital': cash
            })
            position = 0.0
            in_trade = False

        portfolio_value = cash + position * price
        portfolio_values.append({
            'date': date,
            'portfolio_value': portfolio_value,
            'cash': cash,
            'position_value': position * price,
            'close': price,
            'prediction': pred,
            'in_trade': int(in_trade)
        })

    # Close any open position at last price
    if in_trade and len(test_df) > 0:
        last_price = test_df['Close'].iloc[-1]
        proceeds = position * last_price * (1 - config.TRANSACTION_COST)
        cash += proceeds

    portfolio_df = pd.DataFrame(portfolio_values).set_index('date')
    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()

    logger.info(f"Backtest complete: {len(trades_df)} trade events")
    return portfolio_df, trades_df


# ─── Buy-and-Hold Benchmark ───────────────────────────────────────────────────

def buy_and_hold(df: pd.DataFrame, dates_test: pd.DatetimeIndex) -> pd.Series:
    test_df = df.loc[dates_test, 'Close']
    bh = config.INITIAL_CAPITAL * (test_df / test_df.iloc[0])
    return bh


# ─── Performance Metrics ─────────────────────────────────────────────────────

def calculate_metrics(portfolio_df: pd.DataFrame,
                       trades_df: pd.DataFrame,
                       benchmark: pd.Series) -> dict:
    pv = portfolio_df['portfolio_value']
    daily_returns = pv.pct_change().dropna()

    # Total return
    total_return = (pv.iloc[-1] - pv.iloc[0]) / pv.iloc[0] * 100
    bh_return = (benchmark.iloc[-1] - benchmark.iloc[0]) / benchmark.iloc[0] * 100

    # Annualised return
    n_days = len(pv)
    annual_return = ((pv.iloc[-1] / pv.iloc[0]) ** (252 / n_days) - 1) * 100

    # Sharpe ratio (risk-free = 0 for simplicity)
    sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(252)
              if daily_returns.std() > 0 else 0)

    # Sortino ratio
    downside = daily_returns[daily_returns < 0]
    sortino = (daily_returns.mean() / downside.std() * np.sqrt(252)
               if len(downside) > 0 and downside.std() > 0 else 0)

    # Max drawdown
    cummax = pv.cummax()
    drawdown = (pv - cummax) / cummax
    max_drawdown = drawdown.min() * 100

    # Win rate from completed trades
    completed = trades_df[trades_df['type'] == 'SELL'] if not trades_df.empty else pd.DataFrame()
    win_rate = 0.0
    avg_win = 0.0
    avg_loss = 0.0
    profit_factor = 0.0
    n_trades = 0

    if not completed.empty and 'pnl' in completed.columns:
        n_trades = len(completed)
        wins = completed[completed['pnl'] > 0]
        losses = completed[completed['pnl'] <= 0]
        win_rate = len(wins) / n_trades * 100 if n_trades > 0 else 0
        avg_win = wins['pnl'].mean() if len(wins) > 0 else 0
        avg_loss = losses['pnl'].mean() if len(losses) > 0 else 0
        gross_profit = wins['pnl'].sum()
        gross_loss = abs(losses['pnl'].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf

    # Calmar ratio
    calmar = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

    metrics = {
        "total_return_pct":      round(total_return, 2),
        "benchmark_return_pct":  round(bh_return, 2),
        "alpha_pct":             round(total_return - bh_return, 2),
        "annual_return_pct":     round(annual_return, 2),
        "sharpe_ratio":          round(sharpe, 3),
        "sortino_ratio":         round(sortino, 3),
        "calmar_ratio":          round(calmar, 3),
        "max_drawdown_pct":      round(max_drawdown, 2),
        "win_rate_pct":          round(win_rate, 2),
        "n_trades":              n_trades,
        "avg_win_usd":           round(avg_win, 2),
        "avg_loss_usd":          round(avg_loss, 2),
        "profit_factor":         round(profit_factor, 3) if profit_factor != np.inf else 999,
        "final_capital_usd":     round(pv.iloc[-1], 2),
        "initial_capital_usd":   config.INITIAL_CAPITAL,
        "n_days_tested":         n_days,
    }

    logger.info(f"Metrics: Return={total_return:.1f}% | Sharpe={sharpe:.2f} "
                f"| MaxDD={max_drawdown:.1f}% | WinRate={win_rate:.1f}%")
    return metrics


if __name__ == "__main__":
    from src.data.collector import get_stock_data
    from src.features.engineer import engineer_features, get_feature_columns
    from src.models.trainer import train_all_models, select_best_model

    df = get_stock_data("AAPL")
    df = engineer_features(df)
    feat_cols = get_feature_columns(df)
    results, *_ = train_all_models(df, feat_cols)
    best_name, best = select_best_model(results)

    portfolio_df, trades_df = run_backtest(df, best['y_pred'], best['dates_test'])
    benchmark = buy_and_hold(df, best['dates_test'])
    metrics = calculate_metrics(portfolio_df, trades_df, benchmark)
    for k, v in metrics.items():
        print(f"{k:30s} {v}")
