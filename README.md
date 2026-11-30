# Regime-Based Portfolio Optimization

A Python and Streamlit project that uses a three-state Gaussian hidden Markov
model to forecast next-session SPY market regimes from daily returns and
volatility. The strategy uses those forecasts to allocate between SPY and cash.

## Run Locally

From the directory containing the Python scripts, install the dependencies:

```bash
python -m pip install numpy pandas scipy scikit-learn hmmlearn yfinance streamlit
```

Download SPY data, fit the model, generate the backtest, and launch the dashboard:

```bash
python data.py && python regime_model.py && python portfolio_optimization.py \
  && python -m streamlit run dashboard.py
```

## Use the Dashboard

- **Latest Signal** shows the next-session SPY and cash targets, expected SPY
  return, regime probabilities, and the date of the latest input.
- **Risk Aversion** defaults to 30. Moving the slider recalculates the
  regime-based allocation and backtest results using the existing forecasts.
- **Refresh Market Data** fetches updated data and rebuilds the forecasts.
  Check **Based on data through** for the latest session included. The
  downloader excludes the current calendar date in New York to avoid using
  an incomplete daily bar.

## Strategies Compared

| Portfolio | Allocation rule |
|---|---|
| SPY Buy and Hold | Holds 100% SPY throughout the backtest. |
| Regime-Based Strategy | Adjusts SPY exposure using the model’s next-session return and variance forecasts. |
| Constant SPY Allocation | Holds a fixed SPY weight equal to the regime strategy’s average exposure over the backtest. This is a retrospective benchmark and updates when risk aversion changes. |
| Volatility Target (10%) | Uses trailing 20-session SPY volatility to size exposure toward a 10% annualized volatility target, capped at 100% SPY. |

The dashboard compares total return, maximum drawdown, annualized Sharpe ratio,
and realized annualized volatility. The backtest applies each signal to the
following session’s close-to-close return, which assumes execution at the close
used to form the signal. Cash earns zero and trading costs are excluded.