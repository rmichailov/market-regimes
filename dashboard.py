import pandas as pd
import streamlit as st
from pathlib import Path
import subprocess
import sys


st.title("Portfolio Dashboard")
if st.button("Refresh market data"):
    project_dir = Path(__file__).resolve().parent

    with st.spinner("Downloading SPY data and recalculating signals..."):
        for script in ("data.py", "regime_model.py", "portfolio_optimization.py"):
            try:
                subprocess.run(
                    [sys.executable, script],
                    cwd=project_dir,
                    check=True,
                )
            except (subprocess.CalledProcessError, OSError):
                st.error(f"Refresh failed while running {script}. Check the terminal for details.")
                st.stop()

    st.success("Market data and signals refreshed.")

spy_weights = pd.read_csv(
    "spy_weights.csv", index_col="Date", parse_dates=["Date"]
)

risk_aversion = st.slider("Risk aversion", min_value=1, max_value=100, value=30)
slider_target_weights = (
    spy_weights["Expected_SPY_Return"]
    / (risk_aversion * spy_weights["Expected_SPY_Variance"])
).clip(lower=0, upper=1)
slider_applied_weights = slider_target_weights.shift(1)
slider_strategy_returns = slider_applied_weights * spy_weights["Simple_Return"]

volatility_target_weights = (0.1/(spy_weights["Volatility"] * (252 ** 0.5))).clip(
    lower=0, upper=1
)

volatility_applied_weights = volatility_target_weights.shift(1)
volatility_strategy_returns = (
    volatility_applied_weights * spy_weights["Simple_Return"]
)

evaluation_returns = pd.DataFrame({
    "Simple_Return": spy_weights["Simple_Return"],
    "Strategy_Return": slider_strategy_returns,
    "Volatility_Only_Return" : volatility_strategy_returns
}).dropna()

average_spy_weight = slider_applied_weights.loc[evaluation_returns.index].mean()

evaluation_returns["Constant_Weight_Return"] = (
    evaluation_returns["Simple_Return"] * average_spy_weight
)
equity_curves = (1 + evaluation_returns).cumprod()

st.subheader("Latest Signal")

signal_date = spy_weights.index.max()
target_spy_weight = slider_target_weights.loc[signal_date]
target_cash_weight = 1 - target_spy_weight

spy_card, cash_card = st.columns(2)
spy_card.metric("Next-session SPY target", f"{target_spy_weight:.2%}")
cash_card.metric("Next-session cash target", f"{target_cash_weight:.2%}")

expected_spy_return = spy_weights.loc[signal_date, "Expected_SPY_Return"]
st.write(f"Model’s expected SPY return next session: {expected_spy_return:+.4%}")

st.subheader("Next Session Regime Probabilities")
regime_0, regime_1, regime_2 = st.columns(3)

moderate_prob = spy_weights.loc[signal_date, "Forecast_Prob_Regime_0"]
bullish_prob = spy_weights.loc[signal_date, "Forecast_Prob_Regime_1"]
bearish_prob = spy_weights.loc[signal_date, "Forecast_Prob_Regime_2"]

regime_0.metric("Moderate", f"{moderate_prob:.2%}")
regime_1.metric("Bullish / Low Volatility", f"{bullish_prob:.2%}")
regime_2.metric("Bearish / High Volatility", f"{bearish_prob:.2%}")

st.caption(f"Based on data through {signal_date:%B %d, %Y}.")



st.subheader("Backtest Performance")
# Use the same portfolio names in the metrics table and growth chart.
portfolio_labels = {
    "Simple_Return": "SPY Buy and Hold",
    "Strategy_Return": "Regime-Based Strategy",
    "Constant_Weight_Return": "Constant SPY Allocation",
    "Volatility_Only_Return": "Volatility Target (10%)",
}

running_peaks = equity_curves.cummax().clip(lower=1.0)
drawdowns = equity_curves / running_peaks - 1

performance_metrics = pd.DataFrame({
    "Total_Return": equity_curves.iloc[-1] - 1,
    "Max_Drawdown": drawdowns.min(),
    "Annualized_Sharpe": (
        evaluation_returns.mean() / evaluation_returns.std() * (252 ** 0.5)
    ),
    "Annualized_Volatility": evaluation_returns.std() * (252 ** 0.5),
}).rename_axis("Portfolio").reset_index()

performance_metrics["Portfolio"] = performance_metrics["Portfolio"].replace(
    portfolio_labels
)
# Format a display copy so the underlying metrics stay numeric.
display_metrics = performance_metrics.copy()
display_metrics["Total_Return"] = display_metrics["Total_Return"].map("{:.2%}".format)
display_metrics["Max_Drawdown"] = display_metrics["Max_Drawdown"].map("{:.2%}".format)
display_metrics["Annualized_Sharpe"] = (
    display_metrics["Annualized_Sharpe"].map("{:.3f}".format)
)
display_metrics["Annualized_Volatility"] = (
    display_metrics["Annualized_Volatility"].map("{:.2%}".format)
)

st.dataframe(display_metrics)
st.caption(
    "**SPY Buy and Hold** — Invests 100% in SPY and holds it throughout the backtest."
)
st.caption(
    "**Regime-Based Strategy** — Adjusts its SPY weight each session using the "
    "model's forecast for that session. The rest stays in cash."
)
st.caption(
    "**Constant SPY Allocation** — Rebalances daily to a fixed SPY weight equal "
    "to the regime-based strategy's average SPY exposure over the full backtest. "
    "The rest stays in cash. This is a retrospective benchmark."
)

st.subheader("Portfolio Growth")
# Use trading dates as the index for the chart's x-axis.
chart_curves = equity_curves.rename(columns=portfolio_labels)

# Compare how $1 invested at the start of the backtest grew in each portfolio.
st.line_chart(
    chart_curves,
    x_label="Trading date",
    y_label="Growth of $1",
)

st.subheader("Strategy Allocation to SPY")
allocation_chart = pd.DataFrame({
    "Regime-Based Strategy": slider_applied_weights,
    "Volatility Target (10%)": volatility_applied_weights,
}).loc[evaluation_returns.index] * 100

# Plot the weight used to calculate each day's strategy return as a percentage.
st.line_chart(
    allocation_chart,
    x_label="Trading Date",
    y_label="SPY Allocation (%)"
)

st.subheader("Market Regime Probabilities")
test_regimes = pd.read_csv(
    "test_regimes.csv", index_col="Date", parse_dates=["Date"]
)

# Give the filtered regime probabilities readable labels for the controls and chart.
chart_test_regimes = test_regimes.rename(columns={
    "Prob_Regime_0": "Moderate",
    "Prob_Regime_1": "Bullish / Low Volatility",
    "Prob_Regime_2": "Bearish / High Volatility",
})

regime_labels = ["Moderate", "Bullish / Low Volatility", "Bearish / High Volatility"]
selected_regimes = []

# Limit the slider to the available dates and show the full period by default.
first_date = test_regimes.index.min().date()
last_date = test_regimes.index.max().date()

regime_date_range = st.slider(
    "Regime chart date range",
    value=(first_date, last_date),
    min_value=first_date,
    max_value=last_date,
)

# Start with all regimes checked and collect the ones selected for display.
for label in regime_labels:
    if st.checkbox(label, value=True):
        selected_regimes.append(label)

if selected_regimes:
    start_date, end_date = regime_date_range
    # Convert the slider dates to timestamps to match the trading-date index.
    visible_regimes = chart_test_regimes.loc[
        pd.Timestamp(start_date):pd.Timestamp(end_date), selected_regimes
    ]
    if visible_regimes.empty:
        st.caption("No trading days in selected data range")
    # A single trading day has no line segment, so show its values in a table.
    elif len(visible_regimes) == 1:
        st.dataframe(visible_regimes.style.format("{:.2%}"))
    else:
        st.line_chart(
            visible_regimes * 100,
            x_label="Trading Date",
            y_label="Regime Probability (%)",
        )
else:
    st.caption("Select at least one regime to display")