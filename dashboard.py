import pandas as pd
import streamlit as st


st.title("Portfolio Dashboard")

st.subheader("Backtest Performance")
portfolio_labels = {
    "Simple_Return": "SPY Buy and Hold",
    "Strategy_Return": "Regime-Based Strategy",
    "Constant_Weight_Return": "Constant SPY Allocation",
}

performance_metrics = pd.read_csv("performance_metrics.csv")
performance_metrics["Portfolio"] = performance_metrics["Portfolio"].replace(
    portfolio_labels
)
display_metrics = performance_metrics.copy()
display_metrics["Total_Return"] = display_metrics["Total_Return"].map("{:.2%}".format)
display_metrics["Max_Drawdown"] = display_metrics["Max_Drawdown"].map("{:.2%}".format)
display_metrics["Annualized_Sharpe"] = (
    display_metrics["Annualized_Sharpe"].map("{:.3f}".format)
)

st.dataframe(display_metrics)
st.caption("The constant SPY allocation uses the strategy's average SPY weight over the backtest period. The remaining allocation is held in cash.")


st.subheader("Portfolio Growth")
equity_curves = pd.read_csv(
    "equity_curves.csv", index_col="Date", parse_dates=["Date"]
)
chart_curves = equity_curves.rename(columns=portfolio_labels)

st.line_chart(
    chart_curves,
    x_label="Trading date",
    y_label="Growth of $1",
)

st.subheader("Strategy Allocation to SPY")
spy_weights = pd.read_csv(
    "spy_weights.csv", index_col="Date", parse_dates=["Date"]
)

st.line_chart(
    spy_weights["Applied_SPY_Weight"] * 100,
    x_label="Trading Date",
    y_label="SPY Allocation (%)"
)

st.subheader("Market Regime Probabilities")
test_regimes = pd.read_csv(
    "test_regimes.csv", index_col="Date", parse_dates=["Date"]
)

chart_test_regimes = test_regimes.rename(columns={
    "Prob_Regime_0": "Moderate",
    "Prob_Regime_1": "Bullish / Low Volatility",
    "Prob_Regime_2": "Bearish / High Volatility",
})

regime_labels = ["Moderate", "Bullish / Low Volatility", "Bearish / High Volatility"]
selected_regimes = []

first_date = test_regimes.index.min().date()
last_date = test_regimes.index.max().date()

regime_date_range = st.slider(
    "Regime chart date range",
    value=(first_date, last_date),
    min_value=first_date,
    max_value=last_date,
)

for label in regime_labels:
    if st.checkbox(label, value=True):
        selected_regimes.append(label)

if selected_regimes:
    start_date, end_date = regime_date_range
    visible_regimes = chart_test_regimes.loc[
        pd.Timestamp(start_date):pd.Timestamp(end_date), selected_regimes
    ]
    if visible_regimes.empty:
        st.caption("No trading days in selected data range")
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