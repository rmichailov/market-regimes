import pandas as pd
import numpy as np


# Load test-period regime probabilities with trading dates as the index.
df = pd.read_csv("test_regimes.csv", index_col=0, parse_dates=True)

# Check that the three filtered probabilities sum to one on each date.
row_sums = np.sum(df[["Prob_Regime_0", "Prob_Regime_1", "Prob_Regime_2"]], axis=1)
print(np.allclose(row_sums, 1.0))

# Load the fitted transition matrix. Rows are current regimes and columns are
# next-session regimes. The expected shape is (3, 3).
transition_matrix = np.load("transition_matrix.npy")
print("Transition matrix dimensions: ", transition_matrix.shape)

# Project each day's filtered probabilities forward by one trading session.
filtered_probs = np.array(df[["Prob_Regime_0", "Prob_Regime_1", "Prob_Regime_2"]])
forecast_probs = filtered_probs @ transition_matrix


# Inspect the forecast shape and first row, then check all row sums.
print("Forecast probabilities shape:", forecast_probs.shape)
print("First forecast:", forecast_probs[0])
print(np.allclose(forecast_probs.sum(axis=1), 1.0))

train = pd.read_csv("train_regimes.csv")

# Convert daily log returns to simple returns before estimating regime statistics.
train["Simple_Return"] = np.expm1(train["Log_Return"])

# Estimate each regime's mean daily return and sample variance on training data.
regime_stats = train.groupby("Regime")["Simple_Return"].agg(["mean", "var"])
print("Regime stats: ", regime_stats)
print()

# Weight the training regime means by the next-session forecast probabilities.
expected_returns = forecast_probs @ regime_stats["mean"].to_numpy()
# Store next-session estimates on the date the signal was calculated.
df["Expected_SPY_Return"] = expected_returns
df["Forecast_Prob_Regime_0"] = forecast_probs[:, 0]
df["Forecast_Prob_Regime_1"] = forecast_probs[:, 1]
df["Forecast_Prob_Regime_2"] = forecast_probs[:, 2]

# Check the first vectorized result against a single-row dot product.
first_expected_return = regime_stats["mean"].to_numpy() @ forecast_probs[0]
print("Expected returns shape: ", expected_returns.shape)
print(np.isclose(expected_returns[0], first_expected_return))

regime_stats_mean = regime_stats["mean"].to_numpy()
regime_stats_var = regime_stats["var"].to_numpy()

# Apply the law of total variance. Weight each regime's variance and squared
# distance from the overall forecast mean by that regime's forecast probability.
squared_mean_difference = (regime_stats_mean - expected_returns[:, None]) ** 2
expected_variance = forecast_probs * (regime_stats_var + squared_mean_difference)
expected_variances = expected_variance.sum(axis=1)
df["Expected_SPY_Variance"] = expected_variances
print("Expected variance shape: ", expected_variances.shape)
print("First expected variance: ", expected_variances[0])

# Compute mean-variance SPY weights at the default risk aversion of 30.
# Cap exposure between 0% and 100%, with the remaining weight held in cash.
risk_aversion = 30
raw_spy_weights = expected_returns/(risk_aversion * expected_variances)
spy_weights = np.clip(raw_spy_weights, 0, 1)
print("Latest expected SPY return:", expected_returns[-1])
print("Latest raw SPY weight:", raw_spy_weights[-1])
print("Latest clipped SPY weight:", spy_weights[-1])
print("spy_weights shape: ", spy_weights.shape)
print("Minimum SPY weight:", spy_weights.min())
print("Maximum SPY weight:", spy_weights.max())

# Store the target on its signal date. Shift it one row to align it with the
# following session's close-to-close return.
df["Target_SPY_Weight"] = spy_weights
df["Applied_SPY_Weight"] = df["Target_SPY_Weight"].shift(1)
print(df[["Target_SPY_Weight", "Applied_SPY_Weight"]].head())

# The applied SPY weight earns the realized simple return. Cash earns zero.
df["Simple_Return"] = np.expm1(df["Log_Return"])
df["Strategy_Return"] = df["Simple_Return"] * df["Applied_SPY_Weight"]

# Use a common set of dates for the strategy and SPY buy-and-hold.
evaluation_returns = df[["Simple_Return", "Strategy_Return"]].dropna()

# Measure average applied SPY exposure over those same evaluation dates.
average_spy_weight = df.loc[evaluation_returns.index, "Applied_SPY_Weight"].mean()
print(f"Average SPY weight: {average_spy_weight:.2%}")

# Build a retrospective benchmark that rebalances daily to that fixed weight.
evaluation_returns["Constant_Weight_Return"] = evaluation_returns["Simple_Return"] * average_spy_weight

# Compound daily returns from an initial value of $1.
equity_curves = (1 + evaluation_returns).cumprod()
total_returns = equity_curves.iloc[-1] - 1
print("Print each total return: ", total_returns.map("{:.2%}".format))

# Include the starting $1 in the running peak so an initial loss counts.
# The minimum drawdown is the deepest decline from a prior peak.
peaks = equity_curves.cummax().clip(lower=1.0)
drawdowns = equity_curves/peaks - 1
worst_drawdown = drawdowns.min()
print("Worst drawdown: ", worst_drawdown.map("{:.2%}".format))

# Annualize the daily Sharpe ratio using 252 trading days and a zero risk-free rate.
annualized_sharpe = evaluation_returns.mean()/evaluation_returns.std() * np.sqrt(252)
print("Annualized Sharpe ratios")
print(annualized_sharpe.round(3))


# Collect numeric metrics for the three portfolios evaluated by this script.
performance_metrics = pd.DataFrame({
    "Total_Return": total_returns,
    "Max_Drawdown": worst_drawdown,
    "Annualized_Sharpe": annualized_sharpe,
})
print("Performance metrics")
print(performance_metrics)
print()

# Save the default backtest equity curves.
equity_curves.to_csv("equity_curves.csv")
# Export forecasts for the dashboard's risk-aversion slider and trailing
# volatility for its volatility-only benchmark.
spy_weights_cols = ["Target_SPY_Weight", "Applied_SPY_Weight", "Expected_SPY_Return", 
                      "Forecast_Prob_Regime_0", "Forecast_Prob_Regime_1", 
                      "Forecast_Prob_Regime_2", "Expected_SPY_Variance", "Simple_Return",
                      "Volatility"
                    ]
df[spy_weights_cols].to_csv("spy_weights.csv")
# Save the default backtest metrics with portfolio names in the first column.
performance_metrics.to_csv("performance_metrics.csv", index_label="Portfolio")

# Preview the columns and first few rows of the training and test data.
print(train.columns.to_list())
print(train.head())

print()
print(df.columns.tolist())
print(df.head())