import pandas as pd
import numpy as np


# Load Test Regimes Data
df = pd.read_csv("test_regimes.csv", index_col=0, parse_dates=True)

# Check to make sure the probability sums add to 1 for each row (date)
row_sums = np.sum(df[["Prob_Regime_0", "Prob_Regime_1", "Prob_Regime_2"]], axis=1)
print(np.allclose(row_sums, 1.0))

# Load the transition matrix and verify dimensions are (3, 3)
# Note that there are 3 regimes
transition_matrix = np.load("transition_matrix.npy")
print("Transition matrix dimensions: ", transition_matrix.shape)

# Use today's filtered probabilities to 
# forecast the next trading day's regimes.
filtered_probs = np.array(df[["Prob_Regime_0", "Prob_Regime_1", "Prob_Regime_2"]])
forecast_probs = filtered_probs @ transition_matrix


# Check the forecast dimensions and confirm each row still sums to 1.
print("Forecast probabilities shape:", forecast_probs.shape)
print("First forecast:", forecast_probs[0])
print(np.allclose(forecast_probs.sum(axis=1), 1.0))

train = pd.read_csv("train_regimes.csv")

# Converts logarithmic returns to simple return per trading day
train["Simple_Return"] = np.expm1(train["Log_Return"])

# Estimate each regime's daily return mean 
# and sample variance using training data.
regime_stats = train.groupby("Regime")["Simple_Return"].agg(["mean", "var"])
print("Regime stats: ", regime_stats)
print()

# Weight the regime means by each day's forecast probabilities.
expected_returns = forecast_probs @ regime_stats["mean"].to_numpy()
df["Expected_SPY_Return"] = expected_returns
df["Forecast_Prob_Regime_0"] = forecast_probs[:, 0]
df["Forecast_Prob_Regime_1"] = forecast_probs[:, 1]
df["Forecast_Prob_Regime_2"] = forecast_probs[:, 2]

# Check the vectorized calculation against a single forecast.
first_expected_return = regime_stats["mean"].to_numpy() @ forecast_probs[0]
print("Expected returns shape: ", expected_returns.shape)
print(np.isclose(expected_returns[0], first_expected_return))

regime_stats_mean = regime_stats["mean"].to_numpy()
regime_stats_var = regime_stats["var"].to_numpy()

# Use the law of total variance to combine 
# within-regime risk with differences
# between each regime's mean and the overall expected return.
squared_mean_difference = (regime_stats_mean - expected_returns[:, None]) ** 2
expected_variance = forecast_probs * (regime_stats_var + squared_mean_difference)
expected_variances = expected_variance.sum(axis=1)
df["Expected_SPY_Variance"] = expected_variances
print("Expected variance shape: ", expected_variances.shape)
print("First expected variance: ", expected_variances[0])

# Calculate mean-variance optimal SPY weights, 
# then constrain them to 0%–100%.
risk_aversion = 30
raw_spy_weights = expected_returns/(risk_aversion * expected_variances)
spy_weights = np.clip(raw_spy_weights, 0, 1)
print("Latest expected SPY return:", expected_returns[-1])
print("Latest raw SPY weight:", raw_spy_weights[-1])
print("Latest clipped SPY weight:", spy_weights[-1])
print("spy_weights shape: ", spy_weights.shape)
print("Minimum SPY weight:", spy_weights.min())
print("Maximum SPY weight:", spy_weights.max())

# Store each target on its signal date and apply it to the next row's return.
df["Target_SPY_Weight"] = spy_weights
df["Applied_SPY_Weight"] = df["Target_SPY_Weight"].shift(1)
print(df[["Target_SPY_Weight", "Applied_SPY_Weight"]].head())

# The SPY allocation earns the day's simple return, 
# and the cash allocation earns zero.
df["Simple_Return"] = np.expm1(df["Log_Return"])
df["Strategy_Return"] = df["Simple_Return"] * df["Applied_SPY_Weight"]

# Evaluate both portfolios on the same dates by dropping rows with missing returns.
evaluation_returns = df[["Simple_Return", "Strategy_Return"]].dropna()

# Match the fixed-weight benchmark to the strategy's 
# average test-period exposure.
average_spy_weight = df.loc[evaluation_returns.index, "Applied_SPY_Weight"].mean()
print(f"Average SPY weight: {average_spy_weight:.2%}")

# Apply the same SPY weight every day to create a retrospective benchmark.
evaluation_returns["Constant_Weight_Return"] = evaluation_returns["Simple_Return"] * average_spy_weight

# Compound daily returns to track the growth of $1 for each portfolio.
equity_curves = (1 + evaluation_returns).cumprod()
total_returns = equity_curves.iloc[-1] - 1
print("Print each total return: ", total_returns.map("{:.2%}".format))

# Include the starting $1 as a peak, then measure each decline from the running peak.
peaks = equity_curves.cummax().clip(lower=1.0)
drawdowns = equity_curves/peaks - 1
worst_drawdown = drawdowns.min()
print("Worst drawdown: ", worst_drawdown.map("{:.2%}".format))

# 252 trading days per year
# Annualize the mean daily return divided by daily volatility, 
# assuming a zero risk-free rate.
annualized_sharpe = evaluation_returns.mean()/evaluation_returns.std() * np.sqrt(252)
print("Annualized Sharpe ratios")
print(annualized_sharpe.round(3))


# Collect the numeric metrics in one table 
# with a row for each portfolio.
performance_metrics = pd.DataFrame({
    "Total_Return": total_returns,
    "Max_Drawdown": worst_drawdown,
    "Annualized_Sharpe": annualized_sharpe,
})
print("Performance metrics")
print(performance_metrics)
print()

# Export the equity curves, allocation history, 
# and summary metrics for the dashboard.
equity_curves.to_csv("equity_curves.csv")
spy_weights_cols = ["Target_SPY_Weight", "Applied_SPY_Weight", "Expected_SPY_Return", 
                      "Forecast_Prob_Regime_0", "Forecast_Prob_Regime_1", 
                      "Forecast_Prob_Regime_2", "Expected_SPY_Variance", "Simple_Return",
                      "Volatility"
                    ]
df[spy_weights_cols].to_csv("spy_weights.csv")
performance_metrics.to_csv("performance_metrics.csv", index_label="Portfolio")

# Preview both datasets to check their columns and values.
print(train.columns.to_list())
print(train.head())

print()
print(df.columns.tolist())
print(df.head())