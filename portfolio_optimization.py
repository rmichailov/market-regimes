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

filtered_probs = np.array(df[["Prob_Regime_0", "Prob_Regime_1", "Prob_Regime_2"]])
forecast_probs = filtered_probs @ transition_matrix


print("Forecast probabilities shape:", forecast_probs.shape)
print("First forecast:", forecast_probs[0])
print(np.allclose(forecast_probs.sum(axis=1), 1.0))

train = pd.read_csv("train_regimes.csv")

# Converts logarithmic returns to simple return per trading day
train["Simple_Return"] = np.expm1(train["Log_Return"])

regime_stats = train.groupby("Regime")["Simple_Return"].agg(["mean", "var"])
print("Regime stats: ", regime_stats)
print()

first_expected_return = regime_stats["mean"].to_numpy() @ forecast_probs[0]
print("First expected return: ", first_expected_return)
print()

print(train.columns.to_list())
print(train.head())

print()
print(df.columns.tolist())
print(df.head())