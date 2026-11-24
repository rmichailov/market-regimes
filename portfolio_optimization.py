import pandas as pd
import numpy as np


# Load Test Regimes Data
df = pd.read_csv("test_regimes.csv", index_col=0, parse_dates=True)

# Check to make sure the probability sums add to 1 for each row (date)
row_sums = np.sum(df[["Prob_Regime_0", "Prob_Regime_1", "Prob_Regime_2"]], axis=1)
print(np.allclose(row_sums, 1.0))

print(df.columns.tolist())
print(df.head())