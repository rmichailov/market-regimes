import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("train_regimes.csv", index_col=0, parse_dates=True)

fig, ax = plt.subplots(figsize=(12, 6), sharex=True)


ax.scatter(df.index, df["Close"], c=df["Regime"], cmap="viridis", s=5)

ax.set_title("SPY Market Regimes (2005–2020)")

ax.set_xlabel("Date (2005-2020)")
ax.set_ylabel("SPY Adjusted Close Price ($)")

# Market regimes Coloring:
# Regime 0: Purple —> Moderate volatility, slightly positive returns
# Regime 1: Teal   —> Low volatility, positive returns
# Regime 2: Yellow —> High volatility, negative returns
plt.show()