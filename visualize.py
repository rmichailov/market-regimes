import pandas as pd
import matplotlib.pyplot as plt

# Load historical market data
df = pd.read_csv("spy_data.csv", index_col=0, parse_dates=True)

# Create two plots
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

# Plot 1: SPY price
axes[0].plot(df.index, df["Close"])
axes[0].set_title("SPY Historical Price")
axes[0].set_ylabel("Price ($)")

# Plot 2: Rolling volatility
axes[1].plot(df.index, df["Volatility"])
axes[1].set_title("20-Day Rolling Volatility")
axes[1].set_ylabel("Volatility")

plt.tight_layout()
plt.show()
