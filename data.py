import yfinance as yf
import numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo

# Download daily SPY prices 
# from 01/01/2005 to today
df = yf.download(
    "SPY",
    start="2005-01-01",
    end=datetime.now(ZoneInfo("America/New_York")).date().isoformat(),
    auto_adjust=True,
    multi_level_index=False
)

if df.empty:
    raise RuntimeError("Failed to download SPY data")

# Calculate daily logarithmic returns
df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))

# Calculate 20-day rolling volatility
df["Volatility"] = df["Log_Return"].rolling(window=20).std()

# Remove rows with missing values
df = df.dropna()

print("Latest trading date:", df.index.max().date())

# Save the dataset
df.to_csv("spy_data.csv")

print(df[["Close", "Log_Return", "Volatility"]].head())
print(f"\nTotal observations: {len(df)}")
