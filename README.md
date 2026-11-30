### Run Locally

From the directory containing the Python scripts, install the dependencies:

```bash
python -m pip install numpy pandas scipy scikit-learn hmmlearn yfinance streamlit
```

Download SPY data, fit the regime model, generate the backtest and latest signal, and launch the dashboard:

```bash
python data.py && python regime_model.py && python portfolio_optimization.py
python -m streamlit run dashboard.py
```

### Refresh Market Data and Signals

With the dashboard running, open another terminal in the same directory and run:

```bash
python data.py && python regime_model.py && python portfolio_optimization.py
```

Reload the dashboard and check **Based on data through** for the date used to generate the latest signal. The downloader excludes the current calendar date in New York to avoid using an incomplete daily bar.