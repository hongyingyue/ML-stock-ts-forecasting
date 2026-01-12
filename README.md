# ML-stock-ts-forecasting
ML zoomcamp 2025 - capstone project

## Getting the data
- Install dependencies from the repo root (inside your venv): `pip install -e .` or `pip install yfinance`.
- Run `python get_data.py`; this downloads all available history for ticker `VFV.TO` via `yfinance` and saves it to `data/daily_vfv.csv`.
- Re-run the script anytime you want a refreshed CSV; the file is overwritten with the latest data.


✅ Use adjusted prices (or returns), not raw prices
Why raw Close is a bad idea for forecasting

Raw prices have fake jumps caused by:

dividends

capital gains distributions

stock splits

These cause:

artificial drops

structural breaks

misleading model signals