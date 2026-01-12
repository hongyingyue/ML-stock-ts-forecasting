import yfinance as yf

ticker = yf.Ticker("VFV.TO")
df = ticker.history(period="max", auto_adjust=True)

df = df.reset_index()
df["Date"] = df["Date"].dt.date

df.to_csv("raw_vfv.csv", index=False)