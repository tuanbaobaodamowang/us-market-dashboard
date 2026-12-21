import json
from datetime import datetime
import yfinance as yf

tickers = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "TSM", "AMD",
    "^VIX", "^VIX9D", "^VXV", "^VVIX"
]
data = yf.download(tickers, period="5d", interval="1d", progress=False)["Close"]

latest = {}
for t in tickers:
    if t in data.columns:
        series = data[t].dropna()
        if len(series) >= 2:
            price = float(series.iloc[-1])
            prev = float(series.iloc[-2])
            pct = (price - prev) / prev * 100
            latest[t] = {"price": round(price, 2), "pct": round(pct, 2)}

output = {
    "updated_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
    "quotes": latest
}

with open("data.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
