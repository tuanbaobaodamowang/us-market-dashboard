### 2. `update_data.py`

```python
import json
import math
from datetime import datetime, timezone
import pandas as pd
import requests
import yfinance as yf

# 1) 核心标的池：科技龙头 + 新增(MU/SOXL/SPCX/ANT/GLD/QQQ/国债10Y&短端) + 板块权重股 + 波动率指数
EQUITY_TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "TSM", "AMD",
    "MU", "SOXL", "SPCX", "ANT", "QQQ", "GLD",
    "JPM", "BRK-B", "V", "LLY", "UNH", "XOM", "CVX",
    "^GSPC", "^TNX", "^IRX", "SHY"
]
VOL_TICKERS = ["^VIX", "^VIX9D", "^VIX3M", "^VVIX", "^SKEW"]
ALL_TICKERS = EQUITY_TICKERS + VOL_TICKERS
LEADERS_10 = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "TSM", "AMD"]


def fetch_cboe_csv_latest(url: str):
    """拉取 CBOE 公开免鉴权历史 CSV 最新收盘值"""
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
        if len(lines) < 2:
            return None
        last_parts = lines[-1].split(",")
        # CBOE CSV 格式通常为 DATE,CLOSE 或 DATE,OPEN,HIGH,LOW,CLOSE
        return float(last_parts[-1])
    except Exception:
        return None


def compute_spx_gex_from_cboe():
    """使用 CBOE 公开延迟期权链估算 SPX Net GEX ($B / 1% move) 与 Gamma Flip"""
    url = "https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json"
    try:
        resp = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data", {})
        spot = float(data.get("current_price", 0))
        options = data.get("options", [])
        if spot <= 0 or not options:
            return {}

        net_gex_dollars = 0.0
        strike_gex = {}
        for opt in options:
            sym = opt.get("option", "")
            oi = opt.get("open_interest") or 0
            gamma = opt.get("gamma") or 0
            if oi <= 0 or gamma == 0:
                continue
            # 解析期权类型与行权价 (SPX 格式末尾为 C/P + 8位行权价*1000)
            try:
                is_call = "C" in sym[-9]
                strike = float(sym[-8:]) / 1000.0
            except Exception:
                continue
            # 过滤过远的极度虚值噪音
            if strike < spot * 0.75 or strike > spot * 1.25:
                continue
            gex = oi * gamma * 100.0 * (spot ** 2) * 0.01
            signed = gex if is_call else -gex
            net_gex_dollars += signed
            strike_gex[strike] = strike_gex.get(strike, 0.0) + signed

        # 估算 Gamma Flip：寻找累计 GEX 由负转正最接近现价的临界行权价
        flip_price = None
        sorted_strikes = sorted(strike_gex.keys())
        cum = 0.0
        prev_cum = None
        for k in sorted_strikes:
            cum += strike_gex[k]
            if prev_cum is not None and (prev_cum < 0 <= cum or prev_cum > 0 >= cum):
                if flip_price is None or abs(k - spot) < abs(flip_price - spot):
                    flip_price = k
            prev_cum = cum

        res = {
            "spx_net_gex_b": round(net_gex_dollars / 1e9, 2),
            "gex_source": "CBOE Delayed Option Chain"
        }
        if flip_price:
            res["spx_gamma_flip"] = round(flip_price, 1)
            res["spx_gamma_flip_dist_pct"] = round((spot - flip_price) / flip_price * 100.0, 2)
        return res
    except Exception:
        return {}


def main():
    raw = yf.download(ALL_TICKERS, period="3mo", interval="1d", group_by="ticker", auto_adjust=False, progress=False)
    quotes = {}
    tech_below_ma20 = 0
    vix_zscore = None

    for t in ALL_TICKERS:
        try:
            df = raw[t].dropna(subset=["Close"]) if isinstance(raw.columns, pd.MultiIndex) else raw.dropna(subset=["Close"])
            if len(df) < 2:
                continue
            close = df["Close"]
            price = float(close.iloc[-1])
            prev = float(close.iloc[-2])
            pct = (price - prev) / prev * 100.0 if prev != 0 else 0.0
            quotes[t] = {"price": round(price, 2), "pct": round(pct, 2)}

            if t in LEADERS_10 and len(close) >= 20:
                ma20 = float(close.tail(20).mean())
                if price < ma20:
                    tech_below_ma20 += 1

            if t == "^VIX" and len(close) >= 30:
                window = close.tail(60)
                std = float(window.std())
                if std > 0:
                    vix_zscore = round((price - float(window.mean())) / std, 2)
        except Exception:
            continue

    # 兼容老字段名
    if "^VIX3M" in quotes and "^VXV" not in quotes:
        quotes["^VXV"] = quotes["^VIX3M"]

    metrics = {
        "vix_zscore": vix_zscore,
        "tech_below_ma20": tech_below_ma20,
    }

    # 拉取 CBOE 官方 COR1M / DSPX
    cor1m = fetch_cboe_csv_latest("https://cdn.cboe.com/api/global/us_indices/daily_prices/COR1M_History.csv")
    dspx = fetch_cboe_csv_latest("https://cdn.cboe.com/api/global/us_indices/daily_prices/DSPX_History.csv")
    if cor1m is not None:
        metrics["cor1m"] = round(cor1m, 2)
    if dspx is not None and "^VIX" in quotes and quotes["^VIX"]["price"] > 0:
        metrics["dspx"] = round(dspx, 2)
        metrics["dspx_vix_ratio"] = round(dspx / quotes["^VIX"]["price"], 2)

    # 估算 SPX GEX & Gamma Flip
    metrics.update(compute_spx_gex_from_cboe())

    output = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "quotes": quotes,
        "metrics": metrics
    }
    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
```[cite: 13]
