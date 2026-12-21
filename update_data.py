import json
import os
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
HISTORY_FILE = "history.json"


def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"gex": [], "pc_equity": [], "pc_total": [], "pc_index": []}


def save_history(hist):
    # 最多保留最近 252 个交易日（约 1 年）
    for k in ["gex", "pc_equity", "pc_total", "pc_index"]:
        hist[k] = hist.get(k, [])[-252:]
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)


def upsert_daily(series_list, date_str, val):
    """按交易日期写入或覆盖当天数值"""
    if val is None:
        return series_list
    for item in series_list:
        if item["date"] == date_str:
            item["val"] = val
            return series_list
    series_list.append({"date": date_str, "val": val})
    series_list.sort(key=lambda x: x["date"])
    return series_list


def fetch_cboe_csv_latest(url: str):
    """拉取 CBOE 公开免鉴权历史 CSV 最新收盘值"""
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
        if len(lines) < 2:
            return None
        last_parts = lines[-1].split(",")
        return float(last_parts[-1])
    except Exception:
        return None


def fetch_cboe_pc_ratios():
    """从 CBOE 公开汇总接口抓取最新 Equity / Total / Index Put/Call Ratio"""
    urls = {
        "pc_equity": "https://cdn.cboe.com/data/us/options/market_statistics/daily/equity_pc.csv",
        "pc_total": "https://cdn.cboe.com/data/us/options/market_statistics/daily/total_pc.csv",
        "pc_index": "https://cdn.cboe.com/data/us/options/market_statistics/daily/index_pc.csv",
    }
    res = {}
    for key, url in urls.items():
        val = fetch_cboe_csv_latest(url)
        if val is not None and 0.1 < val < 5.0:
            res[key] = round(val, 3)
    return res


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
            try:
                is_call = "C" in sym[-9]
                strike = float(sym[-8:]) / 1000.0
            except Exception:
                continue
            if strike < spot * 0.75 or strike > spot * 1.25:
                continue
            gex = oi * gamma * 100.0 * (spot ** 2) * 0.01
            signed = gex if is_call else -gex
            net_gex_dollars += signed
            strike_gex[strike] = strike_gex.get(strike, 0.0) + signed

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
    now_utc = datetime.now(timezone.utc)
    today_str = now_utc.strftime("%Y-%m-%d")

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
    gex_info = compute_spx_gex_from_cboe()
    metrics.update(gex_info)

    # 维护 history.json：自动计算 GEX 1Y 滚动分位数 & P/C 5DMA
    hist = load_history()
    if "spx_net_gex_b" in gex_info:
        hist["gex"] = upsert_daily(hist.get("gex", []), today_str, gex_info["spx_net_gex_b"])
        vals = [x["val"] for x in hist["gex"]]
        if len(vals) >= 2:
            cur = gex_info["spx_net_gex_b"]
            rank = sum(1 for v in vals if v <= cur) / len(vals) * 100.0
            metrics["spx_gex_pct_1y"] = round(rank)
            metrics["gex_history_days"] = len(vals)

    pc_today = fetch_cboe_pc_ratios()
    for key in ["pc_equity", "pc_total", "pc_index"]:
        if key in pc_today:
            hist[key] = upsert_daily(hist.get(key, []), today_str, pc_today[key])
        series = [x["val"] for x in hist.get(key, [])]
        if series:
            dma5 = sum(series[-5:]) / min(5, len(series))
            metrics[f"{key}_5dma"] = round(dma5, 2)

    save_history(hist)

    output = {
        "updated_at": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
        "quotes": quotes,
        "metrics": metrics
    }
    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
