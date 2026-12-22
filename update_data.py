import json
import os
import traceback
from datetime import datetime, timedelta, timezone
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

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json,text/csv,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.cboe.com/",
}


def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[WARN] Failed to load {HISTORY_FILE}: {e}")
    return {"gex": [], "pc_equity": [], "pc_total": [], "pc_index": []}


def save_history(hist):
    for k in ["gex", "pc_equity", "pc_total", "pc_index"]:
        hist[k] = hist.get(k, [])[-252:]
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)


def upsert_daily(series_list, date_str, val):
    if val is None:
        return series_list
    for item in series_list:
        if item["date"] == date_str:
            item["val"] = val
            return series_list
    series_list.append({"date": date_str, "val": val})
    series_list.sort(key=lambda x: x["date"])
    return series_list


def fetch_cboe_csv_latest(url: str, label: str = ""):
    try:
        resp = requests.get(url, timeout=15, headers=HTTP_HEADERS)
        resp.raise_for_status()
        lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
        if len(lines) < 2:
            print(f"[WARN] CBOE CSV {label} returned <2 lines")
            return None
        last_parts = lines[-1].split(",")
        val = float(last_parts[-1])
        print(f"[OK] CBOE CSV {label}: {val} (from {last_parts[0]})")
        return val
    except Exception as e:
        print(f"[ERROR] CBOE CSV {label} ({url}) failed: {e}")
        return None


def fetch_pc_ratios_from_chains():
    """绕过 CBOE 403 CSV，直接用已通的 CBOE _SPX.json + yfinance 期权链估算 P/C"""
    res = {}

    # 1) 指数 P/C：从 CBOE 延迟 SPX 期权链按成交量计算
    try:
        url = "https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json"
        resp = requests.get(
