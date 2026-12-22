import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, stdev

import pandas as pd
import requests
import yfinance as yf

from daily_data import (
    HISTORY_FILE, NY, daily_metrics, fetch_index, fetch_treasury, get_cboe,
    gex_reference, load_history, number, session_window, write_json,
)

EQUITY_TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "TSM", "AMD",
    "MU", "SOXL", "SPCX", "ANT", "QQQ", "GLD",
    "JPM", "BRK-B", "V", "LLY", "UNH", "XOM", "CVX",
    "^GSPC", "^TNX", "^IRX", "SHY"
]
VOL_TICKERS = ["^VIX", "^VIX9D", "^VIX3M", "^VVIX", "^SKEW"]
ALL_TICKERS = EQUITY_TICKERS + VOL_TICKERS
LEADERS_10 = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "TSM", "AMD"]
SPX_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json"


def net_gex(spot, options):
    """Call-positive/put-negative approximation, not actual dealer inventory."""
    by_strike = {}
    for opt in options:
        sym = opt.get("option") or ""
        oi = number(opt.get("open_interest"))
        gamma = number(opt.get("gamma"))
        if len(sym) < 9 or sym[-9] not in "CP" or not sym[-8:].isdigit():
            continue
        strike = int(sym[-8:]) / 1000
        if not (oi and oi > 0 and gamma and gamma > 0 and spot * 0.75 <= strike <= spot * 1.25):
            continue
        exposure = oi * gamma * 100 * spot ** 2 * 0.01
        by_strike[strike] = by_strike.get(strike, 0) + (exposure if sym[-9] == "C" else -exposure)
    if not by_strike:
        return {}

    cumulative = 0
    crossings = []
    for strike in sorted(by_strike):
        previous = cumulative
        cumulative += by_strike[strike]
        if previous < 0 <= cumulative or previous > 0 >= cumulative:
            crossings.append(strike)
    result = {"spx_net_gex_b": round(cumulative / 1e9, 2), "gex_source": "Cboe SPX 延迟期权链"}
    if crossings:
        flip = min(crossings, key=lambda price: abs(price - spot))
        result["spx_gamma_flip"] = round(flip, 1)
        result["spx_gamma_flip_dist_pct"] = round((spot - flip) / flip * 100, 2)
    return result


def compute_spx_gex_from_cboe(now, last_completed):
    try:
        data = get_cboe(SPX_URL).json()["data"]
        spot = number(data.get("current_price"))
        if not spot or spot <= 0 or not data.get("options"):
            raise ValueError("missing SPX price or options")
        stamp = datetime.fromisoformat(data["last_trade_time"])
        stamp = stamp.astimezone(NY) if stamp.tzinfo else stamp.replace(tzinfo=NY)
        if stamp.date().isoformat() < last_completed or stamp > now + timedelta(minutes=1):
            raise ValueError(f"stale or future SPX quote: {stamp}")
        result = net_gex(spot, data["options"])
        if result:
            result["spx_last_trade_et"] = stamp.isoformat()
        return result
    except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f"[WARN] Cboe SPX chain: {exc}")
        return {}


def compute_gex_fallback_spy_yf(now):
    """Keep the SPY estimate separate. It cannot stand in for SPX or its history."""
    try:
        spy = yf.Ticker("SPY")
        hist = spy.history(period="5d")
        if hist.empty:
            return {}
        spot = number(hist["Close"].iloc[-1])
        if not spot or spot <= 0:
            return {}

        net = 0.0
        used = 0
        for expiry in spy.options[:6]:
            expires = datetime.fromisoformat(expiry).replace(hour=16, tzinfo=NY)
            years = (expires - now).total_seconds() / (365 * 86400)
            if years <= 0:
                continue
            chain = spy.option_chain(expiry)
            for sign, frame in ((1, chain.calls), (-1, chain.puts)):
                for _, row in frame.iterrows():
                    oi = number(row.get("openInterest"))
                    iv = number(row.get("impliedVolatility"))
                    strike = number(row.get("strike"))
                    if not (oi and oi > 0 and iv and iv > 0.01 and strike and spot * 0.85 <= strike <= spot * 1.15):
                        continue
                    d1 = (math.log(spot / strike) + (0.043 + 0.5 * iv ** 2) * years) / (iv * math.sqrt(years))
                    gamma = math.exp(-0.5 * d1 ** 2) / (math.sqrt(2 * math.pi * years) * spot * iv)
                    net += sign * oi * gamma * 100 * spot ** 2 * 0.01
                    used += 1
        return {"spy_net_gex_b": round(net / 1e9, 2)} if used else {}
    except Exception as exc:
        print(f"[WARN] SPY proxy: {exc}")
        return {}


def quote_metrics(raw, days, local_date):
    """Expose the latest quotes separately from complete, date-aligned daily windows."""
    quotes = {}
    leaders = []
    metrics = {"vix_zscore": None, "vix_history_days": 0, "tech_below_ma20": None}
    vix_close = None
    for ticker in ALL_TICKERS:
        if ticker not in raw.columns.get_level_values(0):
            continue
        close = raw[ticker]["Close"].dropna().sort_index()
        by_date = {}
        for timestamp, val in close.items():
            stamp = timestamp.date().isoformat()
            price = number(val)
            if price is not None and stamp <= local_date:
                by_date[stamp] = price
        if len(by_date) < 2:
            continue
        prev_day, latest = list(by_date)[-2:]
        prev, price = by_date[prev_day], by_date[latest]
        if latest < days[-1] or not prev or price <= 0:
            continue
        quotes[ticker] = {"price": round(price, 2), "pct": round((price / prev - 1) * 100, 2),
                          "date": latest}
        if ticker in VOL_TICKERS and days[-1] in by_date:
            quotes[ticker]["daily_close"] = round(by_date[days[-1]], 2)
        if ticker in LEADERS_10:
            window = [by_date[d] for d in days[-20:] if d in by_date]
            if len(window) == 20:
                leaders.append(window[-1] < mean(window))
        if ticker == "^VIX":
            vix_close = by_date.get(days[-1])
            window = [by_date[d] for d in days[-60:] if d in by_date]
            metrics["vix_history_days"] = len(window)
            if len(window) == 60 and stdev(window) > 0:
                metrics["vix_zscore"] = round((window[-1] - mean(window)) / stdev(window), 2)

    if len(leaders) == len(LEADERS_10):
        metrics["tech_below_ma20"] = sum(leaders)
    if "^VIX3M" in quotes:
        quotes["^VXV"] = quotes["^VIX3M"]
    return quotes, metrics, vix_close


def main():
    now = datetime.now(timezone.utc)
    days, capture_close = session_window(now)
    hist = load_history()
    raw = yf.download(ALL_TICKERS, period="6mo", interval="1d", group_by="ticker",
                      auto_adjust=False, progress=False, ignore_tz=True)
    quotes, metrics, vix_close = quote_metrics(raw, days, now.astimezone(NY).date().isoformat())
    if not quotes:
        raise RuntimeError("No current quotes available, keeping the last published snapshot")

    for symbol in ("COR1M", "DSPX"):
        value = fetch_index(symbol, days[-1])
        if value is not None:
            metrics[symbol.lower()] = round(value, 2)
    if "dspx" in metrics and vix_close and vix_close > 0:
        metrics["dspx_vix_ratio"] = round(metrics["dspx"] / vix_close, 3)

    gex = compute_spx_gex_from_cboe(now, days[-1])
    metrics.update(gex or compute_gex_fallback_spy_yf(now))
    metrics.update(daily_metrics(hist, days, capture_close, gex))
    if metrics["gex_history_days"] < 252:
        metrics["gex_reference"] = gex_reference(days)

    output = {
        "schema_version": 2,
        "updated_at": now.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M SGT"),
        "quotes": quotes,
        "metrics": metrics,
        "treasury": fetch_treasury(days[-1]),
    }
    write_json(Path("data.json"), output)
    if capture_close:
        write_json(HISTORY_FILE, hist)
    print(f"[DONE] {len(quotes)} quotes, daily through {days[-1]}, "
          f"GEX closes {metrics['gex_history_days']}/252")


if __name__ == "__main__":
    main()
