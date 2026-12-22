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
    "Referer": "[https://www.cboe.com/](https://www.cboe.com/)",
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
        url = "[https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json](https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json)"
        resp = requests.get(url, timeout=25, headers=HTTP_HEADERS)
        resp.raise_for_status()
        options = resp.json().get("data", {}).get("options", [])
        call_vol = 0.0
        put_vol = 0.0
        for opt in options:
            sym = opt.get("option", "")
            vol = opt.get("volume") or 0
            if vol <= 0 or len(sym) < 9:
                continue
            if sym[-9] == "C":
                call_vol += vol
            elif sym[-9] == "P":
                put_vol += vol
        if call_vol > 0:
            res["pc_index"] = round(put_vol / call_vol, 3)
            print(f"[OK] SPX Index P/C (volume): {res['pc_index']}")
    except Exception as e:
        print(f"[ERROR] SPX P/C calc failed: {e}")

    # 2) 全市场 P/C 代理：SPY 最近 3 个到期日成交量比
    try:
        spy = yf.Ticker("SPY")
        call_vol, put_vol = 0.0, 0.0
        for exp in spy.options[:3]:
            ch = spy.option_chain(exp)
            call_vol += float(ch.calls["volume"].fillna(0).sum())
            put_vol += float(ch.puts["volume"].fillna(0).sum())
        if call_vol > 0:
            res["pc_total"] = round(put_vol / call_vol, 3)
            print(f"[OK] SPY Total P/C proxy (volume): {res['pc_total']}")
    except Exception as e:
        print(f"[ERROR] SPY P/C proxy failed: {e}")

    # 3) 个股 P/C 代理：核心科技权重股近期到期日成交量比
    try:
        eq_call, eq_put = 0.0, 0.0
        for sym in ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META"]:
            tk = yf.Ticker(sym)
            for exp in tk.options[:2]:
                ch = tk.option_chain(exp)
                eq_call += float(ch.calls["volume"].fillna(0).sum())
                eq_put += float(ch.puts["volume"].fillna(0).sum())
        if eq_call > 0:
            res["pc_equity"] = round(eq_put / eq_call, 3)
            print(f"[OK] Equity P/C proxy (volume): {res['pc_equity']}")
    except Exception as e:
        print(f"[ERROR] Equity P/C proxy failed: {e}")

    return res


def compute_spx_gex_from_cboe():
    """主源：CBOE 公开延迟 SPX 期权链 JSON"""
    url = "[https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json](https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json)"
    try:
        resp = requests.get(url, timeout=25, headers=HTTP_HEADERS)
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data", {})
        spot = float(data.get("current_price", 0))
        options = data.get("options", [])
        if spot <= 0 or not options:
            print(f"[WARN] CBOE _SPX.json empty: spot={spot}, options={len(options)}")
            return {}

        net_gex_dollars = 0.0
        strike_gex = {}
        valid_count = 0
        for opt in options:
            sym = opt.get("option", "")
            oi = opt.get("open_interest") or 0
            gamma = opt.get("gamma") or 0
            if oi <= 0 or gamma == 0:
                continue
            try:
                is_call = sym[-9] == "C"
                strike = float(sym[-8:]) / 1000.0
            except Exception:
                continue
            if strike < spot * 0.75 or strike > spot * 1.25:
                continue
            gex = oi * gamma * 100.0 * (spot ** 2) * 0.01
            signed = gex if is_call else -gex
            net_gex_dollars += signed
            strike_gex[strike] = strike_gex.get(strike, 0.0) + signed
            valid_count += 1

        if valid_count == 0:
            print("[WARN] CBOE _SPX.json had 0 valid options with OI & gamma")
            return {}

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
        print(f"[OK] SPX GEX from CBOE: {res}")
        return res
    except Exception as e:
        print(f"[ERROR] CBOE _SPX.json failed: {e}")
        return {}


def compute_gex_fallback_spy_yf(spx_spot=None):
    """备源：当 CBOE 接口失败时，用 yfinance 拉取 SPY 近期期权链估算等价 GEX"""
    try:
        import math
        spy = yf.Ticker("SPY")
        hist = spy.history(period="5d")
        if hist.empty:
            return {}
        spot = float(hist["Close"].iloc[-1])
        exps = spy.options[:6]
        if not exps:
            return {}

        def bs_gamma(S, K, T, sigma, r=0.043):
            if T <= 0 or sigma <= 0 or K <= 0 or S <= 0:
                return 0.0
            d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
            pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
            return pdf / (S * sigma * math.sqrt(T))

        now = datetime.now(timezone.utc)
        net_gex_dollars = 0.0
        strike_gex = {}
        for exp_str in exps:
            exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            T = max((exp_dt - now).total_seconds() / (365.0 * 86400.0), 1.0 / 365.0)
            chain = spy.option_chain(exp_str)
            for is_call, df in [(True, chain.calls), (False, chain.puts)]:
                for _, row in df.iterrows():
                    oi = row.get("openInterest") or 0
                    iv = row.get("impliedVolatility") or 0
                    K = row.get("strike") or 0
                    if pd.isna(oi) or pd.isna(iv) or oi <= 0 or iv <= 0.01:
                        continue
                    if K < spot * 0.85 or K > spot * 1.15:
                        continue
                    gamma = bs_gamma(spot, K, T, float(iv))
                    gex = float(oi) * gamma * 100.0 * (spot ** 2) * 0.01
                    signed = gex if is_call else -gex
                    net_gex_dollars += signed
                    strike_gex[K] = strike_gex.get(K, 0.0) + signed

        flip_spy = None
        cum = 0.0
        prev_cum = None
        for k in sorted(strike_gex.keys()):
            cum += strike_gex[k]
            if prev_cum is not None and (prev_cum < 0 <= cum or prev_cum > 0 >= cum):
                if flip_spy is None or abs(k - spot) < abs(flip_spy - spot):
                    flip_spy = k
            prev_cum = cum

        scale = (spx_spot / spot) if (spx_spot and spx_spot > 0) else 10.0
        res = {
            "spx_net_gex_b": round(net_gex_dollars / 1e9, 2),
            "gex_source": "SPY Option Chain (yfinance Fallback)"
        }
        if flip_spy:
            res["spx_gamma_flip"] = round(flip_spy * scale, 1)
            res["spx_gamma_flip_dist_pct"] = round((spot - flip_spy) / flip_spy * 100.0, 2)
        print(f"[OK] GEX from SPY fallback: {res}")
        return res
    except Exception as e:
        print(f"[ERROR] SPY fallback GEX failed: {e}")
        traceback.print_exc()
        return {}


def main():
    now_utc = datetime.now(timezone.utc)
    now_sgt = now_utc + timedelta(hours=8)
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
        except Exception as e:
            print(f"[WARN] Ticker {t} failed: {e}")
            continue

    if "^VIX3M" in quotes and "^VXV" not in quotes:
        quotes["^VXV"] = quotes["^VIX3M"]

    metrics = {
        "vix_zscore": vix_zscore,
        "tech_below_ma20": tech_below_ma20,
    }

    # 拉取 CBOE 官方 COR1M / DSPX
    cor1m = fetch_cboe_csv_latest("[https://cdn.cboe.com/api/global/us_indices/daily_prices/COR1M_History.csv](https://cdn.cboe.com/api/global/us_indices/daily_prices/COR1M_History.csv)", "COR1M")
    dspx = fetch_cboe_csv_latest("[https://cdn.cboe.com/api/global/us_indices/daily_prices/DSPX_History.csv](https://cdn.cboe.com/api/global/us_indices/daily_prices/DSPX_History.csv)", "DSPX")
    if cor1m is not None:
        metrics["cor1m"] = round(cor1m, 2)
    if dspx is not None and "^VIX" in quotes and quotes["^VIX"]["price"] > 0:
        metrics["dspx"] = round(dspx, 2)
        metrics["dspx_vix_ratio"] = round(dspx / quotes["^VIX"]["price"], 2)

    # 估算 SPX GEX & Gamma Flip（CBOE 主源 -> SPY 期权链备源）
    gex_info = compute_spx_gex_from_cboe()
    if not gex_info:
        spx_spot = quotes["^GSPC"]["price"] if "^GSPC" in quotes else None
        gex_info = compute_gex_fallback_spy_yf(spx_spot)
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

    pc_today = fetch_pc_ratios_from_chains()
    for key in ["pc_equity", "pc_total", "pc_index"]:
        if key in pc_today:
            hist[key] = upsert_daily(hist.get(key, []), today_str, pc_today[key])
        series = [x["val"] for x in hist.get(key, [])]
        if series:
            dma5 = sum(series[-5:]) / min(5, len(series))
            metrics[f"{key}_5dma"] = round(dma5, 2)

    save_history(hist)

    output = {
        "updated_at": now_sgt.strftime("%Y-%m-%d %H:%M SGT"),
        "quotes": quotes,
        "metrics": metrics
    }
    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"[DONE] Saved data.json with {len(quotes)} quotes and {len(metrics)} metrics.")


if __name__ == "__main__":
    main()
