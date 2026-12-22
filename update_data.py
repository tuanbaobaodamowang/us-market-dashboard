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
    cor1m = fetch_cboe_csv_latest("https://cdn.cboe.com/api/global/us_indices/daily_prices/COR1M_History.csv", "COR1M")
    dspx = fetch_cboe_csv_latest("https://cdn.cboe.com/api/global/us_indices/daily_prices/DSPX_History.csv", "DSPX")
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
