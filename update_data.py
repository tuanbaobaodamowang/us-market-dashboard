def download_extended_quotes(tickers, base_quotes):
    """在盘前/盘后/夜盘时段拉取最新成交价（5m, prepost=True），覆盖展示价格但不改动日线指标。"""
    if not tickers:
        return base_quotes
    try:
        ext_raw = yf.download(
            tickers,
            period="2d",
            interval="5m",
            prepost=True,
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        if ext_raw is None or ext_raw.empty:
            return base_quotes
        for ticker in tickers:
            if ticker.startswith("^") or ticker not in base_quotes:
                continue
            try:
                sub = ext_raw[ticker] if isinstance(ext_raw.columns, pd.MultiIndex) else ext_raw
                closes = sub["Close"].dropna()
                if closes.empty:
                    continue
                last_price = number(closes.iloc[-1])
                base_price = number(base_quotes[ticker].get("daily_close") or base_quotes[ticker].get("price"))
                if last_price and last_price > 0 and base_price and base_price > 0:
                    # 记录盘前/盘后/夜盘价格与相对上一收盘的涨跌幅
                    if abs(last_price - base_price) / base_price < 0.35:
                        base_quotes[ticker]["price"] = round(last_price, 2)
                        base_quotes[ticker]["ext"] = True
            except Exception:
                continue
    except Exception as exc:
        print(f"[WARN] Extended-hours quote fetch skipped ({type(exc).__name__})")
    return base_quotes


def download_quotes(days, local_date, previous_quotes=None):
    if hasattr(yf, "set_tz_cache_location"):
        yf.set_tz_cache_location(process_cache().name)
    kwargs = dict(
        period="6mo",
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        ignore_tz=True,
        threads=False,
    )
    # 1. 分批下载日线，降低 Yahoo 限流概率
    frames = []
    batch_size = 8
    for i in range(0, len(ALL_TICKERS), batch_size):
        batch = ALL_TICKERS[i : i + batch_size]
        try:
            df = yf.download(batch, **kwargs)
            if df is not None and not df.empty:
                if not isinstance(df.columns, pd.MultiIndex) and len(batch) == 1:
                    df.columns = pd.MultiIndex.from_product([batch, df.columns])
                frames.append(df)
        except Exception as exc:
            print(f"[WARN] Batch {i//batch_size + 1} failed ({type(exc).__name__})")
    raw = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    result = quote_metrics(raw, days, local_date) if not raw.empty else ({}, {"vix_zscore": None, "vix_history_days": 0, "tech_below_ma20": None}, None)

    quotes, metrics, vix_close = result
    # 2. 对缺失个股/ETF，从上一份有效 data.json 中回填，防止页面变成全屏 --
    if isinstance(previous_quotes, dict):
        for ticker in ALL_TICKERS:
            if ticker not in quotes and ticker in previous_quotes:
                prev_item = previous_quotes[ticker]
                if isinstance(prev_item, dict) and number(prev_item.get("price")) is not None:
                    quotes[ticker] = dict(prev_item, stale=True)

    # 3. 尝试拉取盘前/盘后/夜盘最新报价（仅更新个股与 ETF）
    equity_targets = [t for t in EQUITY_TICKERS if not t.startswith("^")]
    quotes = download_extended_quotes(equity_targets, quotes)
    return quotes, metrics, vix_close
