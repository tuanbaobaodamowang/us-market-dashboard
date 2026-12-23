import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist, mean, stdev
from urllib.parse import quote as url_quote

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from daily_data import (
    CBOE_SOURCE, HISTORY_FILE, NY, NYSE,
    cached_treasury, daily_metrics, fetch_index, fetch_treasury, get_cboe,
    gex_reference, load_history, load_snapshot, number, session_window, write_json,
)

EQUITY_TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "TSM", "AMD",
    "MU", "SOXL", "SPCX", "ANT", "QQQ", "GLD",
    "JPM", "BRK-B", "V", "LLY", "UNH", "XOM", "CVX",
    "HYG", "IEF", "JPY=X", "DX-Y.NYB",
    "^GSPC", "^TNX", "^IRX", "SHY"
]
VOL_TICKERS = ["^VIX", "^VIX9D", "^VIX3M", "^VVIX", "^SKEW"]
ALL_TICKERS = EQUITY_TICKERS + VOL_TICKERS
LEADERS_10 = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "TSM", "AMD"]
SPX_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json"
YAHOO_SOURCE = "Yahoo ^SPX 期权链 (BSM 估算)"
DIVIDEND_YIELD = 0.013
YEAR_SECONDS = 365 * 86400
_DEFAULT_INDEX = fetch_index
_DEFAULT_TREASURY = fetch_treasury
YAHOO_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json,*/*",
}


@lru_cache(maxsize=2048)
def settlement(root, yymmdd):
    day = datetime.strptime(yymmdd, "%y%m%d").date()
    return (NYSE.session_close(day) if root == "SPXW" else NYSE.session_open(day)).timestamp()


def nearest_crossing(spot, profile):
    """Bracket actual sign changes within ±10%, then refine the nearest to <0.01 pt."""
    previous = None
    brackets = []
    for i in range(-200, 201):
        price = spot * (1 + i / 2000)
        value = profile(price)
        if not math.isfinite(value):
            return None
        if value == 0:
            continue
        if previous and (previous[1] < 0) != (value < 0):
            brackets.append((previous[0], price, previous[1] < 0))
        previous = price, value
    roots = []
    for left, right, rising in brackets:
        while right - left > 0.005:
            mid = (left + right) / 2
            value = profile(mid)
            if not math.isfinite(value):
                return None
            if value == 0:
                left = right = mid
            elif (value < 0) == rising:
                left = mid
            else:
                right = mid
        roots.append(((left + right) / 2, rising))
    return min(roots, key=lambda item: abs(item[0] - spot)) if roots else None


def contract_terms(sym, spot, now):
    """Use the OCC strike and actual AM/PM settlement, including early closes."""
    if not isinstance(sym, str) or sym[:-15] not in {"SPX", "SPXW", "SPXO"}:
        return None
    if sym[-9] not in "CP" or not sym[-8:].isdecimal():
        return None
    strike = int(sym[-8:]) / 1000
    if not spot * 0.75 <= strike <= spot * 1.25:
        return None
    try:
        yymmdd = sym[-15:-9]
        expiry_iso = datetime.strptime(yymmdd, "%y%m%d").date().isoformat()
        remaining = settlement(sym[:-15], yymmdd) - now
    except ValueError:
        return None
    if remaining > 0:
        return strike, sym[-9] == "C", remaining / YEAR_SECONDS, expiry_iso
    return None


def net_gex(spot, options, as_of=None, *, gex_source=CBOE_SOURCE):
    """Estimate total & front-expiry (0DTE/Next-Day) SPX Gamma exposure."""
    now = (as_of or datetime.now(timezone.utc)).timestamp()
    net = gross = covered = 0.0
    by_expiry = {}
    normal = NormalDist()
    terms = []
    for opt in options:
        oi = number(opt.get("open_interest"))
        gamma = number(opt.get("gamma"))
        if not (oi and oi > 0 and gamma and gamma > 0):
            continue
        contract = contract_terms(opt.get("option"), spot, now)
        if not contract:
            continue

        _, call, years, expiry_iso = contract
        signed = (oi if call else -oi) * gamma
        net += signed
        gross += abs(signed)
        bucket = by_expiry.setdefault(expiry_iso, [0.0, 0.0])
        bucket[0] += signed
        bucket[1] += abs(signed)

        iv = number(opt.get("iv"))
        if not iv or iv <= 0:
            continue
        sigma_t = iv * math.sqrt(years)
        d1 = number(opt.get("d1"))
        if d1 is None:
            delta = number(opt.get("delta"))
            if delta is None:
                continue
            probability = delta if call else delta + 1
            if not 0 < probability < 1:
                continue
            d1 = normal.inv_cdf(probability)
        terms.append((signed, d1, sigma_t))
        covered += abs(signed)

    if not gross or not math.isfinite(gross):
        return {}
    scale = spot ** 2 / 1e9
    result = {
        "spx_net_gex_b": round(net * scale, 2),
        "gex_source": gex_source,
        "spx_flip_coverage_pct": round(100 * covered / gross, 2),
    }
    if by_expiry:
        front_exp = min(by_expiry)
        front_net, front_gross = by_expiry[front_exp]
        result["spx_front_expiry"] = front_exp
        result["spx_front_gex_b"] = round(front_net * scale, 2)
        result["spx_ex_front_gex_b"] = round((net - front_net) * scale, 2)
        result["spx_front_share_pct"] = round(100 * front_gross / gross, 1)

    if covered < 0.95 * gross:
        return {**result, "spx_flip_status": "insufficient_inputs"}

    weights, d1, sigma_t = np.asarray(terms).T

    def profile(price):
        shift = math.log(price / spot) / sigma_t
        return float(np.sum(weights * np.exp(-shift * (d1 + 0.5 * shift))))

    crossing = nearest_crossing(spot, profile)
    if crossing is None:
        return {**result, "spx_flip_status": "no_crossing"}
    flip, rising = crossing
    if not rising or (spot - flip) * net < 0:
        return {**result, "spx_flip_status": "ambiguous"}
    return {
        **result,
        "spx_flip_status": "estimated",
        "spx_gamma_flip": round(flip, 1),
        "spx_gamma_flip_dist_pct": round((spot - flip) / flip * 100, 2),
    }


def compute_spx_gex_from_cboe(now, last_completed):
    try:
        payload = get_cboe(SPX_URL).json()
        data = payload["data"]
        spot = number(data.get("current_price"))
        if not spot or spot <= 0 or not data.get("options"):
            raise ValueError("missing SPX price or options")
        stamp = datetime.fromisoformat(data["last_trade_time"])
        stamp = stamp.astimezone(NY) if stamp.tzinfo else stamp.replace(tzinfo=NY)
        if stamp.date().isoformat() < last_completed or stamp > now + timedelta(minutes=1):
            raise ValueError(f"stale or future SPX quote: {stamp}")
        snapshot = datetime.fromisoformat(payload["timestamp"]) if payload.get("timestamp") else now
        if snapshot.tzinfo is None:
            snapshot = snapshot.replace(tzinfo=timezone.utc)
        if snapshot > now + timedelta(minutes=1) or snapshot < now - timedelta(hours=1):
            raise ValueError(f"stale or future chain timestamp: {snapshot}")
        result = net_gex(spot, data["options"], snapshot)
        if result:
            result["spx_last_trade_et"] = stamp.isoformat()
            result["spx_chain_as_of_et"] = snapshot.astimezone(NY).isoformat()
        else:
            print("[WARN] Cboe SPX chain returned zero valid gamma exposure")
        return result
    except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f"[WARN] Cboe SPX chain: {exc}")
        return {}


def yahoo_iv(row, stock, bond, years, call):
    sign = 1 if call else -1
    intrinsic = max(0, sign * (stock - bond))
    bid = number(row.get("bid")) or 0
    ask = number(row.get("ask")) or 0
    mid = (bid + ask) / 2
    if 0 < bid <= ask and ask - bid <= max(25, mid) and mid > intrinsic + 1e-4:
        normal = NormalDist()
        log_forward = math.log(stock / bond)
        root_t = math.sqrt(years)

        def price(iv):
            width = iv * root_t
            d1 = log_forward / width + width / 2
            return sign * (stock * normal.cdf(sign * d1) - bond * normal.cdf(sign * (d1 - width)))

        low, high = 0.01, 3.0
        if price(low) <= mid <= price(high):
            for _ in range(32):
                iv = (low + high) / 2
                if price(iv) < mid:
                    low = iv
                else:
                    high = iv
            return (low + high) / 2
    iv = number(row.get("impliedVolatility"))
    last = number(row.get("lastPrice")) or 0
    if iv and 0.03 <= iv <= 2.50 and (bid > 0 or last > intrinsic + 1e-4):
        return iv
    return None


def yahoo_contract(row, spot, now, rate):
    sym = row.get("contractSymbol")
    oi = number(row.get("openInterest"))
    terms = contract_terms(sym, spot, now)
    if not terms or not oi or oi <= 0:
        return None
    strike, call, years, _ = terms
    if number(row.get("strike", strike)) != strike:
        return None
    stock = spot * math.exp(-DIVIDEND_YIELD * years)
    bond = strike * math.exp(-rate * years)
    iv = yahoo_iv(row, stock, bond, years, call)
    if iv is None:
        return None
    width = iv * math.sqrt(years)
    d1 = math.log(stock / bond) / width + 0.5 * width
    gamma = math.exp(-DIVIDEND_YIELD * years - 0.5 * d1 ** 2) / (math.sqrt(2 * math.pi) * spot * width)
    return {"option": sym, "open_interest": oi, "gamma": gamma, "d1": d1, "iv": iv}


def yahoo_options(spx, dates, spot, now, rate):
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(dates), 4):
            for chain in pool.map(spx.option_chain, dates[start:start + 4]):
                for frame in (chain.calls, chain.puts):
                    if frame is None:
                        raise ValueError("incomplete Yahoo expiry")
                    for row in frame.to_dict("records"):
                        contract = yahoo_contract(row, spot, now, rate)
                        if contract:
                            yield contract


def compute_spx_gex_from_yfinance_spx(now, last_completed, quotes=None):
    try:
        local = now.astimezone(NY)
        spx = yf.Ticker("^SPX")
        quotes = quotes or {}
        quote = quotes.get("^GSPC") or {}
        spot = number(quote.get("price"))
        day = quote.get("date")
        if not spot or spot <= 0 or not day:
            close = spx.history(period="5d")["Close"].dropna().sort_index()
            if close.empty:
                return {}
            day = close.index[-1].date().isoformat()
            spot = number(close.iloc[-1])
        if not spot or spot <= 0 or not last_completed <= day <= local.date().isoformat():
            return {}
        stamp = NYSE.session_close(day).to_pydatetime().astimezone(NY)
        if day == local.date().isoformat() and time(9, 30) <= local.time() < time(16, 15):
            stamp = local
        if stamp > local:
            return {}
        rate = (number(quotes.get("^IRX", {}).get("price")) or 4.3) / 100
        rate = min(0.15, max(0, rate))
        dates = sorted({d for d in spx.options if 0 <= (date.fromisoformat(d) - local.date()).days <= 450})
        options = yahoo_options(spx, dates, spot, now.timestamp(), rate)
        result = net_gex(spot, options, now, gex_source=YAHOO_SOURCE)
        if result:
            result.update(spx_last_trade_et=stamp.isoformat(), spx_chain_as_of_et=local.isoformat())
        else:
            print("[WARN] Yahoo ^SPX chain returned zero usable exposure")
        return result
    except Exception as exc:
        print(f"[WARN] Yahoo ^SPX chain unavailable ({type(exc).__name__})")
        return {}


def compute_gex_fallback_spy_yf(now):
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


def snapshot_spx(now, last_completed, snapshot):
    metrics = snapshot.get("metrics") if isinstance(snapshot, dict) else None
    if not isinstance(metrics, dict) or snapshot.get("schema_version") != 2:
        return {}, None
    if number(metrics.get("spx_net_gex_b")) is None:
        return {}, None
    try:
        stamp = datetime.fromisoformat(metrics["spx_chain_as_of_et"])
        if stamp.tzinfo is None or stamp > now or stamp.astimezone(NY).date().isoformat() < last_completed:
            return {}, None
    except (KeyError, TypeError, ValueError):
        return {}, None
    str_fields = ("spx_chain_as_of_et", "spx_last_trade_et", "gex_source", "spx_flip_status", "spx_front_expiry")
    num_fields = (
        "spx_net_gex_b", "spx_gamma_flip", "spx_gamma_flip_dist_pct", "spx_flip_coverage_pct",
        "spx_front_gex_b", "spx_ex_front_gex_b", "spx_front_share_pct",
    )
    result = {key: metrics[key] for key in str_fields if isinstance(metrics.get(key), str)}
    for key in num_fields:
        value = number(metrics.get(key))
        if value is not None:
            result[key] = value
    return result, stamp


def retain_recent_spx_gex(now, last_completed, cached_snapshot, *, max_age=None, same_day_cboe=False):
    result, stamp = snapshot_spx(now, last_completed, cached_snapshot)
    if not result:
        return {}
    local = now.astimezone(NY)
    if same_day_cboe:
        if result.get("gex_source") != CBOE_SOURCE or stamp.astimezone(NY).date() != local.date():
            return {}
    regular = NYSE.is_session(local.date()) and time(9, 40) <= local.time() <= time(16, 30)
    limit = max_age if max_age is not None else timedelta(hours=6 if regular else 24)
    age = now.astimezone(timezone.utc) - stamp.astimezone(timezone.utc)
    if age > limit:
        return {}
    return {
        **result,
        "spx_gex_stale": True,
        "spx_gex_stale_reason": "实时 SPX 期权链暂不可用，沿用最近有效快照",
    }


def quiet_close(now, last_completed, snapshot):
    local = now.astimezone(NY)
    if NYSE.is_session(local.date()) and time(9, 40) <= local.time() < time(20):
        return {}
    result, stamp = snapshot_spx(now, last_completed, snapshot)
    if not result or result.get("gex_source") != CBOE_SOURCE:
        return {}
    metrics = snapshot["metrics"]
    if metrics.get("daily_as_of") != last_completed or metrics.get("spx_gex_stale"):
        return {}
    close = NYSE.session_close(last_completed).to_pydatetime()
    try:
        traded = datetime.fromisoformat(result["spx_last_trade_et"])
        if close <= traded <= close + timedelta(minutes=30) and stamp >= close:
            return result
    except (KeyError, TypeError, ValueError):
        pass
    return {}


def select_gex(now, last_completed, quotes, snapshot, capture_close):
    if capture_close is None:
        cached = quiet_close(now, last_completed, snapshot)
        if cached:
            return cached
    local = now.astimezone(NY)
    intraday = NYSE.is_session(local.date()) and time(9, 40) <= local.time() < time(16)
    return (
        compute_spx_gex_from_cboe(now, last_completed)
        or (
            retain_recent_spx_gex(
                now,
                last_completed,
                snapshot,
                max_age=timedelta(hours=2),
                same_day_cboe=True,
            )
            if intraday
            else {}
        )
        or compute_spx_gex_from_yfinance_spx(now, last_completed, quotes)
        or retain_recent_spx_gex(now, last_completed, snapshot)
        or compute_gex_fallback_spy_yf(now)
    )


def calc_vol_stats(by_date, pct):
    """计算 20 日日收益率标准差（σ）及当日涨跌幅的波动率倍数（Z-Move）。"""
    ordered = [by_date[d] for d in sorted(by_date)[-21:] if by_date[d] and by_date[d] > 0]
    if len(ordered) < 15:
        return None, None
    rets = [(ordered[i] / ordered[i - 1] - 1) * 100 for i in range(1, len(ordered))]
    if len(rets) < 14:
        return None, None
    sig = stdev(rets)
    if not math.isfinite(sig) or sig <= 0.05:
        return None, None
    return round(sig, 2), round(pct / sig, 2)


def compute_vol_trends(vol_series, days):
    """构建近 20 日 SKEW / VIX 期限比趋势，并自动检测过去 15 日是否触发过阶段三冲击。"""
    vix_map = vol_series.get("^VIX", {})
    vix9d_map = vol_series.get("^VIX9D", {})
    vix3m_map = vol_series.get("^VIX3M", {})
    vvix_map = vol_series.get("^VVIX", {})
    skew_map = vol_series.get("^SKEW", {})

    trend_20d = []
    for d in days[-20:]:
        vix_d = vix_map.get(d)
        vix3m_d = vix3m_map.get(d)
        skew_d = skew_map.get(d)
        ratio_d = round(vix_d / vix3m_d, 3) if (vix_d and vix3m_d and vix3m_d > 0) else None
        skew_val = round(skew_d, 2) if skew_d is not None else None
        if ratio_d is not None or skew_val is not None:
            trend_20d.append({"date": d[5:], "full_date": d, "skew": skew_val, "ratio": ratio_d})

    prior_stress = False
    stress_reason = None
    start_idx = max(60, len(days) - 15)
    for idx in range(start_idx, len(days)):
        d = days[idx]
        vix_d = vix_map.get(d)
        if not vix_d or vix_d <= 0:
            continue
        vix9d_d = vix9d_map.get(d)
        if vix9d_d and (vix9d_d / vix_d) > 1.05:
            prior_stress = True
            stress_reason = f"{d} 短端倒挂 {vix9d_d / vix_d:.2f}x"
            continue
        vix3m_d = vix3m_map.get(d)
        vvix_d = vvix_map.get(d)
        window = [vix_map[w] for w in days[idx - 59 : idx + 1] if w in vix_map]
        if len(window) == 60 and stdev(window) > 0 and vix3m_d and vvix_d:
            vz = (vix_d - mean(window)) / stdev(window)
            if vz > 2.0 and (vix_d / vix3m_d) > 1.03 and vvix_d > 110:
                prior_stress = True
                stress_reason = f"{d} 波动共振 Z={vz:.1f}σ"

    return trend_20d, prior_stress, stress_reason


def quote_metrics(raw, days, local_date):
    quotes = {}
    leaders = {}
    vol_series = {}
    metrics = {"vix_zscore": None, "vix_history_days": 0, "tech_below_ma20": None}
    vix_close = None
    for ticker in ALL_TICKERS:
        if (ticker, "Close") not in raw.columns:
            continue
        close = raw[ticker]["Close"].dropna().sort_index()
        by_date = {}
        for timestamp, val in close.items():
            stamp = timestamp.date().isoformat()
            price = number(val)
            if price is not None and price > 0 and stamp <= local_date:
                by_date[stamp] = price
        if ticker in VOL_TICKERS:
            vol_series[ticker] = by_date
        if len(by_date) < 2:
            continue
        ordered_days = sorted(by_date)
        prev_day, latest = ordered_days[-2:]
        prev, price = by_date[prev_day], by_date[latest]
        min_day = days[-1] if ticker.startswith("^") else days[-2]
        if latest < min_day or not prev or price <= 0:
            continue
        pct = round((price / prev - 1) * 100, 2)
        item = {"price": round(price, 2), "pct": pct, "date": latest}
        if not ticker.startswith("^"):
            sig, zm = calc_vol_stats(by_date, pct)
            if sig is not None:
                item["sigma_20d"] = sig
                item["z_move"] = zm
        if ticker in VOL_TICKERS and days[-1] in by_date:
            item["daily_close"] = round(by_date[days[-1]], 2)
        quotes[ticker] = item
        if ticker in LEADERS_10:
            window = [by_date[d] for d in days[-20:] if d in by_date]
            if len(window) >= 18:
                leaders[ticker] = window[-1] < mean(window)
        if ticker == "^VIX":
            vix_close = by_date.get(days[-1])
            window = [by_date[d] for d in days[-60:] if d in by_date]
            metrics["vix_history_days"] = len(window)
            if len(window) == 60 and stdev(window) > 0:
                metrics["vix_zscore"] = round((window[-1] - mean(window)) / stdev(window), 2)

    if len(leaders) == len(LEADERS_10):
        metrics["tech_below_ma20"] = sum(leaders.values())
    if "^VIX3M" in quotes:
        quotes["^VXV"] = quotes["^VIX3M"]

    trend_20d, prior_stress, stress_reason = compute_vol_trends(vol_series, days)
    if trend_20d:
        metrics["trend_20d"] = trend_20d
    metrics["prior_stress_15d"] = prior_stress
    if stress_reason:
        metrics["prior_stress_reason"] = stress_reason

    return quotes, metrics, vix_close, leaders


@lru_cache(maxsize=1)
def process_cache():
    return tempfile.TemporaryDirectory(
        prefix=f"yf-dashboard-{os.getpid()}-",
        dir=tempfile.gettempdir(),
        ignore_cleanup_errors=True,
    )


def fetch_yahoo_chart(ticker, days, local_date):
    """直连 Yahoo v8/finance/chart 接口：拿 6 个月日线、20D σ 波动率及盘前/盘后最新价。"""
    encoded = url_quote(ticker, safe="=^.-")
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = f"https://{host}/v8/finance/chart/{encoded}"
        try:
            resp = requests.get(
                url,
                params={"range": "6mo", "interval": "1d", "includePrePost": "true"},
                headers=YAHOO_HEADERS,
                timeout=12,
            )
            if resp.status_code != 200:
                continue
            body = resp.json()
            results = (body.get("chart") or {}).get("result") or []
            if not results:
                continue
            item = results[0]
            meta = item.get("meta") or {}
            stamps = item.get("timestamp") or []
            closes = ((item.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
            by_date = {}
            for ts, val in zip(stamps, closes):
                price = number(val)
                if price is None or price <= 0:
                    continue
                day_str = datetime.fromtimestamp(ts, tz=NY).date().isoformat()
                if day_str <= local_date:
                    by_date[day_str] = price
            if len(by_date) < 2:
                continue
            ordered_days = sorted(by_date)
            prev_day, latest_day = ordered_days[-2:]
            prev_close = by_date[prev_day]
            daily_close = by_date[latest_day]

            post_px = number(meta.get("postMarketPrice"))
            pre_px = number(meta.get("preMarketPrice"))
            reg_px = number(meta.get("regularMarketPrice"))
            live_price = post_px or pre_px or reg_px or daily_close
            is_ext = bool((post_px or pre_px) and abs(live_price - daily_close) > 1e-4)

            pct = round((live_price / prev_close - 1) * 100, 2) if prev_close > 0 else 0.0
            quote = {"price": round(live_price, 2), "pct": pct, "date": latest_day}
            if is_ext and daily_close > 0:
                quote["ext"] = True
                quote["ext_pct"] = round((live_price / daily_close - 1) * 100, 2)

            sig, zm = calc_vol_stats(by_date, pct)
            if sig is not None:
                quote["sigma_20d"] = sig
                quote["z_move"] = zm

            below_ma20 = None
            if ticker in LEADERS_10:
                window = [by_date[d] for d in days[-20:] if d in by_date]
                if len(window) >= 18:
                    below_ma20 = window[-1] < mean(window)
            return quote, below_ma20
        except Exception:
            continue
    return None, None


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
            print(f"[WARN] Batch {i // batch_size + 1} failed ({type(exc).__name__})")
    raw = pd.concat(frames, axis=1, sort=True) if frames else pd.DataFrame()
    if not raw.empty:
        quotes, metrics, vix_close, leaders = quote_metrics(raw, days, local_date)
    else:
        quotes, metrics, vix_close, leaders = (
            {},
            {"vix_zscore": None, "vix_history_days": 0, "tech_below_ma20": None, "prior_stress_15d": False},
            None,
            {},
        )

    # 对缺失的个股/ETF/外汇，直连 Yahoo v8 chart API 补齐（含盘前盘后与 20D σ）
    missing = [t for t in EQUITY_TICKERS if not t.startswith("^") and t not in quotes]
    if missing:
        print(f"[INFO] Fetching {len(missing)} assets via Yahoo v8 chart API")
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = pool.map(lambda t: (t, *fetch_yahoo_chart(t, days, local_date)), missing)
            for ticker, q, below_ma20 in results:
                if q is not None:
                    quotes[ticker] = q
                if below_ma20 is not None:
                    leaders[ticker] = below_ma20
        if len(leaders) == len(LEADERS_10):
            metrics["tech_below_ma20"] = sum(leaders.values())

    # 对极端偶发缺失，从上一版 data.json 兜底
    if isinstance(previous_quotes, dict):
        for ticker in ALL_TICKERS:
            if ticker not in quotes and ticker in previous_quotes:
                prev_item = previous_quotes[ticker]
                if isinstance(prev_item, dict) and number(prev_item.get("price")) is not None:
                    quotes[ticker] = dict(prev_item, stale=True)

    # 计算跨资产高收益信用风险偏好比（HYG / IEF）
    hyg = quotes.get("HYG")
    ief = quotes.get("IEF")
    if hyg and ief and number(hyg.get("price")) and number(ief.get("price")) and ief["price"] > 0:
        metrics["credit_ratio"] = round(hyg["price"] / ief["price"], 4)
        h_pct = number(hyg.get("pct")) or 0.0
        i_pct = number(ief.get("pct")) or 0.0
        metrics["credit_pct"] = round(((1 + h_pct / 100) / (1 + i_pct / 100) - 1) * 100, 2)
        metrics["credit_date"] = hyg.get("date") or ief.get("date")

    return quotes, metrics, vix_close


def main(snapshot_path=None):
    now = datetime.now(timezone.utc)
    days, capture_close = session_window(now)
    use_cache = snapshot_path is not None or (fetch_index is _DEFAULT_INDEX and fetch_treasury is _DEFAULT_TREASURY)
    snapshot_path = Path(snapshot_path) if snapshot_path is not None else Path("data.json")
    history_path = snapshot_path.with_name(HISTORY_FILE.name)
    hist = load_history(history_path)
    snapshot = load_snapshot(snapshot_path) if use_cache else {}
    previous = snapshot.get("metrics", {})
    cached = previous if previous.get("daily_as_of") == days[-1] else {}
    quotes, metrics, vix_close = download_quotes(
        days,
        now.astimezone(NY).date().isoformat(),
        previous_quotes=snapshot.get("quotes"),
    )
    if not quotes:
        raise RuntimeError("No current quotes available, keeping the last published snapshot")

    for symbol in ("COR1M", "DSPX"):
        value = number(cached.get(symbol.lower()))
        if value is None:
            value = fetch_index(symbol, days[-1])
        if value is not None:
            metrics[symbol.lower()] = round(value, 2)
    if "dspx" in metrics and vix_close and vix_close > 0:
        metrics["dspx_vix_ratio"] = round(metrics["dspx"] / vix_close, 3)

    gex = select_gex(now, days[-1], quotes, snapshot, capture_close)
    metrics.update(gex)
    metrics.update(daily_metrics(hist, days, capture_close, gex, cached=cached, now=now))
    if metrics["gex_history_days"] < 252:
        metrics["gex_reference"] = gex_reference(days, snapshot_path)

    output = {
        "schema_version": 2,
        "updated_at": now.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M SGT"),
        "quotes": quotes,
        "metrics": metrics,
        "treasury": cached_treasury(snapshot, days[-1]) or fetch_treasury(days[-1]),
    }
    write_json(snapshot_path, output)
    if capture_close:
        write_json(history_path, hist)
    print(
        f"[DONE] {len(quotes)} quotes, daily through {days[-1]}, "
        f"GEX closes {metrics['gex_history_days']}/252, "
        f"prior_stress_15d={metrics.get('prior_stress_15d')}"
    )


if __name__ == "__main__":
    main()
