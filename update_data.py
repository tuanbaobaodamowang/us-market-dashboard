import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist, mean, stdev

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
        remaining = settlement(sym[:-15], sym[-15:-9]) - now
    except ValueError:
        return None
    if remaining > 0:
        return strike, sym[-9] == "C", remaining / YEAR_SECONDS
    return None


def net_gex(spot, options, as_of=None, *, gex_source=CBOE_SOURCE):
    """Estimate exposure on live SPX contracts using positive calls and negative puts."""
    now = (as_of or datetime.now(timezone.utc)).timestamp()
    net = gross = covered = 0.0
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

        _, call, years = contract
        signed = (oi if call else -oi) * gamma
        net += signed
        gross += abs(signed)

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
    result = {
        "spx_net_gex_b": round(net * spot ** 2 / 1e9, 2),
        "gex_source": gex_source,
        "spx_flip_coverage_pct": round(100 * covered / gross, 2),
    }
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
    """Invert a credible midpoint, or accept only corroborated vendor volatility."""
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
    strike, call, years = terms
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
    """Limit outstanding requests and stop on a failed batch."""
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
    """Use Yahoo only for the dashboard. Its Greeks are estimated, never archived."""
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


def snapshot_spx(now, last_completed, snapshot):
    """Whitelist the fields of a single dated SPX chain, including a genuine zero."""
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
    fields = ("spx_chain_as_of_et", "spx_last_trade_et", "gex_source", "spx_flip_status")
    result = {key: metrics[key] for key in fields if isinstance(metrics.get(key), str)}
    for key in ("spx_net_gex_b", "spx_gamma_flip", "spx_gamma_flip_dist_pct", "spx_flip_coverage_pct"):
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


def quote_metrics(raw, days, local_date):
    """Expose the latest quotes separately from complete, date-aligned daily windows."""
    quotes = {}
    leaders = []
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
            if price is not None and stamp <= local_date:
                by_date[stamp] = price
        if len(by_date) < 2:
            continue
        prev_day, latest = list(by_date)[-2:]
        prev, price = by_date[prev_day], by_date[latest]
        if latest < days[-1] or not prev or price <= 0:
            continue
        quotes[ticker] = {
            "price": round(price, 2),
            "pct": round((price / prev - 1) * 100, 2),
            "date": latest,
        }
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


@lru_cache(maxsize=1)
def process_cache():
    return tempfile.TemporaryDirectory(
        prefix=f"yf-dashboard-{os.getpid()}-",
        dir=tempfile.gettempdir(),
        ignore_cleanup_errors=True,
    )


def fetch_stooq_quote(ticker, days):
    """Yahoo 失败时的兜底数据源：Stooq 免费日线 CSV，降低 GitHub IP 限流影响。"""
    if ticker.startswith("^"):
        return None
    sym = ticker.lower().replace(".", "-") + ".us"
    url = f"https://stooq.com/q/d/l/?s={sym}&i=d"
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        if resp.status_code != 200 or "No data" in resp.text:
            return None
        lines = [line.strip() for line in resp.text.splitlines() if line.strip()]
        if len(lines) < 3:
            return None
        rows = []
        for line in lines[1:]:
            parts = line.split(",")
            if len(parts) < 5:
                continue
            stamp = parts[0]
            close_val = number(parts[4])
            if close_val is not None and close_val > 0:
                rows.append((stamp, close_val))
        if len(rows) < 2:
            return None
        _, prev_price = rows[-2]
        latest_day, latest_price = rows[-1]
        if latest_day < days[-1]:
            return None
        return {
            "price": round(latest_price, 2),
            "pct": round((latest_price / prev_price - 1) * 100, 2),
            "date": latest_day,
            "src": "stooq",
        }
    except Exception:
        return None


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
    raw = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    if not raw.empty:
        quotes, metrics, vix_close = quote_metrics(raw, days, local_date)
    else:
        quotes, metrics, vix_close = (
            {},
            {"vix_zscore": None, "vix_history_days": 0, "tech_below_ma20": None},
            None,
        )

    missing_equities = [t for t in EQUITY_TICKERS if not t.startswith("^") and t not in quotes]
    if missing_equities:
        print(f"[INFO] Falling back to Stooq for {len(missing_equities)} equities/ETFs")
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = pool.map(lambda t: (t, fetch_stooq_quote(t, days)), missing_equities)
            for ticker, q in results:
                if q is not None:
                    quotes[ticker] = q

    if isinstance(previous_quotes, dict):
        for ticker in ALL_TICKERS:
            if ticker not in quotes and ticker in previous_quotes:
                prev_item = previous_quotes[ticker]
                if isinstance(prev_item, dict) and number(prev_item.get("price")) is not None:
                    quotes[ticker] = dict(prev_item, stale=True)

    equity_targets = [t for t in EQUITY_TICKERS if not t.startswith("^")]
    quotes = download_extended_quotes(equity_targets, quotes)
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
        f"GEX closes {metrics['gex_history_days']}/252"
    )


if __name__ == "__main__":
    main()
