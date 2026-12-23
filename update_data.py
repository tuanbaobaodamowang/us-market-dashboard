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
    # SPX and SPXO settle on the opening print. SPXW uses the regular or early close.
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
            continue  # A zero without opposite signs on either side is not a flip.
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
                    if not (oi and oi > 0 and iv and iv > 0.01 and strike and spot * 0.
