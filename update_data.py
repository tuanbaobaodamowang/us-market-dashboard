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
        stamp = datetime
