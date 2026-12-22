"""Only confirmed, dated US sessions contribute to daily indicators."""

import csv
import json
import math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from time import sleep
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import requests
from bs4 import BeautifulSoup

NY = ZoneInfo("America/New_York")
# Long-dated SPX contracts extend beyond the default one-year forward calendar.
NYSE = xcals.get_calendar("XNYS", end=f"{date.today().year + 10}-12-31")
# Allow for the options session and delayed publication. Stop before overnight trading.
CLOSE_BUFFER = timedelta(minutes=90)
HISTORY_FILE = Path("history.json")
CBOE_SOURCE = "Cboe SPX 延迟期权链"
GEX_REFERENCE_URL = "https://squeezemetrics.com/monitor/static/DIX.csv"
PC_NAMES = {
    "EQUITY PUT/CALL RATIO": "pc_equity",
    "TOTAL PUT/CALL RATIO": "pc_total",
    "INDEX PUT/CALL RATIO": "pc_index",
}
CBOE_DAILY = "https://www.cboe.com/markets/us/options/market-statistics/daily/"
CBOE_CSV = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
TREASURY = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
_DEFAULT_GET = requests.get
_CBOE_SESSION = None
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json,text/csv,text/html,*/*",
    "Referer": "https://www.cboe.com/",
}


def session_window(now):
    """Return 252 completed session dates and today's close if capture is allowed."""
    local = now.astimezone(NY)
    session = NYSE.date_to_session(local.date(), direction="previous")
    close = NYSE.session_close(session).to_pydatetime().astimezone(NY)
    if local < close + CLOSE_BUFFER:
        session = NYSE.previous_session(session)
    capture = close + CLOSE_BUFFER <= local < datetime.combine(close.date(), time(20), NY)
    days = NYSE.sessions_window(session, -252).strftime("%Y-%m-%d").tolist()
    return days, close if capture else None


def number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def parse_gex_reference(text, days):
    """Rank the provider's own latest observation. Never combine it with local SPX GEX."""
    expected = set(days)
    if len(days) != 252 or len(expected) != 252 or days != sorted(days):
        raise ValueError("Expected 252 distinct ordered sessions")
    values = {}
    for row in csv.DictReader(text.lstrip("\ufeff").splitlines(), strict=True):
        stamp = row.get("date")
        if stamp not in expected:
            continue
        value = number(row.get("gex"))
        if value is None or stamp in values:
            raise ValueError(f"Missing or duplicate reference value for {stamp}")
        values[stamp] = value
    if len(values) != len(days):
        raise ValueError(f"Only {len(values)}/252 matched sessions through {days[-1]}")
    rank = sum(value <= values[days[-1]] for value in values.values())
    return {"source": "SqueezeMetrics", "start": days[0], "as_of": days[-1],
            "sessions": len(days), "rank": rank, "percentile": round(100 * rank / len(days), 2)}


def gex_reference(days, snapshot=Path("data.json")):
    """Reuse only the current summary across scheduled runs. Never archive source rows."""
    if snapshot.exists():
        try:
            cached = json.loads(snapshot.read_text(encoding="utf-8"))["metrics"]["gex_reference"]
            rank = cached["rank"]
            if (cached["source"] == "SqueezeMetrics" and cached["as_of"] == days[-1]
                    and cached["start"] == days[0] and cached["sessions"] == len(days) == 252
                    and type(rank) is int and 1 <= rank <= 252
                    and cached["percentile"] == round(100 * rank / 252, 2)):
                return cached
        except (OSError, ValueError, TypeError, KeyError):
            pass  # A missing or unreadable optional cache is a cache miss.
    try:
        response = requests.get(GEX_REFERENCE_URL, timeout=15)
        response.raise_for_status()
        return parse_gex_reference(response.content.decode("utf-8-sig"), days)
    except (requests.RequestException, ValueError, csv.Error) as exc:
        print(f"[WARN] SqueezeMetrics reference unavailable: {exc}")
        return None


def get_cboe(url, **kwargs):
    global _CBOE_SESSION
    if requests.get is not _DEFAULT_GET:
        get = requests.get
    else:
        if _CBOE_SESSION is None:
            _CBOE_SESSION = requests.Session()
        get = _CBOE_SESSION.get
    for attempt in range(2):
        delay = 1.0
        try:
            response = get(url, headers=HTTP_HEADERS, timeout=(5, 35), **kwargs)
        except (requests.Timeout, requests.ConnectionError):
            if attempt:
                raise
        else:
            status = response.status_code
            if attempt or type(status) is not int or status not in {429, 502, 503, 504}:
                response.raise_for_status()
                return response
            retry = number(response.headers.get("Retry-After"))
            if retry is not None:
                if retry > 5:
                    response.raise_for_status()  # Don't retry earlier than the server permits.
                    return response
                delay = max(1.0, retry)
        sleep(delay)


def load_snapshot(path=Path("data.json")):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (isinstance(data, dict) and data.get("schema_version") == 2
                and isinstance(data.get("metrics"), dict)):
            return data
    except (OSError, ValueError):
        pass
    return {}


def cached_treasury(snapshot, day):
    curve = snapshot.get("treasury")
    if not isinstance(curve, dict) or snapshot.get("metrics", {}).get("daily_as_of") != day:
        return None
    try:
        age = (date.fromisoformat(day) - date.fromisoformat(curve["date"])).days
    except (KeyError, TypeError, ValueError):
        return None
    values = {key: number(curve.get(key)) for key in ("y2", "y10", "spread_bp")}
    if 0 <= age <= 7 and None not in values.values():
        return {"date": curve["date"], **values}
    return None


def fetch_index(symbol, day):
    try:
        text = get_cboe(CBOE_CSV.format(symbol)).text.lstrip("\ufeff")
        target = date.fromisoformat(day).strftime("%m/%d/%Y")
        for row in csv.DictReader(text.splitlines()):
            if row.get("DATE") == target:
                value = number(row.get("CLOSE", row.get(symbol)))
                if value is not None:
                    return value
        print(f"[WARN] {symbol} missing for {day}")
    except (requests.RequestException, csv.Error, ValueError) as exc:
        print(f"[WARN] {symbol}: {exc}")
    return None


def parse_pc_ratios(html, day):
    # The site may serve the last available date even for a dated request.
    doc = BeautifulSoup(html, "html.parser")
    field = doc.select_one('input[placeholder="yyyy/mm/dd"]')
    if not field or datetime.strptime(field.get("value", ""), "%d %B %Y").date().isoformat() != day:
        raise ValueError(f"Cboe report date does not match {day}")
    ratios = {}
    for row in doc.select("tr"):
        cells = [cell.get_text(strip=True) for cell in row.find_all(["th", "td"])]
        if len(cells) == 2 and cells[0] in PC_NAMES:
            value = number(cells[1])
            if value is not None and value >= 0:
                ratios[PC_NAMES[cells[0]]] = value
    if not ratios:
        raise ValueError("Cboe ratios missing")
    return ratios


def fetch_pc_ratios(day):
    try:
        return parse_pc_ratios(get_cboe(CBOE_DAILY, params={"dt": day}).content, day)
    except (requests.RequestException, ValueError) as exc:
        print(f"[WARN] P/C {day}: {exc}")
        return {}


def fetch_treasury(day):
    """Use the same dated Treasury par curve for both legs, including across month-end."""
    end = date.fromisoformat(day)
    for month in (end, end.replace(day=1) - timedelta(days=1)):
        try:
            response = requests.get(TREASURY, params={
                "data": "daily_treasury_yield_curve",
                "field_tdr_date_value_month": month.strftime("%Y%m"),
            }, timeout=20)
            response.raise_for_status()
            curves = {}
            for row in ElementTree.fromstring(response.content).findall(".//{*}properties"):
                stamp = row.findtext("{*}NEW_DATE", "")[:10]
                y2 = number(row.findtext("{*}BC_2YEAR"))
                y10 = number(row.findtext("{*}BC_10YEAR"))
                if y2 is not None and y10 is not None and stamp and stamp <= day:
                    curves[stamp] = (y2, y10)
            if curves:
                stamp = max(curves)
                y2, y10 = curves[stamp]
                if (end - date.fromisoformat(stamp)).days <= 7:
                    return {"date": stamp, "y2": y2, "y10": y10,
                            "spread_bp": round((y10 - y2) * 100, 2)}
                break
        except (requests.RequestException, ElementTree.ParseError, ValueError) as exc:
            print(f"[WARN] Treasury: {exc}")
            break
    return {}


def load_history(path=None):
    # Fail the job on corrupt JSON rather than replacing the existing series.
    path = path or HISTORY_FILE
    hist = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if hist.get("version") == 2:
        return hist
    if "version" in hist:
        raise ValueError("Unsupported history version")
    # Old rows mix UTC snapshots, SPY estimates and individual stock proxies.
    return {"version": 2, "legacy": hist, "gex": [], **{k: [] for k in PC_NAMES.values()}}


def write_json(path, value):
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(encoded + "\n", encoding="utf-8", newline="\n")


def eligible_close(gex, day, close):
    if gex.get("gex_source") not in (None, "", CBOE_SOURCE) or gex.get("spx_gex_stale"):
        return None
    try:
        stamp = datetime.fromisoformat(gex["spx_last_trade_et"])
    except (KeyError, TypeError, ValueError):
        return None
    if (stamp.tzinfo and stamp.astimezone(NY).date().isoformat() == day
            and close <= stamp <= close + timedelta(minutes=30)):
        return number(gex.get("spx_net_gex_b"))
    return None


def backfill_reports(series, days, cached, now, metrics, capture_close):
    """Carry dated, published rows until the next allowed history write."""
    last_check = cached.get("pc_last_checked_utc")
    try:
        elapsed = now - datetime.fromisoformat(last_check)
        throttle = capture_close is None and timedelta(0) <= elapsed < timedelta(minutes=50)
    except (ValueError, TypeError):
        throttle = False
    reports = cached.get("pc_reports")
    for stamp in days[-5:]:
        rows = reports.get(stamp) if isinstance(reports, dict) else None
        pending = {}
        for key in PC_NAMES.values():
            value = number(rows.get(key)) if isinstance(rows, dict) else None
            if stamp not in series[key] and value is not None and value >= 0:
                series[key][stamp] = pending[key] = value
        if any(stamp not in series[key] for key in PC_NAMES.values()):
            if throttle:
                metrics["pc_last_checked_utc"] = last_check
            else:
                for key, value in fetch_pc_ratios(stamp).items():
                    if stamp not in series[key]:
                        series[key][stamp] = pending[key] = value
                metrics["pc_last_checked_utc"] = now.astimezone(timezone.utc).isoformat()
        if pending and capture_close is None:
            metrics.setdefault("pc_reports", {})[stamp] = pending


def daily_metrics(hist, days, capture_close, gex, *, cached=None, now=None):
    """Never persist a partial session or mix proxy values with the SPX series."""
    series = {}
    for key in ("gex", *PC_NAMES.values()):
        series[key] = {row["date"]: number(row["val"]) for row in hist[key]
                       if number(row["val"]) is not None}
    day = days[-1]
    if capture_close and day not in series["gex"]:
        value = eligible_close(gex, day, capture_close)
        if value is not None:
            series["gex"][day] = value

    metrics = {"daily_as_of": day}
    cached = cached if cached and cached.get("daily_as_of") == day else {}
    backfill_reports(series, days, cached, now or datetime.now(timezone.utc), metrics, capture_close)
    for key, values in series.items():
        window = days if key == "gex" else days[-5:]
        samples = [values[d] for d in window if d in values]
        metrics[f"{key}_history_days"] = len(samples)
        if key == "gex" and len(samples) == 252:
            metrics["spx_gex_pct_1y"] = round(100 * sum(v <= samples[-1] for v in samples) / 252)
        elif key != "gex" and len(samples) == 5:
            metrics[f"{key}_5dma"] = round(sum(samples) / 5, 3)
        if capture_close:
            hist[key] = [{"date": d, "val": values[d]} for d in sorted(values)[-252:]]
    return metrics
