import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import pandas as pd

import daily_data as daily
import update_data as update


def empty_history():
    return {key: [] for key in ["gex", *daily.PC_NAMES.values()]}


def session(stamp):
    return daily.session_window(datetime.fromisoformat(stamp))


class CalendarTests(unittest.TestCase):
    def test_market_hours_and_overnight_do_not_capture(self):
        for stamp, expected in [
            ("2026-12-22T14:00+00:00", "2026-12-21"),
            ("2026-12-22T20:59+00:00", "2026-12-21"),
            ("2026-12-22T21:01+00:00", "2026-12-21"),
            ("2026-12-23T01:30+00:00", "2026-12-22"),
            ("2026-12-25T23:30+00:00", "2026-12-24"),
            ("2026-12-26T23:30+00:00", "2026-12-24"),
        ]:
            with self.subTest(stamp=stamp):
                days, close = session(stamp)
                self.assertEqual(days[-1], expected)
                self.assertIsNone(close)

    def test_dst_early_close_and_utc_midnight(self):
        for stamp, date, hour in [
            ("2026-07-08T21:31+00:00", "2026-07-08", 16),
            ("2026-12-24T19:31+00:00", "2026-12-24", 13),
            ("2026-12-23T00:10+00:00", "2026-12-22", 16),
        ]:
            with self.subTest(stamp=stamp):
                days, close = session(stamp)
                self.assertEqual(len(days), 252)
                self.assertEqual((days[-1], close.hour), (date, hour))


class ProviderTests(unittest.TestCase):
    @patch("daily_data.requests.get")
    def test_cboe_formats_and_session_filter(self, get):
        get.return_value.text = "DATE,OPEN,HIGH,LOW,CLOSE\n12/21/2026,1,4,2,3\n12/22/2026,9,9,9,9"
        self.assertEqual(daily.fetch_index("COR1M", "2026-12-21"), 3)
        get.return_value.text = "DATE,DSPX\n12/21/2026,34.43\n"
        self.assertEqual(daily.fetch_index("DSPX", "2026-12-21"), 34.43)
        self.assertIsNone(daily.fetch_index("DSPX", "2026-12-22"))
        for call in get.call_args_list:
            self.assertTrue(call.args[0].startswith("https://cdn.cboe.com/"))
            self.assertEqual(call.kwargs["headers"]["Referer"], "https://www.cboe.com/")

    def test_dated_pc_table_rejects_site_fallback(self):
        html = """<input placeholder="yyyy/mm/dd" value="21 December 2026">
            <table><tr><td>INDEX PUT/CALL RATIO</td><td>0.87</td></tr>
            <tr><td>SPX + SPXW PUT/CALL RATIO</td><td>0.66</td></tr>
            <tr><td>TOTAL PUT/CALL RATIO</td><td>NaN</td></tr></table>"""
        self.assertEqual(daily.parse_pc_ratios(html, "2026-12-21"), {"pc_index": 0.87})
        with self.assertRaises(ValueError):
            daily.parse_pc_ratios(html, "2026-12-18")

    @patch("daily_data.requests.get")
    def test_treasury_uses_matched_date_and_basis_points(self, get):
        get.return_value.content = b"""<feed xmlns:m="example" xmlns:d="data">
          <m:properties><d:NEW_DATE>2026-12-21T00:00:00</d:NEW_DATE>
            <d:BC_10YEAR>5.02</d:BC_10YEAR><d:BC_2YEAR>4.86</d:BC_2YEAR></m:properties>
          <m:properties><d:NEW_DATE>2026-12-22</d:NEW_DATE>
            <d:BC_10YEAR>5.03</d:BC_10YEAR></m:properties></feed>"""
        self.assertEqual(daily.fetch_treasury("2026-12-22"),
                         {"date": "2026-12-21", "y2": 4.86, "y10": 5.02, "spread_bp": 16})

    @patch("daily_data.requests.get")
    def test_spx_timestamp_and_invalid_options(self, get):
        good = {"option": "SPX270115C06000000", "open_interest": 10000, "gamma": 0.01}
        bad = dict(good, option="SPX270115X06000000")
        data = {"current_price": 6000, "options": [good, bad], "last_trade_time": "2026-12-21T16:14:59"}
        get.return_value.json.return_value = {"data": data}
        now = datetime.fromisoformat("2026-12-21T22:35+00:00")
        result = update.compute_spx_gex_from_cboe(now, "2026-12-21")
        self.assertEqual(get.call_args.args[0], "https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json")
        self.assertEqual(result["spx_net_gex_b"], 3.6)
        self.assertNotIn("spx_gamma_flip", result)
        self.assertFalse(update.net_gex(6000, [bad, dict(good, gamma=float("nan"))]))
        self.assertFalse(update.compute_spx_gex_from_cboe(now, "2026-12-22"))


class GammaFlipTests(unittest.TestCase):
    now = datetime.fromisoformat("2026-12-22T15:00:00-05:00")
    call = {"option": "SPXW261231C06100000", "delta": 0.30, "iv": 0.2,
            "open_interest": 100, "gamma": 0.001}
    put = dict(call, option="SPXW261231P05900000", delta=-0.30)

    def test_reprice_straddles_zero_and_matches_analytic_crossing(self):
        # Equal tenor/IV and symmetric deltas give a zero at spot. Scaling
        # one side shifts it by log(put weight/call weight) * sigmaT / (2*z).
        import math
        from statistics import NormalDist
        result = update.net_gex(6000, [self.call, self.put], self.now)
        self.assertEqual(result["spx_gamma_flip"], 6000)
        self.assertEqual(result["spx_gamma_flip_dist_pct"], 0)
        self.assertEqual(result["spx_net_gex_b"], 0)
        t = (9 + 1 / 24) / 365
        expected = 6000 * math.exp(math.log(2) * 0.2 * math.sqrt(t) / (2 * NormalDist().inv_cdf(0.7)))
        result = update.net_gex(6000, [self.call, dict(self.put, open_interest=200)], self.now)
        self.assertAlmostEqual(result["spx_gamma_flip"], expected, delta=0.06)
        self.assertLess(result["spx_gamma_flip_dist_pct"], 0)

    def test_absent_tangent_multiple_and_reversed_crossings(self):
        self.assertIsNone(update.nearest_crossing(100, lambda x: (x - 100) ** 2))
        self.assertIsNone(update.nearest_crossing(100, lambda x: x - 120))
        root, rising = update.nearest_crossing(100, lambda x: (x - 94) * (x - 101))
        self.assertAlmostEqual(root, 101, delta=0.01)
        self.assertTrue(rising)
        single = update.net_gex(6000, [self.call], self.now)
        self.assertEqual(single["spx_flip_status"], "no_crossing")
        self.assertNotIn("spx_gamma_flip", single)
        reversed_pair = [dict(self.call, delta=0.7), dict(self.put, delta=-0.7)]
        self.assertEqual(update.net_gex(6000, reversed_pair, self.now)["spx_flip_status"], "ambiguous")

    def test_incomplete_greeks_keep_net_but_not_flip(self):
        for bad in (dict(self.call, iv=0), dict(self.call, delta=None), dict(self.call, delta=1)):
            result = update.net_gex(6000, [bad, self.put], self.now)
            self.assertEqual(result["spx_flip_coverage_pct"], 50)
            self.assertEqual(result["spx_flip_status"], "insufficient_inputs")
            self.assertEqual(result["spx_net_gex_b"], 0)
            self.assertNotIn("spx_gamma_flip_dist_pct", result)

    def test_settlement_times_exclude_expired_contracts_and_honor_half_days(self):
        for root, hour in (("SPX", "09:30"), ("SPXO", "09:30"), ("SPXW", "13:00")):
            with self.subTest(root=root):
                expires = datetime.fromisoformat("2026-12-24T" + hour + ":00-05:00")
                item = dict(self.call, option=root + "261224C06000000")
                self.assertTrue(update.net_gex(6000, [item], expires - timedelta(minutes=1)))
                self.assertFalse(update.net_gex(6000, [item], expires))
        self.assertTrue(update.net_gex(6000, [dict(self.call, option="SPX280121C06000000")], self.now))

    @patch("update_data.get_cboe")
    def test_snapshot_time_not_underlying_print_drives_expiry(self, get):
        data = {"current_price": 6000, "last_trade_time": "2026-12-21T16:14:59",
                "options": [self.call, self.put, dict(self.call, option="SPXW261222C06000000",
                                                      open_interest=500000)]}
        get.return_value.json.return_value = {"timestamp": "2026-12-22 21:05:00", "data": data}
        now = datetime.fromisoformat("2026-12-22T21:06:00+00:00")
        result = update.compute_spx_gex_from_cboe(now, "2026-12-21")
        self.assertEqual(result["spx_net_gex_b"], 0)
        self.assertEqual(result["spx_gamma_flip"], 6000)
        self.assertFalse(update.compute_spx_gex_from_cboe(now + timedelta(hours=2), "2026-12-21"))


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.days, _ = session("2026-12-22T13:00+00:00")
        self.rows = [f"{d},{i - 100}" for i, d in enumerate(self.days[:-1])]
        self.rows.append(f"{self.days[-1]},14.5")

    def parse(self, rows):
        return daily.parse_gex_reference("date,gex\n" + "\n".join(rows), self.days)

    def test_rank_by_session_not_csv_position(self):
        result = self.parse(["2026-12-22,-1000", *reversed(self.rows), "2025-01-02,500"])
        self.assertEqual(result, {"source": "SqueezeMetrics", "start": self.days[0],
                                  "as_of": self.days[-1], "sessions": 252,
                                  "rank": 116, "percentile": 46.03})
        self.assertEqual(self.parse(self.rows[:-1] + [f"{self.days[-1]},0"])["rank"], 102)

    def test_no_shortcuts_for_stale_duplicate_or_invalid_rows(self):
        for rows in [self.rows[:-1], self.rows[1:] + [self.rows[1]],
                     self.rows + [self.rows[-1]],
                     self.rows[1:] + [f"{self.days[0]},NaN"],
                     self.rows[1:] + [f"{self.days[0]},inf"],
                     self.rows[1:] + [f"{self.days[0]},"]]:
            with self.assertRaises(ValueError):
                self.parse(rows)

    @patch("daily_data.requests.get")
    def test_reuse_only_for_same_source_and_window(self, get):
        result = self.parse(self.rows)
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / "data.json"
            daily.write_json(snapshot, {"metrics": {"gex_reference": result}})
            self.assertEqual(daily.gex_reference(self.days, snapshot), result)
            get.assert_not_called()
            future, _ = session("2026-12-22T23:00+00:00")
            get.return_value.content = ("date,gex\n" + "\n".join(self.rows)).encode()
            self.assertIsNone(daily.gex_reference(future, snapshot))
            get.assert_called_once()
            daily.write_json(snapshot, {"metrics": {"gex_reference": dict(result, source="SPY")}})
            self.assertEqual(daily.gex_reference(self.days, snapshot), result)
            self.assertEqual(get.call_count, 2)

    @patch("daily_data.requests.get", side_effect=daily.requests.Timeout("test"))
    def test_outage_is_optional_and_does_not_relabel_old_values(self, get):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(daily.gex_reference(self.days, Path(folder) / "no-snapshot.json"))
            get.assert_called_once()


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.days, self.close = session("2026-12-22T23:00+00:00")
        self.hist = empty_history()
        fetch = patch("daily_data.fetch_pc_ratios", return_value={})
        self.fetch = fetch.start()
        self.addCleanup(fetch.stop)

    def test_legacy_data_is_preserved_but_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.json"
            legacy = {"gex": [{"date": self.days[-1], "val": 1.5}]}
            path.write_text(json.dumps(legacy))
            with patch.object(daily, "HISTORY_FILE", path):
                result = daily.load_history()
                self.assertEqual(result["legacy"], legacy)
                self.assertEqual(result["gex"], [])
                path.write_text("{")
                with self.assertRaises(json.JSONDecodeError):
                    daily.load_history()

    def test_retains_first_eligible_close_and_excludes_proxies(self):
        good = {"spx_last_trade_et": self.close.isoformat(), "spx_net_gex_b": 0.0}
        for close, item in [(None, good), (self.close, {"spy_net_gex_b": 123}),
                            (self.close, dict(good, spx_last_trade_et=(self.close - timedelta(seconds=1)).isoformat()))]:
            daily.daily_metrics(self.hist, self.days, close, item)
            self.assertEqual(self.hist["gex"], [])
        daily.daily_metrics(self.hist, self.days, self.close, good)
        daily.daily_metrics(self.hist, self.days, self.close, dict(good, spx_net_gex_b=55))
        self.assertEqual(self.hist["gex"], [{"date": self.days[-1], "val": 0.0}])

    def test_gex_window_and_duplicate_dates(self):
        rows = [{"date": day, "val": i} for i, day in enumerate(self.days)]
        self.hist["gex"] = rows[:-1] + [rows[0]]
        m = daily.daily_metrics(self.hist, self.days, None, {})
        self.assertNotIn("spx_gex_pct_1y", m)
        self.assertEqual(m["gex_history_days"], 251)
        self.hist["gex"] = [{"date": "2024-01-01", "val": 5000}] + rows
        m = daily.daily_metrics(self.hist, self.days, self.close, {})
        self.assertEqual(m["spx_gex_pct_1y"], 100)
        self.assertEqual(len(self.hist["gex"]), 252)

    def test_pc_needs_five_specific_reports_and_backfills_only_published_data(self):
        self.hist["pc_index"] = [{"date": d, "val": 1} for d in self.days[-6:-1]]
        m = daily.daily_metrics(self.hist, self.days, None, {})
        self.assertNotIn("pc_index_5dma", m)
        self.assertEqual(m["pc_index_history_days"], 4)
        self.fetch.return_value = {"pc_index": 1.5}
        m = daily.daily_metrics(self.hist, self.days, None, {})
        self.assertEqual(m["pc_index_5dma"], 1.1)
        self.assertEqual(self.hist["pc_index"][-1]["date"], self.days[-2])

    def test_vix_requires_60_complete_closes_excluding_today(self):
        prices = list(range(10, 70)) + [140]
        raw = pd.DataFrame({("^VIX", "Close"): prices, ("AAPL", "Close"): prices},
                           index=pd.to_datetime(self.days[-60:] + ["2026-12-23"]))
        quotes, m, vix = update.quote_metrics(raw, self.days, "2026-12-23")
        self.assertEqual((quotes["^VIX"]["price"], quotes["^VIX"]["daily_close"], vix), (140, 69, 69))
        self.assertAlmostEqual(m["vix_zscore"], 1.69, places=2)
        self.assertIsNone(m["tech_below_ma20"])
        _, m, _ = update.quote_metrics(raw.iloc[1:], self.days, "2026-12-23")
        self.assertIsNone(m["vix_zscore"])
        self.assertEqual(m["vix_history_days"], 59)

    def test_scheduled_run_writes_history_only_after_close(self):
        raw = pd.DataFrame({("^VIX", "Close"): [16, 17, 18]},
                           index=pd.to_datetime(self.days[-3:]))
        gex = {"spx_last_trade_et": self.close.isoformat(), "spx_net_gex_b": -3.5}
        with (patch.object(update, "datetime", wraps=datetime) as clock,
              patch.object(update.yf, "download", return_value=raw),
              patch.object(update, "load_history", return_value=self.hist),
              patch.object(update, "fetch_index", return_value=None),
              patch.object(update, "fetch_treasury", return_value={}),
              patch.object(update, "gex_reference", return_value={"percentile": 46.03}) as reference,
              patch.object(update, "compute_spx_gex_from_cboe", return_value=gex),
              patch.object(update, "write_json") as write):
            clock.now.return_value = self.close - timedelta(hours=1)
            update.main()
            write.assert_called_once()
            self.assertEqual(write.call_args.args[0], Path("data.json"))
            self.assertEqual(write.call_args.args[1]["metrics"]["daily_as_of"], self.days[-2])
            metrics = write.call_args.args[1]["metrics"]
            self.assertEqual(metrics["gex_reference"]["percentile"], 46.03)
            self.assertNotIn("spx_gex_pct_1y", metrics)
            self.assertEqual(self.hist["gex"], [])
            clock.now.return_value = self.close + timedelta(hours=2)
            update.main()
            self.assertEqual(write.call_args, call(daily.HISTORY_FILE, self.hist))
            self.assertEqual(self.hist["gex"], [{"date": self.days[-1], "val": -3.5}])
            self.assertNotIn("gex_reference", self.hist)
            reference.reset_mock()
            self.hist["gex"] = [{"date": d, "val": i} for i, d in enumerate(self.days)]
            update.main()
            reference.assert_not_called()
            metrics = write.call_args_list[-2].args[1]["metrics"]
            self.assertNotIn("gex_reference", metrics)
            self.assertEqual(metrics["spx_gex_pct_1y"], 100)


class ChainTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.fromisoformat("2026-12-22T18:00:00-05:00")
        self.days, self.close = daily.session_window(self.now)
        self.day = self.days[-1]
        self.quotes = {"^GSPC": {"price": 6000, "date": self.day}, "^IRX": {"price": 4.3}}
        self.enterContext(patch.object(daily, "fetch_pc_ratios", return_value={}))
        self.cboe = self.enterContext(patch.object(daily.requests, "get"))
        self.yahoo = self.enterContext(patch.object(update.yf, "Ticker"))
        self.spy = self.enterContext(patch.object(update, "compute_gex_fallback_spy_yf",
                                                 return_value={"spy_net_gex_b": 1.5}))

    def yahoo_prices(self):
        # Matched 20% volatility, 4.3% short rate, 1.3% yield, Dec 31 PM.
        def row(symbol, strike, price):
            return {"contractSymbol": symbol, "strike": strike, "openInterest": 10000,
                    "bid": price - 0.01, "ask": price + 0.01, "lastPrice": 0, "impliedVolatility": 0}

        stock = self.yahoo.return_value
        stock.options = ("2026-12-21", "2026-12-31", "2028-04-21")
        stock.option_chain.return_value = SimpleNamespace(
            calls=pd.DataFrame([row("SPXW261231C06100000", 6100, 37.06858037096)]),
            puts=pd.DataFrame([row("SPXW261231P05900000", 5900, 33.37738447814)]))
        return stock.option_chain.return_value

    def select(self, cached=None):
        return update.select_gex(self.now, self.day, self.quotes, cached or {}, self.close)

    def test_forbidden_once_then_yahoo_matches_analytic_crossing_and_cannot_archive(self):
        self.cboe.return_value = daily.requests.Response()
        self.cboe.return_value.status_code = 403
        self.cboe.return_value.reason = "Forbidden"
        self.yahoo_prices()
        with redirect_stdout(StringIO()) as log:
            result = self.select()
        self.assertIn("[WARN] Cboe SPX chain: 403", log.getvalue())
        self.cboe.assert_called_once()
        self.yahoo.assert_called_once_with("^SPX")
        self.yahoo.return_value.option_chain.assert_called_once_with("2026-12-31")
        self.assertEqual(result["gex_source"], update.YAHOO_SOURCE)
        self.assertEqual(result["spx_net_gex_b"], .03)
        # Equal OI and vol imply sqrt(K1*K2)*exp(-(r-q+vol^2/2)*T).
        self.assertAlmostEqual(result["spx_gamma_flip"], 5991.843333, delta=.06)
        self.assertEqual(result["spx_flip_coverage_pct"], 100)
        self.assertEqual(result["spx_last_trade_et"], self.close.isoformat())
        self.assertEqual(result["spx_chain_as_of_et"], self.now.isoformat())
        self.spy.assert_not_called()
        hist = empty_history()
        for item in (result, dict(result, gex_source=daily.CBOE_SOURCE, spx_gex_stale=True),
                     dict(result, gex_source="unknown")):
            daily.daily_metrics(hist, self.days, self.close, item)
            self.assertEqual(hist["gex"], [])
        daily.daily_metrics(hist, self.days, self.close, dict(result, gex_source=daily.CBOE_SOURCE))
        self.assertEqual(hist["gex"], [{"date": self.day, "val": .03}])

    def test_zero_gamma_warns_then_yahoo_uses_history_when_quote_missing(self):
        self.yahoo_prices()
        self.quotes.clear()
        self.yahoo.return_value.history.return_value = pd.DataFrame(
            {"Close": [5800, 6000]}, index=pd.to_datetime(["2026-12-21", self.day]))
        self.cboe.return_value.status_code = 200
        self.cboe.return_value.json.return_value = {
            "timestamp": self.now.isoformat(),
            "data": {"current_price": 6000, "last_trade_time": self.close.isoformat(),
                     "options": [dict(GammaFlipTests.call, gamma=0), dict(GammaFlipTests.put, gamma=None)]}}
        with redirect_stdout(StringIO()) as log:
            result = self.select()
        self.assertIn("[WARN] Cboe SPX chain returned zero valid gamma exposure", log.getvalue())
        self.cboe.assert_called_once()
        self.yahoo.return_value.history.assert_called_once_with(period="5d")
        self.assertEqual(result["gex_source"], update.YAHOO_SOURCE)
        self.assertEqual(result["spx_net_gex_b"], .03)
        self.assertAlmostEqual(result["spx_gamma_flip"], 5991.843333, delta=.06)
        self.spy.assert_not_called()

    def test_midpoint_spread_intrinsic_and_vendor_iv_guards(self):
        row = {"bid": 1, "ask": 65, "impliedVolatility": 0, "lastPrice": 12}
        self.assertIsNone(update.yahoo_iv(row, 6000, 6000, .1, True))
        row.update(bid=0, ask=0, impliedVolatility=.2)
        self.assertIsNone(update.yahoo_iv(row, 6012, 6000, .1, True))
        self.assertIsNone(update.yahoo_iv(row, 6000, 6012, .1, False))
        self.assertEqual(update.yahoo_iv(dict(row, bid=.5), 6012, 6000, .1, True), .2)
        self.assertEqual(update.yahoo_iv(dict(row, lastPrice=12.01), 6012, 6000, .1, True), .2)

    def test_yahoo_observation_time_450_day_limit_and_intraday_settlement(self):
        chain = self.yahoo_prices()
        boundary = self.now.date() + timedelta(days=450)
        self.yahoo.return_value.options = (boundary.isoformat(), (boundary + timedelta(days=1)).isoformat())
        now = self.now.replace(hour=14)
        result = update.compute_spx_gex_from_yfinance_spx(now, self.day, self.quotes)
        self.assertEqual(result["spx_last_trade_et"], now.isoformat())
        self.yahoo.return_value.option_chain.assert_called_once_with(boundary.isoformat())
        row = chain.calls.iloc[0].to_dict()
        row.update(bid=0, ask=0, impliedVolatility=.2, lastPrice=2)
        for root in ("SPX", "SPXO", "SPXW"):
            row["contractSymbol"] = root + "261222C06100000"
            self.assertEqual(bool(update.yahoo_contract(row, 6000, now.timestamp(), .043)), root == "SPXW")

    def test_yahoo_dirty_iv_bad_dates_and_last_trade_guards(self):
        chain = self.yahoo_prices()
        for iv, last in [(0., 1), (.00001, 1), (.2, 0), (2.51, 2), (.2, 2)]:
            for frame in [chain.calls, chain.puts]:
                frame["bid"] = frame["ask"] = 0
                frame["impliedVolatility"] = iv
                frame["lastPrice"] = last
            result = update.compute_spx_gex_from_yfinance_spx(self.now, self.day, self.quotes)
            if iv == .2 and last:
                self.assertAlmostEqual(result["spx_gamma_flip"], 5991.84, delta=.06)
            else:
                self.assertEqual(result, {})
        for day in ("2026-12-21", "2026-12-23"):
            self.quotes["^GSPC"]["date"] = day
            self.assertFalse(update.compute_spx_gex_from_yfinance_spx(self.now, self.day, self.quotes))


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.fromisoformat("2026-12-22T15:45:00-05:00")
        self.days, _ = daily.session_window(self.now)
        self.day = self.days[-1]
        self.close = datetime.fromisoformat(self.day + "T16:00:00-05:00")
        self.metrics = {"daily_as_of": self.day, "spx_net_gex_b": 0, "spx_gamma_flip": 6000, "spx_gamma_flip_dist_pct": 0,
                        "spx_flip_status": "estimated", "spx_flip_coverage_pct": 100,
                        "gex_source": daily.CBOE_SOURCE, "spx_last_trade_et": self.close.isoformat(),
                        "spx_chain_as_of_et": (self.close + timedelta(minutes=15)).isoformat()}
        self.cboe = self.enterContext(patch.object(update, "compute_spx_gex_from_cboe", return_value={}))
        self.yahoo = self.enterContext(patch.object(update, "compute_spx_gex_from_yfinance_spx", return_value={}))
        self.spy = self.enterContext(patch.object(update, "compute_gex_fallback_spy_yf",
                                                 return_value={"spy_net_gex_b": .5}))

    def select(self, now, previous):
        days, close = daily.session_window(now)
        snapshot = {"schema_version": 2, "metrics": previous}
        return update.select_gex(now, days[-1], {}, snapshot, close)

    def test_stale_keeps_original_timestamps_without_sliding_ttl_or_splicing(self):
        old = self.now - timedelta(hours=6)
        previous = dict(self.metrics, spx_last_trade_et=old.isoformat(), spx_chain_as_of_et=old.isoformat(),
                        spy_net_gex_b=5, gex_reference={"rank": 100})
        result = self.select(self.now, previous)
        self.assertTrue(result["spx_gex_stale"])
        self.assertIn("最近有效快照", result["spx_gex_stale_reason"])
        self.assertNotIn("spy_net_gex_b", result)
        self.assertNotIn("gex_reference", result)
        self.assertEqual({k: result[k] for k in self.metrics if k != "daily_as_of"},
                         {k: previous[k] for k in self.metrics if k != "daily_as_of"})
        self.spy.assert_not_called()
        self.assertEqual(self.select(self.now + timedelta(seconds=1), result), {"spy_net_gex_b": .5})
        self.yahoo.return_value = {"spx_net_gex_b": 2, "spx_flip_status": "insufficient_inputs"}
        self.assertEqual(self.select(self.now, previous), self.yahoo.return_value)

    def test_intraday_prefers_recent_same_day_cboe_before_yahoo_to_prevent_0dte_whipsaw(self):
        recent = self.now - timedelta(hours=2)
        same_day_cboe = dict(self.metrics, spx_net_gex_b=-16.0, spx_last_trade_et=recent.isoformat(),
                             spx_chain_as_of_et=recent.isoformat())
        self.yahoo.return_value = {"spx_net_gex_b": 10.2, "gex_source": update.YAHOO_SOURCE}
        retained = self.select(self.now, same_day_cboe)
        self.assertTrue(retained["spx_gex_stale"])
        self.assertEqual(retained["spx_net_gex_b"], -16.0)
        self.yahoo.assert_not_called()
        # Once older than 2 hours (or from a prior day/Yahoo source), fall through to live Yahoo ^SPX.
        expired = dict(same_day_cboe, spx_chain_as_of_et=(recent - timedelta(seconds=1)).isoformat())
        self.assertEqual(self.select(self.now, expired), self.yahoo.return_value)
        prior_day = dict(same_day_cboe, spx_chain_as_of_et="2026-12-21T15:50:00-05:00")
        self.assertEqual(self.select(self.now.replace(hour=10, minute=0), prior_day), self.yahoo.return_value)
        yahoo_cached = dict(same_day_cboe, gex_source=update.YAHOO_SOURCE)
        self.assertEqual(self.select(self.now, yahoo_cached), self.yahoo.return_value)

    def test_overnight_expiry_invalid_and_future_snapshots(self):
        after = datetime.fromisoformat("2026-12-22T16:31:00-05:00")
        previous = dict(self.metrics, spx_chain_as_of_et=(after - timedelta(hours=24)).isoformat())
        self.assertTrue(self.select(after, previous)["spx_gex_stale"])
        self.assertEqual(self.select(after + timedelta(seconds=1), previous), {"spy_net_gex_b": .5})
        for stamp in ("2026-12-18T16:10:00-05:00", after.isoformat(), "bad", "2026-12-22", None):
            item = dict(self.metrics, spx_chain_as_of_et=stamp)
            self.assertEqual(self.select(self.now, item), {"spy_net_gex_b": .5})
        for version, day in [(1, self.day), (2, "2026-12-22")]:
            snapshot = {"schema_version": version, "metrics": previous}
            self.assertFalse(update.retain_recent_spx_gex(after, day, snapshot))

    def test_regular_session_boundary_uses_tighter_limit(self):
        snapshot = {"schema_version": 2, "metrics": self.metrics}
        for hour, minute in [(9, 40), (16, 30)]:
            now = self.now.replace(hour=hour, minute=minute)
            self.metrics["spx_chain_as_of_et"] = (now - timedelta(hours=7)).isoformat()
            self.assertEqual(update.retain_recent_spx_gex(now, self.day, snapshot), {})
            outside = now + timedelta(minutes=-1 if hour == 9 else 1)
            self.assertTrue(update.retain_recent_spx_gex(outside, self.day, snapshot)["spx_gex_stale"])

    def test_quiet_reuses_only_verified_closes_and_never_during_capture(self):
        for now in (self.close + timedelta(hours=4), self.now.replace(hour=9, minute=39)):
            cached = self.select(now, self.metrics)
            self.assertEqual(cached["spx_chain_as_of_et"], self.metrics["spx_chain_as_of_et"])
            self.assertNotIn("spx_gex_stale", cached)
        self.cboe.assert_not_called()
        self.yahoo.assert_not_called()
        for item in [dict(self.metrics, spx_gex_stale=True), dict(self.metrics, gex_source=update.YAHOO_SOURCE),
                     dict(self.metrics, daily_as_of=self.days[-2]),
                     dict(self.metrics, spx_last_trade_et=(self.close - timedelta(minutes=1)).isoformat())]:
            self.assertTrue(self.select(self.now.replace(hour=9, minute=30), item)["spx_gex_stale"])
        self.assertTrue(self.select(self.close + timedelta(hours=2), self.metrics)["spx_gex_stale"])
        self.assertEqual(self.cboe.call_count, 5)
        self.assertEqual(self.yahoo.call_count, 5)
        friday = datetime.fromisoformat("2026-12-25T12:00:00-05:00")
        holiday = dict(self.metrics, daily_as_of="2026-12-24", spx_chain_as_of_et="2026-12-24T13:15:00-05:00",
                       spx_last_trade_et="2026-12-24T13:00:00-05:00")
        for offset in (0, 1, 2):
            self.assertNotIn("spx_gex_stale", self.select(friday + timedelta(days=offset), holiday))
        self.assertEqual(self.cboe.call_count, 5)

    def test_eod_read_from_v2_without_requests_and_reject_wrong_day(self):
        curve = {"date": self.day, "y2": 4.0, "y10": 4.2, "spread_bp": 20.0}
        m = {"daily_as_of": self.day, "cor1m": 0, "dspx": 35.5}
        with (tempfile.TemporaryDirectory() as folder,
              patch.object(update, "datetime", wraps=datetime) as clock,
              patch.object(update, "download_quotes", side_effect=lambda *_: ({"^VIX": {}}, {}, 20)),
              patch.object(update, "load_history", return_value=empty_history()),
              patch.object(daily, "fetch_pc_ratios", return_value={}),
              patch.object(update, "gex_reference", return_value=None),
              patch.object(daily.requests, "get") as get,
              patch.object(update, "write_json") as write):
            clock.now.return_value = self.now
            path = Path(folder) / "data.json"
            daily.write_json(path, {"schema_version": 2, "metrics": m, "treasury": curve})
            update.main(snapshot_path=path)
            output = write.call_args.args[1]
            self.assertEqual(output["treasury"], curve)
            self.assertEqual(output["metrics"]["cor1m"], 0)
            self.assertEqual(output["metrics"]["dspx_vix_ratio"], 1.775)
            get.assert_not_called()
            with (patch.object(update, "fetch_index", return_value=None) as index,
                  patch.object(update, "fetch_treasury", return_value={}) as treasury):
                update.main(snapshot_path=path)
                index.assert_not_called()
                treasury.assert_not_called()
                update.main()
                self.assertEqual(index.call_args_list, [call("COR1M", self.day), call("DSPX", self.day)])
                treasury.assert_called_once_with(self.day)
            self.assertIsNone(daily.cached_treasury(output, self.days[-2]))
            for invalid in [dict(curve, y2="nan"), dict(curve, date="2026-12-22"), dict(curve, spread_bp=None)]:
                self.assertIsNone(daily.cached_treasury(dict(output, treasury=invalid), self.day))
            daily.write_json(path, {"schema_version": 1, "metrics": m})
            self.assertEqual(daily.load_snapshot(path), {})
            path.write_bytes(b"{")
            self.assertEqual(daily.load_snapshot(path), {})

    def test_capture_rechecks_pc_and_archives_only_fresh_cboe_on_disk(self):
        now = self.close + timedelta(hours=2)
        cached = dict(self.metrics, pc_last_checked_utc=(now - timedelta(minutes=10)).isoformat())
        with (tempfile.TemporaryDirectory() as folder,
              patch.object(update, "datetime", wraps=datetime) as clock,
              patch.object(update, "download_quotes", side_effect=lambda *_: ({"^VIX": {}}, {}, 20)),
              patch.object(update, "fetch_index", return_value=None),
              patch.object(update, "fetch_treasury", return_value={}),
              patch.object(update, "gex_reference", return_value=None),
              patch.object(daily, "fetch_pc_ratios", return_value={}) as fetch):
            clock.now.return_value = now
            path = Path(folder) / "data.json"
            history = path.with_name("history.json")
            daily.write_json(path, {"schema_version": 2, "metrics": cached})
            update.main(path)
            self.assertIn(call(self.day), fetch.call_args_list)
            self.assertTrue(daily.load_snapshot(path)["metrics"]["spx_gex_stale"])
            self.assertEqual(daily.load_history(history)["gex"], [])
            self.yahoo.return_value = dict(self.metrics, gex_source=update.YAHOO_SOURCE)
            update.main(path)
            self.assertNotIn("spx_gex_stale", daily.load_snapshot(path)["metrics"])
            self.assertEqual(daily.load_history(history)["gex"], [])
            self.cboe.return_value = dict(self.metrics, spx_net_gex_b=-3)
            update.main(path)
            self.assertEqual(daily.load_snapshot(path)["metrics"]["gex_source"], daily.CBOE_SOURCE)
            self.assertEqual(daily.load_history(history)["gex"], [{"date": self.day, "val": -3}])

    @patch("daily_data.fetch_pc_ratios")
    def test_unpublished_pc_throttle_preserves_partial_rows_and_check_time(self, fetch):
        hist = empty_history()
        for key in daily.PC_NAMES.values():
            hist[key] = [{"date": d, "val": 1} for d in self.days[-5:-1]]
        fetch.return_value = {"pc_equity": 1.5}
        first = daily.daily_metrics(hist, self.days, None, {}, now=self.now)
        fetch.assert_called_once_with(self.day)
        fetch.reset_mock()
        second = daily.daily_metrics(hist, self.days, None, {}, cached=first, now=self.now + timedelta(minutes=49))
        self.assertEqual(second["pc_equity_5dma"], 1.1)
        self.assertEqual(second["pc_last_checked_utc"], first["pc_last_checked_utc"])
        self.assertNotIn("pc_total_5dma", second)
        fetch.assert_not_called()
        fetch.return_value = {"pc_total": .5, "pc_index": .25}
        last = daily.daily_metrics(hist, self.days, None, {}, cached=second, now=self.now + timedelta(minutes=50))
        fetch.assert_called_once_with(self.day)
        self.assertEqual(last["pc_total_5dma"], .9)
        self.assertEqual(last["pc_index_5dma"], .85)
        self.assertEqual(len(hist["pc_equity"]), 4)


class TransportTests(unittest.TestCase):
    @patch("daily_data._CBOE_SESSION", None)
    @patch("daily_data.requests.Session")
    def test_cboe_reuses_one_lazy_session(self, session):
        session.assert_not_called()
        daily.get_cboe(update.SPX_URL)
        daily.get_cboe(daily.CBOE_DAILY)
        session.assert_called_once_with()
        self.assertEqual(session.return_value.get.call_count, 2)

    @patch("daily_data.sleep")
    @patch("daily_data.requests.get")
    def test_cboe_backoff_limit_and_non_retryable_codes(self, get, sleep):
        def response(status, retry=None):
            item = daily.requests.Response()
            item.status_code = status
            if retry:
                item.headers["Retry-After"] = retry
            return item

        get.side_effect = [daily.requests.Timeout(), response(200), response(429, "3"), response(200)]
        self.assertEqual(daily.get_cboe(update.SPX_URL).status_code, 200)
        self.assertEqual(daily.get_cboe(update.SPX_URL).status_code, 200)
        self.assertEqual(sleep.call_args_list, [call(1), call(3)])
        for status in (502, 503, 504):
            get.reset_mock()
            get.side_effect = [response(status), response(status)]
            with self.assertRaises(daily.requests.HTTPError):
                daily.get_cboe(update.SPX_URL)
            self.assertEqual(get.call_count, 2)
        for status in (401, 403, 404, 500, 429):
            get.reset_mock()
            get.side_effect = [response(status, "45")]
            with self.assertRaises(daily.requests.HTTPError):
                daily.get_cboe(update.SPX_URL)
            get.assert_called_once()

    @patch.object(update.yf, "set_tz_cache_location", create=True)
    @patch.object(update.yf, "download")
    def test_missing_and_all_nan_tickers_retried_once_in_one_thread(self, download, location):
        days, _ = session("2026-12-22T23:00+00:00")
        index = pd.to_datetime(days[-60:])
        raw = pd.DataFrame({(t, "Close"): list(range(10, 70)) for t in update.ALL_TICKERS if t != "LLY"},
                           index=index)
        raw[("AAPL", "Close")] = float("nan")
        retry = pd.DataFrame({(t, "Close"): list(range(20, 80)) for t in ("AAPL", "LLY")}, index=index)
        download.side_effect = [raw, retry]
        quotes, metrics, _ = update.download_quotes(days, days[-1])
        location.assert_called_once()
        self.assertEqual(Path(location.call_args.args[0]).parent, Path(tempfile.gettempdir()))
        self.assertIn(str(os.getpid()), location.call_args.args[0])
        self.assertFalse(download.call_args_list[0].kwargs["threads"])
        self.assertEqual(download.call_count, 2)
        self.assertEqual(download.call_args.args[0], ["AAPL", "LLY"])
        self.assertFalse(download.call_args.kwargs["threads"])
        self.assertEqual(len(quotes), 33)
        self.assertEqual(quotes["LLY"]["price"], 79)
        self.assertEqual(quotes["AAPL"]["price"], 79)
        self.assertEqual(metrics["tech_below_ma20"], 0)


if __name__ == "__main__":
    unittest.main()
