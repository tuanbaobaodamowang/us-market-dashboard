import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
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


if __name__ == "__main__":
    unittest.main()
