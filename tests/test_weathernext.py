import unittest
from unittest import mock

import pandas as pd

from src import weathernext as wn
from src.verify import WN3_SOURCE


def fake_fetch(init, h0, h1):
    """A day that peaks at 18 °C at 09 UTC and bottoms at 4 °C at 00 UTC."""
    rows = []
    for h in range(h0, h1 + 1):
        t = init + pd.Timedelta(hours=h)
        hour = t.hour
        temp = 4 + 14 * max(0.0, 1 - abs(hour - 9) / 9) if 0 <= hour <= 18 else 4 + (24 - hour) * 0.3
        rows.append({"valid": t, "mean": temp, "p10": temp - 1, "p90": temp + 1})
    return pd.DataFrame(rows)


class WeatherNextTest(unittest.TestCase):
    def test_windows_match_synop(self):
        a0, a1, b0, b1 = wn.windows("2026-12-10")
        self.assertEqual(str(a0), "2026-12-10 00:00:00+00:00")
        self.assertEqual(str(a1), "2026-12-10 12:00:00+00:00")
        self.assertEqual(str(b0), "2026-12-09 15:00:00+00:00")
        self.assertEqual(str(b1), "2026-12-10 03:00:00+00:00")

    def test_init_times(self):
        self.assertEqual(str(wn.init_time("2026-12-09", "evening")), "2026-12-09 00:00:00+00:00")
        self.assertEqual(str(wn.init_time("2026-12-09", "morning")), "2026-12-09 12:00:00+00:00")

    def test_daily_from_hourly(self):
        d = wn.forecast_for(fake_fetch, "2026-12-09", "2026-12-10", "evening")
        self.assertEqual(d["max"], 18.0)
        self.assertEqual(d["min"], 4.0)
        self.assertEqual((d["max_lo"], d["max_hi"]), (17.0, 19.0))

    def test_thin_window_gives_none(self):
        h = fake_fetch(pd.Timestamp("2026-12-10", tz="UTC"), 0, 5)
        self.assertIsNone(wn.daily_from_hourly(h, "2026-12-10"))

    def test_wanted_skips_today_and_logged_days(self):
        f = pd.DataFrame({"issued": ["2026-12-08", "2026-12-09", "2026-12-09", "2026-12-08"],
                          "target": ["2026-12-09", "2026-12-10", "2026-12-10", "2026-12-09"],
                          "horizon": [1, 1, 1, 1], "run": ["evening"] * 4,
                          "source": ["MOS v2.1", "MOS v2.1", "Open-Meteo raw (reference)", WN3_SOURCE]})
        w = wn.wanted(f, today="2026-12-11")
        self.assertEqual(w[["issued", "target"]].values.tolist(), [["2026-12-09", "2026-12-10"]])
        self.assertTrue(wn.wanted(f, today="2026-12-10").empty)   # 10 Dec hasn't passed yet

    def test_log_appends_rows(self):
        f = pd.DataFrame({"issued": ["2026-12-09", "2026-12-09"], "target": ["2026-12-10", "2026-12-10"],
                          "horizon": [1, 1], "source": ["MOS v2.1", "MOS v2.1"], "max": [18.0, 18.2], "min": [4.0, 4.1],
                          "max_lo": [None, None], "max_hi": [None, None], "rain_prob": [0.1, 0.1], "umbrella": [False, False],
                          "live": [True, True], "run": ["evening", "morning"]})
        saved = {}
        with mock.patch.object(pd, "read_csv", return_value=f), \
             mock.patch.object(pd.DataFrame, "to_csv", lambda self, *a, **k: saved.setdefault("df", self)):
            n = wn.log(fetch=fake_fetch, today="2026-12-12")
        self.assertEqual(n, 2)
        rows = saved["df"][saved["df"].source == WN3_SOURCE]
        self.assertEqual(sorted(rows.run), ["evening", "morning"])
        self.assertTrue((rows["max"] == 18.0).all())


if __name__ == "__main__":
    unittest.main()
