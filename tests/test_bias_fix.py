import unittest

import pandas as pd

from src.bias_fix import TAG, apply, max_correction


def log_rows(n, err, run="evening", model="MOS v2.1 (pruned) (6 weather models)", horizon=1, start="2026-11-01"):
    days = pd.date_range(start, periods=n)
    flog = pd.DataFrame({"issued": [str((d - pd.Timedelta(days=horizon)).date()) for d in days],
                         "target": [str(d.date()) for d in days], "horizon": horizon, "source": model,
                         "max": 20.0 + err, "min": 5.0, "run": run})
    obs = pd.DataFrame({"date": [str(d.date()) for d in days], "max": 20.0, "min": 5.0})
    return flog, obs


class BiasFixTest(unittest.TestCase):
    def test_correction_is_minus_mean_error(self):
        f, o = log_rows(20, 1.0)
        c, n = max_correction(f, o, "evening", "2026-11-21")
        self.assertEqual((c, n), (-1.0, 14))

    def test_needs_seven_days(self):
        f, o = log_rows(6, 1.0)
        self.assertEqual(max_correction(f, o, "evening", "2026-11-30")[0], 0.0)

    def test_cap(self):
        f, o = log_rows(20, 4.0)
        self.assertEqual(max_correction(f, o, "evening", "2026-11-21")[0], -1.5)

    def test_no_look_ahead(self):
        f, o = log_rows(20, 1.0)
        # issued on 10 Nov: only targets up to 9 Nov count (9 days)
        self.assertEqual(max_correction(f, o, "evening", "2026-11-10")[1], 9)

    def test_runs_and_models_are_separate(self):
        f, o = log_rows(20, 1.0, run="morning")
        self.assertEqual(max_correction(f, o, "evening", "2026-11-21")[0], 0.0)
        self.assertEqual(max_correction(f, o, "morning", "2026-11-21", "Champion v2 / Rain v1", 1)[0], 0.0)

    def test_uses_raw_error_when_fixed_before(self):
        f, o = log_rows(20, 0.0)
        f["max_raw"] = 21.0          # already corrected by -1 when shown
        self.assertEqual(max_correction(f, o, "evening", "2026-11-21")[0], -1.0)

    def test_apply_shifts_high_range_and_outfit(self):
        f, o = log_rows(20, 1.2)
        fc = {"issued_for": "2026-11-21", "days": [
            {"date": "2026-11-22", "horizon": 1, "model": "MOS v2.1 (pruned) (6 weather models)", "max_temp_c": 20.5,
             "min_temp_c": 5.0, "max_range_c": [19.0, 22.0], "outfit": "Warm (20–25°C)", "layer": False},
            {"date": "2026-11-23", "horizon": 2, "model": "Champion v2 / Rain v1", "max_temp_c": 20.0, "min_temp_c": 5.0,
             "outfit": "Warm (20–25°C)", "layer": False}]}
        apply(fc, "evening", f, o)
        d = fc["days"][0]
        self.assertEqual((d["max_temp_c"], d["max_raw_c"], d["bias_fix_c"]), (19.3, 20.5, -1.2))
        self.assertEqual(d["max_range_c"], [17.8, 20.8])
        self.assertTrue(d["model"].endswith(TAG))
        self.assertTrue(d["outfit"].startswith("Mild"))
        self.assertNotIn("bias_fix_c", fc["days"][1])   # no Champion day-2 history in this log
        apply(fc, "evening", f, o)                       # second pass changes nothing
        self.assertEqual(fc["days"][0]["max_temp_c"], 19.3)


if __name__ == "__main__":
    unittest.main()
