"""Rolling bias fix for the forecast highs.

MOS learned from two years of history that the weather models run cold in Kathmandu
and warms them up. In some months that habit overshoots: in Oct-Dec 2026 K Laune's
next-day high ran about 1 °C warm, and the station-only model's day 2-3 highs about
1.3-1.5 °C warm. This subtracts the average error of the last 14 verified forecasts
of the same model, lead day and run (morning or evening) from the new high.

Only errors that were known when the forecast was issued are used (target day
before the issue day), so this is exactly what the live forecast could have done.
Backtest on the verification log (13 Oct - 19 Dec 2026, ~55 days per run):
next-day high error 1.07 -> 0.78 °C (evening), 1.04 -> 0.74 °C (morning),
last 30 days 1.16 -> 0.48-0.52 °C; day 2-3 highs 1.50-1.69 -> 1.20-1.28 °C. The correction is capped at +/-1.5 °C and
needs at least 7 verified days, so a season change can't swing it far.

The low is left alone: its error is small (about 0.7 °C) and its bias near zero.

    python -m src.bias_fix            # show the correction each run would get today
"""
import numpy as np
import pandas as pd

from src.mos_features import band, outfit, outfit_text

WINDOW = 14       # verified days averaged
MIN_DAYS = 7      # fewer than this: no correction
CAP = 1.5         # °C, either way
TAG = " + bias fix"


def family(model: str) -> str:
    """'MOS v2.1 (pruned) (6 weather models) + bias fix' -> 'MOS'; 'Champion v2 / Rain v1' -> 'Champion'."""
    return str(model).split(" ")[0]


def max_correction(flog: pd.DataFrame, obs: pd.DataFrame, run: str, issued: str, model: str = "MOS", horizon: int = 1,
                   window: int = WINDOW, min_days: int = MIN_DAYS, cap: float = CAP) -> tuple[float, int]:
    """Correction (°C) to ADD to a new high from `model` at `horizon`, and how many days it rests on.

    Uses the uncorrected error: a row that already had a fix applied has `max_raw`.
    """
    f = flog.copy()
    if "run" not in f:
        f["run"] = "evening"
    f["run"] = f["run"].fillna("evening")
    f = f[(f.source.map(family) == family(model)) & (f.horizon == horizon) & (f.run == run)]
    o = obs.rename(columns={"date": "target", "max": "obs_max"})[["target", "obs_max"]].dropna()
    m = f.merge(o, on="target")
    m = m[m.target < issued].sort_values("target").drop_duplicates("target", keep="last").tail(window)
    if len(m) < min_days:
        return 0.0, len(m)
    raw = m["max_raw"].fillna(m["max"]) if "max_raw" in m else m["max"]
    err = float((raw - m.obs_max).mean())
    return round(float(np.clip(-err, -cap, cap)), 2), len(m)


def apply(fc: dict, run: str, flog: pd.DataFrame | None, obs: pd.DataFrame | None,
          layer_scale: float = 0.3) -> dict:
    """Shift each day's high (and its range) by its rolling correction, in place.
    Adds `max_raw_c`, `bias_fix_c` and `bias_fix_days` to every day it changes."""
    if flog is None or obs is None or flog.empty or obs.empty:
        return fc
    for d in fc["days"]:
        if TAG in str(d.get("model", "")) or family(d.get("model", "")) not in ("MOS", "Champion"):
            continue
        corr, n = max_correction(flog, obs, run, fc["issued_for"], d["model"], d["horizon"])
        if corr == 0.0:
            continue
        d["max_raw_c"] = d["max_temp_c"]
        d["bias_fix_c"], d["bias_fix_days"] = corr, n
        d["max_temp_c"] = round(d["max_temp_c"] + corr, 1)
        if d.get("max_range_c"):
            lo, hi = d["max_range_c"]
            d["max_range_c"] = [round(lo + corr, 1), round(hi + corr, 1)]
            m, lo_b, hi_b, layer = outfit(*[np.array([v]) for v in (d["max_range_c"][0], d["max_temp_c"], d["max_range_c"][1])],
                                          scale=layer_scale)
            d["outfit"], d["layer"] = outfit_text(int(lo_b[0]), int(hi_b[0]), int(m[0]), bool(layer[0])), bool(layer[0])
        else:
            from src.mos_features import BAND_NAMES
            d["outfit"], d["layer"] = BAND_NAMES[int(band(np.array([d["max_temp_c"]]))[0])], False
        d["model"] += TAG
    return fc


def main():
    from datetime import datetime, timedelta, timezone

    from src.verify import FLOG, OBS
    today = datetime.now(timezone(timedelta(hours=5, minutes=45))).date()
    f, o = pd.read_csv(FLOG), pd.read_csv(OBS)
    for run, issued in [("morning", today - timedelta(days=1)), ("evening", today)]:
        for model, h in [("MOS", 1), ("Champion", 2), ("Champion", 3)]:
            c, n = max_correction(f, o, run, str(issued), model, h)
            print(f"{run:8s} run, {model:8s} day {h}: {c:+.2f} °C to the high ({n} verified days)")


if __name__ == "__main__":
    main()
