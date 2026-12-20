"""Verification log: how good are K Laune's forecasts in real life?

Every time `export_forecast` runs, it appends the 3-day forecast (plus a raw
Open-Meteo forecast as a "typical weather app" reference) to
data/verification/forecast_log.csv. Once Google's WeatherNext 3 is set up,
`python -m src.weathernext log` adds its forecasts for the same days as a third
source (see src/weathernext.py).

You add what actually happened (MFD/DHM daily bulletin, your own notes):
    python -m src.verify add 2026-10-13 --min 14.5            # same morning's MFD bulletin
    python -m src.verify add 2026-10-13 --max 27.6 --rain 0   # next morning's bulletin

Then see the scorecard:
    python -m src.verify report
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
VDIR = ROOT / "data" / "verification"
FLOG = VDIR / "forecast_log.csv"
OBS = VDIR / "observations.csv"
WET_MM = 1.0
BAND_EDGES = [10, 15, 20, 25, 30]


# ------------------------------------------------------------------ logging
def fetch_reference(days: int = 4) -> pd.DataFrame | None:
    """Raw Open-Meteo forecast for the airport: what a typical weather app shows."""
    from src.live_input import FORECAST_URL, HTTP, KTM_AIRPORT, TZ
    try:
        r = HTTP.get(FORECAST_URL, timeout=30, params={**KTM_AIRPORT, "timezone": TZ, "forecast_days": days,
                         "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max"})
        r.raise_for_status()
        d = r.json()["daily"]
        return pd.DataFrame({"date": d["time"], "max": d["temperature_2m_max"], "min": d["temperature_2m_min"],
                             "rain_prob": [None if p is None else p / 100 for p in d["precipitation_probability_max"]]})
    except Exception as e:  # noqa: BLE001
        print(f"  (reference forecast unavailable: {e})")
        return None


def log_forecast(fc: dict, reference: pd.DataFrame | None = None, live: bool = True, run: str = "evening"):
    """Append one row per forecast day (and per reference day) to the log."""
    VDIR.mkdir(parents=True, exist_ok=True)
    issued = fc["issued_for"]
    rows = []
    for d in fc["days"]:
        rows.append({"issued": issued, "target": d["date"], "horizon": d["horizon"], "source": d["model"],
                     "max": d["max_temp_c"], "min": d["min_temp_c"], "max_raw": d.get("max_raw_c"),
                     "max_lo": (d.get("max_range_c") or [None, None])[0], "max_hi": (d.get("max_range_c") or [None, None])[1],
                     "rain_prob": d["rain_prob"], "umbrella": d["umbrella"], "live": live, "run": run})
    if reference is not None:
        for _, r in reference.iterrows():
            h = (pd.Timestamp(r["date"]) - pd.Timestamp(issued)).days
            if 1 <= h <= 3:
                rows.append({"issued": issued, "target": r["date"], "horizon": h, "source": "Open-Meteo raw (reference)",
                             "max": r["max"], "min": r["min"], "max_lo": None, "max_hi": None,
                             "rain_prob": r["rain_prob"], "umbrella": None if pd.isna(r["rain_prob"]) else bool(r["rain_prob"] >= 0.4),
                             "live": live, "run": run})
    new = pd.DataFrame(rows)
    if FLOG.exists():
        old = pd.read_csv(FLOG)
        if "run" not in old:
            old["run"] = "evening"
        old["run"] = old["run"].fillna("evening")
        # one forecast per (issued, target, source, run): the latest run wins
        new = pd.concat([old, new]).drop_duplicates(["issued", "target", "source", "run"], keep="last")
    new.sort_values(["target", "source", "horizon"]).to_csv(FLOG, index=False)
    print(f"Logged {len(rows)} forecast rows to data/verification/{FLOG.name}")


# ------------------------------------------------------------------ observations
def add_observation(day: str, tmax: float | None, tmin: float | None, rain_mm: float | None, note: str = ""):
    """Record what happened on `day`. Values can be added in separate steps (MFD gives
    the low in the same morning's bulletin, the high and rain the next morning);
    anything left out keeps its earlier value."""
    VDIR.mkdir(parents=True, exist_ok=True)
    day = pd.Timestamp(day).strftime("%Y-%m-%d")
    obs = pd.read_csv(OBS) if OBS.exists() else pd.DataFrame(columns=["date", "max", "min", "rain_mm", "note"])
    old = obs[obs["date"] == day]
    row = old.iloc[0].to_dict() if len(old) else {"date": day, "max": None, "min": None, "rain_mm": None, "note": ""}
    for k, v in [("max", tmax), ("min", tmin), ("rain_mm", rain_mm)]:
        if v is not None:
            row[k] = v
    if note:
        prev = row.get("note")
        parts = [] if (pd.isna(prev) or not prev) else str(prev).split("; ")
        if note not in parts:  # the bot saves fields in separate runs; don't repeat its note
            parts.append(note)
        row["note"] = "; ".join(parts)
    obs = pd.concat([obs[obs["date"] != day], pd.DataFrame([row])]).sort_values("date")
    obs.to_csv(OBS, index=False)
    show = lambda v, u="": "–" if v is None or pd.isna(v) else f"{v}{u}"
    print(f"Saved observation for {day}: max {show(row['max'])}, min {show(row['min'])}, rain {show(row['rain_mm'], ' mm')}")


# ------------------------------------------------------------------ scorecard
WN3_SOURCE = "WeatherNext 3 (Google, station head)"


def source_group(source: pd.Series) -> np.ndarray:
    s = source.astype(str)
    return np.where(s.str.contains("reference"), "Typical app",
           np.where(s.str.startswith("WeatherNext"), "Google WeatherNext 3", "K Laune"))


def track_record(days: int = 14, today: str | None = None) -> dict | None:
    """Recent hits and misses for the app: what K Laune said the evening before
    (the morning run if the evening one is missing) versus what the station saw.
    Includes Google's WeatherNext 3 for the same days once it is being logged."""
    if not FLOG.exists() or not OBS.exists():
        return None
    f, o = pd.read_csv(FLOG), pd.read_csv(OBS)
    if "run" not in f:
        f["run"] = "evening"
    f["run"] = f["run"].fillna("evening")
    f["group"] = source_group(f.source)
    # "said the day before": evening run, horizon 1; morning run (issued as of yesterday), horizon 1
    f = f[f.horizon == 1].copy()
    f["pref"] = (f.run == "evening").astype(int)
    o = o.rename(columns={"date": "target", "max": "obs_max", "min": "obs_min"}).dropna(subset=["obs_max", "obs_min"], how="all")
    if today:
        o = o[o.target < today]
    o = o.sort_values("target").tail(days)
    out = {"days": [], "n": 0}
    for grp, key in [("K Laune", "k"), ("Google WeatherNext 3", "wn3"), ("Typical app", "app")]:
        g = f[f.group == grp].sort_values("pref").drop_duplicates("target", keep="last").merge(o, on="target")
        if g.empty:
            continue
        hi_err = (g["max"] - g.obs_max).abs()
        lo_err = (g["min"] - g.obs_min).abs()
        out[key] = {"n": int(g.target.nunique()), "max_mae": round(float(hi_err.mean()), 1) if hi_err.notna().any() else None,
                    "min_mae": round(float(lo_err.mean()), 1) if lo_err.notna().any() else None,
                    "within2": int(((hi_err.fillna(0) <= 2) & (lo_err.fillna(0) <= 2)).sum())}
        if key == "k":
            out["n"] = out[key]["n"]
            for _, r in g.sort_values("target").iterrows():
                val = lambda v: None if pd.isna(v) else round(float(v), 1)
                out["days"].append({"date": r.target, "said_max": val(r["max"]), "said_min": val(r["min"]),
                                    "obs_max": val(r.obs_max), "obs_min": val(r.obs_min)})
    return out if out["n"] else None


def report():
    if not FLOG.exists() or not OBS.exists():
        raise SystemExit("Need both a forecast log and observations. Run export_forecast, then `verify add` for past days.")
    f = pd.read_csv(FLOG)
    if "run" not in f:
        f["run"] = "evening"
    f["run"] = f["run"].fillna("evening")
    # morning runs are issued "as of yesterday", so their day 1 is the same day
    f["lead"] = np.where((f["run"] == "morning") & (f["horizon"] == 1), "Today (morning run)",
                np.where(f["run"] == "morning", "Day " + (f["horizon"] - 1).astype(str) + " (morning run)",
                         "Day " + f["horizon"].astype(str)))
    o = pd.read_csv(OBS).rename(columns={"date": "target", "max": "obs_max", "min": "obs_min"})
    m = f.merge(o, on="target")
    if m.empty:
        raise SystemExit("No forecast days have observations yet.")
    m["group"] = source_group(m.source)
    m["k_laune"] = m.group == "K Laune"
    m["wet"] = np.where(m.rain_mm.isna(), np.nan, (m.rain_mm >= WET_MM).astype(float))
    band = lambda t: np.digitize(t, BAND_EDGES)

    print(f"Verified days: {m.target.nunique()} ({m.target.min()} → {m.target.max()})\n")
    rows = []
    for (h, k), g in m.groupby(["lead", "group"]):
        r = {"Horizon": h, "Source": k, "Days": len(g),
             "Max MAE": (g["max"] - g.obs_max).abs().mean(), "Max bias": (g["max"] - g.obs_max).mean(),
             "Min MAE": (g["min"] - g.obs_min).abs().mean(), "Min bias": (g["min"] - g.obs_min).mean(),
             "Band right": (lambda h: np.mean(band(h["max"]) == band(h.obs_max)) if len(h) else np.nan)(g.dropna(subset=["obs_max"]))}
        rng = g.dropna(subset=["max_lo", "max_hi", "obs_max"])
        r["Range hit"] = np.mean((rng.obs_max >= rng.max_lo) & (rng.obs_max <= rng.max_hi)) if len(rng) else np.nan
        w = g.dropna(subset=["wet", "umbrella"])
        if len(w):
            u = w.umbrella.astype(str).str.lower().isin(["true", "1"])
            wet = w.wet == 1
            r["Rain caught"] = (u & wet).sum() / wet.sum() if wet.sum() else np.nan
            r["False alarms"] = (u & ~wet).sum() / u.sum() if u.sum() else np.nan
        rows.append(r)
    res = pd.DataFrame(rows)
    fmt = res.copy()
    for c in ["Max MAE", "Min MAE"]:
        fmt[c] = res[c].map(lambda v: f"{v:.2f}" if pd.notna(v) else "–")
    for c in ["Max bias", "Min bias"]:
        fmt[c] = res[c].map(lambda v: f"{v:+.2f}" if pd.notna(v) else "–")
    for c in ["Band right", "Range hit", "Rain caught", "False alarms"]:
        if c in res:
            fmt[c] = res[c].map(lambda v: f"{v:.0%}" if pd.notna(v) else "–")
    print("Errors in °C (lower is better). Bias > 0 means the forecast ran warm.\n")
    print(fmt.to_string(index=False))

    d1 = res[res.Horizon == "Day 1"].set_index("Source")
    for other, name in [("Typical app", "a typical app"), ("Google WeatherNext 3", "Google's WeatherNext 3")]:
        if {"K Laune", other} <= set(d1.index) and d1.loc[["K Laune", other], "Max MAE"].notna().all():
            diff = d1.loc[other, "Max MAE"] - d1.loc["K Laune", "Max MAE"]
            print(f"\nTomorrow's high: K Laune is {abs(diff):.2f} °C {'more' if diff > 0 else 'less'} accurate than {name}"
                  f" ({int(d1.loc[other, 'Days'])} days).")
    n = m[m.k_laune & (m.horizon == 1)].target.nunique()
    if n < 14:
        print(f"Only {n} verified days for tomorrow's forecast so far. Treat these numbers as early signs; ~30 days gives a fair picture.")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252 and choke on → or °C
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="record what actually happened on a day")
    a.add_argument("date", help="YYYY-MM-DD")
    a.add_argument("--max", type=float, help="observed high, °C (MFD: next morning's bulletin)")
    a.add_argument("--min", type=float, help="observed low, °C (MFD: same morning's bulletin)")
    a.add_argument("--rain", type=float, help="observed rain, mm (0 if dry; leave out if unknown)")
    a.add_argument("--note", default="", help="e.g. 'MFD bulletin' or 'sunny, cool breeze'")
    sub.add_parser("report", help="print the accuracy scorecard")
    args = ap.parse_args()
    if args.cmd == "add":
        if pd.Timestamp(args.date).date() > date.today():
            raise SystemExit("That date is in the future: observations are for days that already happened.")
        if args.max is None and args.min is None and args.rain is None:
            raise SystemExit("Give at least one of --max, --min, --rain.")
        add_observation(args.date, args.max, args.min, args.rain, args.note)
    else:
        report()


if __name__ == "__main__":
    main()