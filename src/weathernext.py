"""Google's WeatherNext 3 next to K Laune: log it, compare, then decide whether MOS should use it.

WeatherNext 3 (Google DeepMind / Google Research, Sept 2026) has a "station head"
trained on weather-station reports (airport METARs included) that forecasts 2 m
temperature on a 0.05° grid, hourly, up to 15 days ahead. It is the strongest
outside forecast K Laune can be measured against, and a likely new MOS input.

Step 1 (this file): log WeatherNext 3's forecast for the same days and lead times as
K Laune's own, as a third source in data/verification/forecast_log.csv. `verify
report` and the app's track record then compare all three.
Step 2: `backtest` pulls its past forecasts (kept from 2024) against the station
record. If it clearly beats MOS v2.1 (Max 1.09 / Min 0.81 °C out of sample),
retrain MOS with it as an extra input.

Fair comparison
  * evening run (issued ~12:30 Nepal time on day X)  -> WeatherNext 3 started 00 UTC day X
  * morning run (issued ~02:00-04:00 on day X, "as of" X-1) -> started 12 UTC day X-1
  * daily high of D = hourly max 00-12 UTC on D, daily low of D = hourly min
    15 UTC D-1 to 03 UTC D, the same windows as the station's SYNOP reports.

Licence: Google publishes forecasts for times at least an hour in the past under
CC BY 4.0; live and future times fall under its experimental real-time terms. So the
log only adds a day after that day has passed, and nothing from WeatherNext 3 is
shown in the app as a forecast. The repo is public: keep it that way.

Setup (once; see SETUP.md, "WeatherNext 3"):
  1. Google Cloud project registered for Earth Engine (noncommercial is free).
  2. A service account in it, and its email sent in Google's WeatherNext Data Request Form.
  3. GitHub repo secrets: WEATHERNEXT_SA_KEY (the service account's JSON key) and
     WEATHERNEXT_PROJECT (the project id). Without them the Action skips this step.

    python -m src.weathernext check                       # can we reach the data?
    python -m src.weathernext log --dry-run               # what would be logged
    python -m src.weathernext log                         # add missing days (last 10)
    python -m src.weathernext backtest --start 2024-01-01 # past skill vs the station record
"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src.verify import FLOG, OBS, ROOT, WN3_SOURCE

ASSET = "projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p05deg"
BANDS = {"mean": "station_head_temperature_2m_mean",
         "p10": "station_head_temperature_2m_p10",
         "p90": "station_head_temperature_2m_p90"}
INIT_HOUR = {"evening": 0, "morning": 12}   # UTC hour on the issue day
NPT = timezone(timedelta(hours=5, minutes=45))
BACKTEST_CSV = ROOT / "data" / "weathernext_backtest.csv"
MIN_HOURS = 10   # of the 13 hours in each window


# ------------------------------------------------------------------ pure helpers
def init_time(issued: str, run: str) -> pd.Timestamp:
    return pd.Timestamp(issued, tz="UTC") + pd.Timedelta(hours=INIT_HOUR[run])


def windows(target: str) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """(max start, max end, min start, min end) in UTC, ends included."""
    d = pd.Timestamp(target, tz="UTC")
    return d, d + pd.Timedelta(hours=12), d - pd.Timedelta(hours=9), d + pd.Timedelta(hours=3)


def daily_from_hourly(hourly: pd.DataFrame, target: str) -> dict | None:
    """hourly: columns valid (UTC timestamp), mean, p10, p90 in °C.
    Returns the day's high/low (and a 10-90% range for the high), or None if a window is too thin."""
    if hourly is None or hourly.empty:
        return None
    h = hourly.set_index("valid").sort_index()
    a0, a1, b0, b1 = windows(target)
    hi, lo = h.loc[a0:a1], h.loc[b0:b1]
    if hi["mean"].notna().sum() < MIN_HOURS or lo["mean"].notna().sum() < MIN_HOURS:
        return None
    return {"max": round(float(hi["mean"].max()), 1), "min": round(float(lo["mean"].min()), 1),
            "max_lo": round(float(hi["p10"].max()), 1) if "p10" in hi and hi["p10"].notna().any() else None,
            "max_hi": round(float(hi["p90"].max()), 1) if "p90" in hi and hi["p90"].notna().any() else None}


def wanted(flog: pd.DataFrame, today: str, days: int = 10) -> pd.DataFrame:
    """(issued, target, horizon, run) that K Laune forecast, whose day has fully passed
    (so the data is CC BY), from the last `days` days, and that have no WeatherNext row yet."""
    f = flog.copy()
    if "run" not in f:
        f["run"] = "evening"
    f["run"] = f["run"].fillna("evening")
    first = str((pd.Timestamp(today) - pd.Timedelta(days=days)).date())
    ours = f[~f.source.astype(str).str.contains("reference") & ~f.source.astype(str).str.startswith("WeatherNext")]
    ours = ours[(ours.target < today) & (ours.target >= first)][["issued", "target", "horizon", "run"]].drop_duplicates()
    have = f[f.source == WN3_SOURCE][["issued", "target", "run"]]
    m = ours.merge(have.assign(_have=1), on=["issued", "target", "run"], how="left")
    return m[m._have.isna()].drop(columns="_have").sort_values(["target", "run", "horizon"]).reset_index(drop=True)


def append_rows(rows: list[dict]) -> None:
    if not rows:
        return
    f = pd.read_csv(FLOG)
    new = pd.DataFrame(rows)
    for c in f.columns:
        if c not in new:
            new[c] = None
    out = pd.concat([f, new[f.columns]]).drop_duplicates(["issued", "target", "source", "run"], keep="last")
    out.sort_values(["target", "source", "horizon"]).to_csv(FLOG, index=False)


# ------------------------------------------------------------------ Earth Engine access
def connect():
    """Sign in to Earth Engine: service account from the environment (GitHub Action),
    else the credentials saved by `earthengine authenticate` on a laptop."""
    try:
        import ee  # only this step needs it
    except ImportError:
        raise SystemExit("WeatherNext 3 needs the Earth Engine client: pip install earthengine-api")
    project = os.environ.get("WEATHERNEXT_PROJECT")
    key = os.environ.get("WEATHERNEXT_SA_KEY")
    if key:
        email = json.loads(key)["client_email"]
        ee.Initialize(ee.ServiceAccountCredentials(email, key_data=key), project=project)
    else:
        ee.Initialize(project=project)
    return ee


def make_fetcher():
    """Returns fetch(init, first_hour, last_hour) -> hourly DataFrame (valid, mean, p10, p90 in °C)."""
    ee = connect()
    from src.live_input import KTM_AIRPORT
    point = ee.Geometry.Point([KTM_AIRPORT["longitude"], KTM_AIRPORT["latitude"]])

    def fetch(init: pd.Timestamp, h0: int, h1: int) -> pd.DataFrame:
        start = init.strftime("%Y-%m-%dT%H:%M:%SZ")
        stop = (init + pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        coll = (ee.ImageCollection(ASSET).filterDate(start, stop)
                .filter(ee.Filter.rangeContains("forecast_hour", h0, h1)).select(list(BANDS.values())))

        def to_feature(img):
            vals = img.reduceRegion(ee.Reducer.first(), point, 5566)
            return ee.Feature(None, vals).set("forecast_hour", img.get("forecast_hour"))

        feats = coll.map(to_feature).getInfo().get("features", [])
        rows = []
        for ft in feats:
            p = ft["properties"]
            row = {"valid": init + pd.Timedelta(hours=int(p["forecast_hour"]))}
            for k, band in BANDS.items():
                row[k] = None if p.get(band) is None else float(p[band]) - 273.15
            rows.append(row)
        return pd.DataFrame(rows, columns=["valid", *BANDS])

    return fetch


def forecast_for(fetch, issued: str, target: str, run: str) -> dict | None:
    init = init_time(issued, run)
    a0, a1, b0, b1 = windows(target)
    h0 = int((b0 - init) / pd.Timedelta(hours=1))
    h1 = int((a1 - init) / pd.Timedelta(hours=1))
    if h0 < 1:   # the low's window starts before this run: use what the run covers
        h0 = 1
    return daily_from_hourly(fetch(init, h0, h1), target)


# ------------------------------------------------------------------ commands
def log(days: int = 10, dry_run: bool = False, fetch=None, today: str | None = None) -> int:
    today = today or str(datetime.now(NPT).date())
    todo = wanted(pd.read_csv(FLOG), today, days)
    if todo.empty:
        print("WeatherNext 3: nothing new to log.")
        return 0
    fetch = fetch or make_fetcher()
    rows, cache = [], {}
    for _, r in todo.iterrows():
        key = (r.issued, r.target, r.run)
        if key not in cache:
            try:
                cache[key] = forecast_for(fetch, r.issued, r.target, r.run)
            except Exception as e:  # noqa: BLE001 — one missing run must not stop the rest
                print(f"  ({r.target} {r.run} run: {e})")
                cache[key] = None
        d = cache[key]
        if d is None:
            continue
        rows.append({"issued": r.issued, "target": r.target, "horizon": int(r.horizon), "source": WN3_SOURCE,
                     "max": d["max"], "min": d["min"], "max_lo": d["max_lo"], "max_hi": d["max_hi"],
                     "rain_prob": None, "umbrella": None, "live": False, "run": r.run})
    for row in rows:
        print(f"  {row['target']} ({row['run']} run, day {row['horizon']}): high {row['max']}, low {row['min']} °C")
    if dry_run:
        print(f"Dry run: {len(rows)} WeatherNext 3 rows not saved.")
    else:
        append_rows(rows)
        print(f"Logged {len(rows)} WeatherNext 3 rows to data/verification/{FLOG.name}")
    return len(rows)


def station_record() -> pd.DataFrame:
    """Daily observed max/min: DHM record, NOAA GSOD extension if present, then the bot's SYNOP log."""
    from src.features import load_station_csv
    try:
        from src.train_mos import load_obs
        rec = load_obs(verbose=False)[["Max_Temp_C", "Min_Temp_C"]]
    except Exception:  # noqa: BLE001 — no GSOD file: DHM record only
        rec = load_station_csv(ROOT / "data" / "df_analysis.csv")[["Max_Temp_C", "Min_Temp_C"]]
    obs = pd.read_csv(OBS)
    obs = obs.assign(date=pd.to_datetime(obs["date"])).set_index("date")[["max", "min"]]
    obs.columns = ["Max_Temp_C", "Min_Temp_C"]
    rec = pd.concat([rec[~rec.index.isin(obs.index)], obs]).sort_index()
    return rec


def backtest(start: str, end: str | None = None, fetch=None) -> pd.DataFrame:
    """Evening-run equivalent (started 00 UTC the day before) for each day with an observation."""
    end = end or str((datetime.now(NPT) - timedelta(days=2)).date())
    rec = station_record().loc[start:end].dropna(how="all")
    done = pd.read_csv(BACKTEST_CSV) if BACKTEST_CSV.exists() else pd.DataFrame(columns=["target", "max", "min"])
    fetch = fetch or make_fetcher()
    rows = done.to_dict("records")
    have = set(done["target"].astype(str))
    for i, day in enumerate(rec.index):
        target = str(day.date())
        if target in have:
            continue
        issued = str((day - pd.Timedelta(days=1)).date())
        try:
            d = forecast_for(fetch, issued, target, "evening")
        except Exception as e:  # noqa: BLE001
            print(f"  ({target}: {e})")
            d = None
        if d:
            rows.append({"target": target, "max": d["max"], "min": d["min"]})
        if i % 30 == 29:  # save as we go: a long pull can be resumed
            pd.DataFrame(rows).to_csv(BACKTEST_CSV, index=False)
    res = pd.DataFrame(rows)
    res.to_csv(BACKTEST_CSV, index=False)
    m = res.assign(target=pd.to_datetime(res["target"])).set_index("target").join(rec, how="inner")
    e_max, e_min = m["max"] - m.Max_Temp_C, m["min"] - m.Min_Temp_C
    print(f"WeatherNext 3, next-day forecast vs station, {m.index.min().date()} → {m.index.max().date()} ({len(m)} days)")
    print(f"  High: MAE {e_max.abs().mean():.2f} °C, bias {e_max.mean():+.2f}")
    print(f"  Low:  MAE {e_min.abs().mean():.2f} °C, bias {e_min.mean():+.2f}")
    print("  MOS v2.1 out of sample: High 1.09, Low 0.81 °C. If WeatherNext 3 is close to or better than this,")
    print("  add it as a MOS input (src/train_mos_v2.py) and retrain.")
    by_month = m.groupby(m.index.to_period("M")).apply(lambda g: pd.Series({
        "days": len(g), "high_mae": (g["max"] - g.Max_Temp_C).abs().mean(), "low_mae": (g["min"] - g.Min_Temp_C).abs().mean()}))
    print(by_month.round(2).to_string())
    return m


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lg = sub.add_parser("log", help="add WeatherNext 3 rows for days that have passed")
    lg.add_argument("--days", type=int, default=10)
    lg.add_argument("--dry-run", action="store_true")
    bt = sub.add_parser("backtest", help="past next-day skill against the station record")
    bt.add_argument("--start", default="2024-01-01")
    bt.add_argument("--end")
    sub.add_parser("check", help="test access to the WeatherNext 3 data")
    args = ap.parse_args()
    if args.cmd == "log" and os.environ.get("GITHUB_ACTIONS") and not os.environ.get("WEATHERNEXT_SA_KEY"):
        print("WeatherNext 3 not set up (no WEATHERNEXT_SA_KEY secret); skipping.")
        return
    if args.cmd == "log":
        log(args.days, args.dry_run)
    elif args.cmd == "backtest":
        backtest(args.start, args.end)
    else:
        fetch = make_fetcher()
        init = pd.Timestamp(datetime.now(timezone.utc).date() - timedelta(days=3), tz="UTC")
        h = fetch(init, 1, 24)
        if h.empty:
            raise SystemExit(f"Signed in, but no WeatherNext 3 data came back for the run started {init}.")
        print(f"OK: {len(h)} hourly values for the run started {init:%Y-%m-%d %H:%M} UTC, "
              f"{h['mean'].min():.1f} to {h['mean'].max():.1f} °C at the airport.")


if __name__ == "__main__":
    main()
