"""Download archived day-ahead weather FORECASTS for the ISO-NE load zones.

Source: Open-Meteo Previous Runs API (NCEP GFS). ``<variable>_previous_day2``
is the value forecast by a model run issued at least 48 h before the valid
time, so it was available at every forecast origin t <= valid time - 24 h.
That makes it a strictly valid day-ahead weather input for t+1 .. t+24
(``--lead 1`` gives the shorter-lead, slightly optimistic variant).

Output: data/raw/isone/weather_forecasts_previous_day{lead}.csv with a ``ts``
column on the fixed UTC-05:00 clock used by the ISO-NE loader and one column
per zone variable, in degrees Fahrenheit like the SMD files.

Usage:  python scripts/fetch_weather_forecasts.py [--lead 2] [--start 2024-12-01] [--end 2025-12-31]

v6 additions
* ``--lead 0`` is the latest run (no ``_previous_dayN`` suffix): it isolates the
  station / source mismatch from forecast error in the weather-quality ladder.
* ``--coverage`` prints, per variable and lead, the first month with data, by
  sampling one week per quarter at one station. Run it first: the archive starts
  in January 2024 for most variables (GFS 2 m temperature from March 2021), which
  decides whether models can be TRAINED on forecasts for 2023 (PROTOCOL.md, D1).
* ``--system-weights-from <SMD workbooks>`` also writes a load-weighted
  system-level series (columns Dry_Bulb, Dew_Point) for the price experiments,
  weights = each zone's mean RT_Demand in those files.
* Lead is defined by Open-Meteo as "predicted N x 24 h before the valid time",
  not by issue time, and runs are published 4-6 h after initialisation. For a
  24-h horizon, lead 2 (run about 48 h before the valid hour, published about
  42 h before) is always available at the origin; lead 1 (published about 18 h
  before the valid hour) is not for the last ~6 hours of the horizon, so it is an
  optimistic sensitivity only. Lead 0 (latest run) is never available at the
  origin: it only measures the station/source mismatch. The Single Runs API,
  which could replay exact runs, archives GFS only from April 2026 (PROTOCOL.md, D2).
* Hours outside the archive are written as empty cells, never filled.

Requests are made one month at a time with retries, because year-long requests time out.

The station of each zone is the zone's main airport (listed below); check the
mapping against the observed SMD weather with ``analysis/weather_error.py``.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ZONE_STATIONS = {               # (latitude, longitude) of a representative airport
    "ME": (43.646, -70.309),    # Portland
    "NH": (43.195, -71.501),    # Concord
    "VT": (44.468, -73.150),    # Burlington
    "CT": (41.939, -72.683),    # Windsor Locks (Bradley)
    "RI": (41.724, -71.428),    # Providence (T.F. Green)
    "SEMA": (41.676, -70.958),  # New Bedford
    "WCMA": (42.267, -71.876),  # Worcester
    "NEMA": (42.364, -71.005),  # Boston (Logan)
}
VARIABLES = {"temperature_2m": "Dry_Bulb", "dew_point_2m": "Dew_Point"}
ENDPOINT = "https://previous-runs-api.open-meteo.com/v1/forecast"


def column_name(variable: str, lead: int) -> str:
    return variable if lead == 0 else f"{variable}_previous_day{lead}"


def empty_range(start: str, end: str, lead: int) -> pd.DataFrame:
    index = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h", name="time")
    return pd.DataFrame({column_name(v, lead): float("nan") for v in VARIABLES}, index=index)


def fetch(lat: float, lon: float, start: str, end: str, lead: int, model: str) -> pd.DataFrame:
    hourly = ",".join(column_name(v, lead) for v in VARIABLES)
    query = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "hourly": hourly, "models": model,
        "start_date": start, "end_date": end, "temperature_unit": "fahrenheit",
        "timezone": "GMT",
    })
    for attempt in range(1, 6):                              # the API is slow at times: retry with back-off
        try:
            with urllib.request.urlopen(f"{ENDPOINT}?{query}", timeout=300) as response:
                payload = json.loads(response.read())
            break
        except urllib.error.HTTPError as error:
            if 400 <= error.code < 500 and error.code != 429:
                # a request the archive refuses (e.g. dates before it starts): no
                # data for this range, reported as missing hours, not retried
                print(f"  {start}..{end}: HTTP {error.code}, treated as missing", flush=True)
                return empty_range(start, end, lead)
            if attempt == 5:
                raise
            print(f"  retry {attempt} after HTTP {error.code}", flush=True)
            time.sleep(15 * attempt)
        except Exception as error:                           # noqa: BLE001
            if attempt == 5:
                raise
            print(f"  retry {attempt} after {type(error).__name__}", flush=True)
            time.sleep(15 * attempt)
    frame = pd.DataFrame(payload["hourly"])
    frame["time"] = pd.to_datetime(frame["time"])
    return frame.set_index("time")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lead", type=int, default=2, choices=[0, 1, 2, 3])
    parser.add_argument("--coverage", action="store_true",
                        help="report the first month with archived data per variable and lead, then exit")
    parser.add_argument("--system-weights-from", nargs="+", type=Path,
                        help="SMD workbooks whose mean zonal RT_Demand weights a system-level series")
    parser.add_argument("--start", default="2024-12-01")   # forecasts are only used for the 2025 test origins
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--model", default="gfs_seamless")
    parser.add_argument("--out", type=Path, default=Path("data/raw/isone"))
    args = parser.parse_args()
    if args.coverage:
        report_coverage(args.model)
        return

    # --start/--end are days on the local UTC-05:00 clock; in GMT that range ends
    # 5 h into the next day, so one extra GMT day is requested and trimmed below
    gmt_end = pd.Timestamp(args.end) + pd.Timedelta(days=1)
    columns = {}
    for zone, (lat, lon) in ZONE_STATIONS.items():
        parts = []
        for month_start in pd.date_range(pd.Timestamp(args.start).replace(day=1), gmt_end, freq="MS"):
            month_end = min(month_start + pd.offsets.MonthEnd(0), gmt_end)   # one request per month
            start = max(month_start, pd.Timestamp(args.start))
            parts.append(fetch(lat, lon, str(start.date()), str(month_end.date()), args.lead, args.model))
            time.sleep(1.0)
        frame = pd.concat(parts)
        frame = frame[~frame.index.duplicated()]
        full = pd.date_range(pd.Timestamp(args.start), gmt_end + pd.Timedelta(hours=23), freq="h")
        frame = frame.reindex(full)                         # every hour present; gaps stay empty
        for variable, name in VARIABLES.items():
            columns[f"{zone}_{name}"] = frame[column_name(variable, args.lead)]
        print(f"{zone}: {frame.notna().mean().min():.1%} of hours available", flush=True)

    out = pd.DataFrame(columns)
    out.index = out.index - pd.Timedelta(hours=5)          # UTC -> fixed UTC-05:00 clock
    out = out[(out.index >= pd.Timestamp(args.start) - pd.Timedelta(hours=5))
              & (out.index <= pd.Timestamp(args.end) + pd.Timedelta(hours=23))]
    out.index.name = "ts"
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"weather_forecasts_previous_day{args.lead}.csv"
    out.round(2).to_csv(path)
    print(f"wrote {path}: {len(out)} hours, {out.notna().all(axis=1).mean():.1%} complete")
    if args.system_weights_from:
        weights = zone_weights(args.system_weights_from)
        system = pd.DataFrame({name: sum(weights[z] * out[f"{z}_{name}"] for z in ZONE_STATIONS)
                               for name in VARIABLES.values()})
        system_path = args.out / f"weather_forecasts_system_previous_day{args.lead}.csv"
        system.round(2).to_csv(system_path)
        print(f"wrote {system_path} with weights {', '.join(f'{z} {w:.3f}' for z, w in weights.items())}")


def zone_weights(workbooks: list[Path]) -> dict[str, float]:
    """Each zone's share of mean RT_Demand over the given SMD workbooks."""
    means = {}
    for zone in ZONE_STATIONS:
        values = pd.concat([pd.read_excel(p, sheet_name=zone, usecols=["RT_Demand"])["RT_Demand"]
                            for p in workbooks])
        means[zone] = float(values.mean())
    total = sum(means.values())
    return {zone: value / total for zone, value in means.items()}


def report_coverage(model: str, first_year: int = 2021, last_year: int = 2026) -> None:
    """First sampled month with any data, per variable and lead (one station)."""
    lat, lon = ZONE_STATIONS["CT"]
    rows = []
    for lead in (0, 1, 2, 3):
        for start in pd.date_range(f"{first_year}-01-01", f"{last_year}-12-31", freq="QS"):
            if start > pd.Timestamp.now():
                break
            end = start + pd.Timedelta(days=6)
            try:
                frame = fetch(lat, lon, str(start.date()), str(end.date()), lead, model)
            except Exception as error:                       # noqa: BLE001
                print(f"  lead {lead} {start.date()}: {type(error).__name__}", flush=True)
                continue
            for variable in VARIABLES:
                share = float(frame[column_name(variable, lead)].notna().mean())
                rows.append({"lead": lead, "variable": variable, "week": start.date(), "share": share})
            time.sleep(1.0)
    table = pd.DataFrame(rows)
    available = table[table["share"] > 0.9]
    first = available.groupby(["variable", "lead"])["week"].min().unstack("lead")
    print("first sampled week with >90% of hours, by variable (rows) and lead (columns):")
    print(first.to_string())


if __name__ == "__main__":
    main()
