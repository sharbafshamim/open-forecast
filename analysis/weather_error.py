"""Phase 0 and RQ1/RQ5: how wrong is each test weather? (v6)

Compares archived weather forecasts with the observed SMD weather the models
were trained on, over the hours that actually enter the test forecasts: for
origins t in a window [start, start + window_days) (hourly, so the last origin
is start + window_days - 1 h), the weather inputs cover valid hours t+1 .. t+H,
i.e. start + 1 h .. start + window_days + H - 1 h.

Outputs (in --out):
    zone_errors.csv    per test weather, zone and variable: coverage, MAE, bias
                       (forecast - observed), RMSE and correlation
    window_errors.csv  the same per test window
    weather_mae.csv    per test weather (and window): the summary w used by
                       analysis/breakeven.py = mean over zones of the dry-bulb
                       MAE in degF (PROTOCOL.md); dew point reported alongside
    system_errors.csv  (with --system-forecasts) the load-weighted system series
                       against the SMD system weather ("ISO NE CA"), on the
                       local market clock used by the price experiments

Lead 0 against observed measures the station/source mismatch; leads 1-3 add
forecast error on top of it.

Usage:
    python analysis/weather_error.py --smd data/raw/isone/202{3,4,5}_smd_hourly.xlsx \
        --forecasts lead0=data/raw/isone/weather_forecasts_previous_day0.csv lead2=... \
        --config configs/isone_factorial.yaml --out results/v6/weather_error
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

VARIABLES = ("Dry_Bulb", "Dew_Point")


def test_hours(starts: list[str], window_days: int, horizon: int) -> dict[str, pd.DatetimeIndex]:
    """Valid hours whose weather enters each window's test forecasts."""
    out = {}
    for start in starts:
        first = pd.Timestamp(start) + pd.Timedelta(hours=1)
        last = pd.Timestamp(start) + pd.Timedelta(days=window_days, hours=horizon - 1)
        out[str(pd.Timestamp(start).date())] = pd.date_range(first, last, freq="h")
    return out


def error_table(observed: pd.DataFrame, forecast: pd.DataFrame, hours: pd.DatetimeIndex,
                columns: list[str]) -> pd.DataFrame:
    """Coverage, MAE, bias, RMSE and correlation of each column over ``hours``."""
    rows = []
    for column in columns:
        obs = observed[column].reindex(hours)
        fc = forecast[column].reindex(hours) if column in forecast else pd.Series(np.nan, index=hours)
        both = obs.notna() & fc.notna()
        error = (fc - obs)[both]
        rows.append({"column": column, "coverage": float(both.mean()),
                     "mae": float(error.abs().mean()) if both.any() else np.nan,
                     "bias": float(error.mean()) if both.any() else np.nan,
                     "rmse": float(np.sqrt((error ** 2).mean())) if both.any() else np.nan,
                     "corr": float(obs[both].corr(fc[both])) if both.sum() > 2 else np.nan})
    return pd.DataFrame(rows)


def summary(table: pd.DataFrame) -> dict[str, float]:
    """w = mean over zones of the dry-bulb MAE; dew point alongside."""
    dry = table[table["column"].str.endswith("_Dry_Bulb")]
    dew = table[table["column"].str.endswith("_Dew_Point")]
    return {"weather_mae": float(dry["mae"].mean()), "dew_point_mae": float(dew["mae"].mean()),
            "min_coverage": float(table["coverage"].min())}


def read_forecast(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["ts"]).set_index("ts").sort_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--smd", nargs="+", type=Path, required=True)
    parser.add_argument("--forecasts", nargs="+", required=True, metavar="LABEL=CSV")
    parser.add_argument("--system-forecasts", nargs="*", default=[], metavar="LABEL=CSV")
    parser.add_argument("--config", type=Path, required=True,
                        help="rolling config whose test windows define the scored hours")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from open_forecast.isone import ZONES, load_isone_smd

    config = yaml.safe_load(args.config.read_text())
    rolling, horizon = config["rolling"], config["forecast"]["horizon_hours"]
    starts = rolling.get("test_starts") or [str(d.date()) for d in pd.date_range(
        rolling["first_test_start"], rolling["last_test_start"], freq=f"{rolling['window_days']}D")]
    windows = test_hours(starts, rolling["window_days"], horizon)
    all_hours = pd.DatetimeIndex(sorted(set().union(*windows.values())))

    observed, _ = load_isone_smd(args.smd, ZONES)
    columns = [f"{z}_{v}" for z in ZONES for v in VARIABLES]
    zone_rows, window_rows, summary_rows = [], [], []
    for item in args.forecasts:
        label, path = item.split("=", 1)
        forecast = read_forecast(path)
        table = error_table(observed, forecast, all_hours, columns).assign(test_weather=label)
        zone_rows.append(table)
        summary_rows.append({"test_weather": label, "window": "all", **summary(table)})
        for name, hours in windows.items():
            part = error_table(observed, forecast, hours, columns).assign(test_weather=label, window=name)
            window_rows.append(part)
            summary_rows.append({"test_weather": label, "window": name, **summary(part)})

    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(zone_rows).round(3).to_csv(args.out / "zone_errors.csv", index=False)
    pd.concat(window_rows).round(3).to_csv(args.out / "window_errors.csv", index=False)
    result = pd.DataFrame(summary_rows)
    result.round(3).to_csv(args.out / "weather_mae.csv", index=False)
    print(result[result["window"] == "all"].round(2).to_string(index=False))
    low = result[result["min_coverage"] < 0.99]
    if not low.empty:
        print("\nWARNING: test hours without an archived forecast (min_coverage < 0.99):")
        print(low.round(3).to_string(index=False))

    if args.system_forecasts:
        from open_forecast.price import _forecast_on_market_clock, load_isone_price

        system = load_isone_price(args.smd).hourly
        hours = system.index[(system.index >= all_hours.min()) & (system.index <= all_hours.max())]
        rows = []
        for item in args.system_forecasts:
            label, path = item.split("=", 1)
            local = _forecast_on_market_clock(path, system.index, list(VARIABLES))
            rows.append(error_table(system, local, hours, list(VARIABLES)).assign(test_weather=label))
        table = pd.concat(rows)
        table.round(3).to_csv(args.out / "system_errors.csv", index=False)
        print("\nsystem series vs SMD ISO NE CA weather:")
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
