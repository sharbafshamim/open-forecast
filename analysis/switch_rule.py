"""Ex-ante model choice H6' (PROTOCOL.md, amendment 3).

Per forecast (origin, zone), use the zero-shot model when either holds, using
only information available at the origin:

* the calendar month of the target hour (origin + horizon) does not occur in
  the trained model's training hours, or
* the lead-2 forecast dry-bulb temperature of that zone at the target hour lies
  outside the zone's observed dry-bulb range over the training hours;

otherwise use the trained model. Training hours run from
``test_start - history_days`` to the start of validation (``validation_days``,
or a quarter of the history below ``short_history_days``) minus the 24-h purge.

The script scores the trained model, the zero-shot model and the rule on the
common origins of each (history, test weather) cell, pooled RMSE over windows,
zones and origins, and checks the H6' criteria:

* rule RMSE <= min(trained, zero-shot) in at least ``--min-best`` cells, and
* rule RMSE <  max(trained, zero-shot) in every cell.

"Not higher than the better" allows a tolerance of 0.5% of the better RMSE,
fixed here before the 2026 data are opened.

Windows are assigned from the origins and ``rolling.test_starts`` of ``--config``
(the trained model's config). Usage (one row per cell in a CSV manifest with columns
history_days, test_weather, trained_path, trained_model, zero_shot_path,
zero_shot_model; several trained paths may be joined with ';' to average seeds):

    python analysis/switch_rule.py manifest.csv --config configs/isone_factorial.yaml \
        --forecast-weather data/raw/isone/weather_forecasts_previous_day2.csv \
        --smd data/raw/isone/2025_smd_hourly.xlsx ... --out results/.../switch_rule.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml  # noqa: E402
from open_forecast.isone import ZONES, load_isone_smd  # noqa: E402

TOLERANCE = 0.005
PURGE_HOURS = 24


def read_predictions(paths: str, model: str) -> pd.DataFrame:
    frames = []
    for i, path in enumerate(paths.split(";")):
        frame = pd.read_csv(Path(path) / "rolling_test_predictions.csv.gz", parse_dates=["forecast_origin"])
        name, _, mode = model.partition(":")  # "model:feature_mode" selects one mode
        frame = frame[(frame["model"] == name) & ((frame["feature_mode"] == mode) if mode else True)]
        if mode == "" and frame["feature_mode"].nunique() > 1:
            raise ValueError(f"{model} has several feature modes in {path}; use model:feature_mode")
        if frame.empty:
            raise ValueError(f"No predictions for {model} in {path}")
        frames.append(frame.set_index(["forecast_origin", "zone"])[["actual", "predicted"]]
                      .rename(columns={"predicted": f"p{i}"}))
    out = frames[0]
    for extra in frames[1:]:
        out = out.join(extra.drop(columns="actual"), how="inner")
    out["predicted"] = out.filter(regex=r"^p\d+$").mean(axis=1)
    return out[["actual", "predicted"]]


def training_envelope(observed: pd.DataFrame, test_start: pd.Timestamp, history_days: int,
                      validation_days: int, short_history_days: int) -> tuple[set[int], dict[str, tuple]]:
    val = history_days / 4 if history_days < short_history_days else validation_days
    start = test_start - pd.Timedelta(days=history_days)
    end = test_start - pd.Timedelta(days=val) - pd.Timedelta(hours=PURGE_HOURS)
    part = observed.loc[(observed.index >= start) & (observed.index < end)]
    months = set(part.index.month)
    zones = [c[: -len("_Dry_Bulb")] for c in part.columns if c.endswith("_Dry_Bulb")]
    ranges = {z: (part[f"{z}_Dry_Bulb"].min(), part[f"{z}_Dry_Bulb"].max()) for z in zones}
    return months, ranges


def apply_rule(trained: pd.DataFrame, zero_shot: pd.DataFrame, observed: pd.DataFrame,
               forecast: pd.DataFrame, test_starts: list[pd.Timestamp], history_days: int,
               horizon: int, validation_days: int, short_history_days: int) -> pd.DataFrame:
    both = trained.join(zero_shot["predicted"].rename("zero_shot"), how="inner").reset_index()
    both = both.rename(columns={"predicted": "trained"})
    target = both["forecast_origin"] + pd.Timedelta(hours=horizon)
    use_zero = np.zeros(len(both), dtype=bool)
    starts = sorted(test_starts)
    window = np.searchsorted(np.array(starts, dtype="datetime64[ns]"),
                             both["forecast_origin"].to_numpy(), side="right") - 1
    if (window < 0).any():
        raise ValueError("Forecast origin before the first test window.")
    for k, start in enumerate(starts):
        rows = window == k
        if not rows.any():
            continue
        months, ranges = training_envelope(observed, start, history_days, validation_days, short_history_days)
        month_absent = ~target[rows].dt.month.isin(months).to_numpy()
        zones = both.loc[rows, "zone"].to_numpy()
        temps = np.array([forecast.at[t, f"{z}_Dry_Bulb"] if t in forecast.index else np.nan
                          for t, z in zip(target[rows], zones)])
        lo = np.array([ranges[z][0] for z in zones])
        hi = np.array([ranges[z][1] for z in zones])
        outside = (temps < lo) | (temps > hi)  # a missing forecast is not "outside"
        use_zero[rows] = month_absent | outside
    both["use_zero_shot"] = use_zero
    both["rule"] = np.where(use_zero, both["zero_shot"], both["trained"])
    # S2 (addendum A2): zero-shot when not covered, otherwise the mean of the two models
    both["rule_average"] = np.where(use_zero, both["zero_shot"], (both["trained"] + both["zero_shot"]) / 2)
    both["season_score"], both["temp_score"] = coverage_scores(both, target, observed, forecast, starts, window,
                                                               history_days, validation_days, short_history_days)
    return both


def coverage_scores(both, target, observed, forecast, starts, window, history_days, validation_days,
                    short_history_days):
    """Continuous, ex-ante coverage of each forecast (exploratory, reviewer item 2):

    * season_score: share of training days within +-15 days of the target's day of year (any year);
    * temp_score: share of the zone's training hours within +-3 degF of the lead-2 forecast temperature."""
    season = np.full(len(both), np.nan)
    temp = np.full(len(both), np.nan)
    for k, start in enumerate(starts):
        rows = np.flatnonzero(window == k)
        if not len(rows):
            continue
        val = history_days / 4 if history_days < short_history_days else validation_days
        lo = start - pd.Timedelta(days=history_days)
        hi = start - pd.Timedelta(days=val) - pd.Timedelta(hours=PURGE_HOURS)
        part = observed.loc[(observed.index >= lo) & (observed.index < hi)]
        days = part.index.normalize().unique().dayofyear.to_numpy()
        tdoy = target.iloc[rows].dt.dayofyear.to_numpy()
        dist = np.abs(tdoy[:, None] - days[None, :])
        dist = np.minimum(dist, 365 - dist)
        season[rows] = (dist <= 15).mean(axis=1)
        zones = both["zone"].to_numpy()[rows]
        for z in np.unique(zones):
            sel = rows[zones == z]
            hist = part[f"{z}_Dry_Bulb"].dropna().to_numpy()
            f = np.array([forecast.at[t, f"{z}_Dry_Bulb"] if t in forecast.index else np.nan
                          for t in target.iloc[sel]])
            temp[sel] = (np.abs(f[:, None] - hist[None, :]) <= 3).mean(axis=1)
    return season, temp


def rmse(err: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(err))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest")
    parser.add_argument("--config", required=True)
    parser.add_argument("--forecast-weather", help="lead-2 forecast CSV (ts, <zone>_Dry_Bulb)")
    parser.add_argument("--smd", nargs="+", help="ISO-NE SMD files for the observed training weather")
    parser.add_argument("--weather-csv", help="other systems: one observed weather table (DateTime or ts, "
                        "<zone>_Dry_Bulb) used for both the training range and the target hour, "
                        "for systems with no archived forecasts (GEFCom2012)")
    parser.add_argument("--min-best", type=int, default=10)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dump", help="folder for per-forecast choices and coverage scores")
    args = parser.parse_args()
    if args.dump:
        Path(args.dump).mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(Path(args.config).read_text())
    rolling = config["rolling"]
    test_starts = [pd.Timestamp(s) for s in rolling["test_starts"]]
    horizon = int(config["forecast"]["horizon_hours"])
    if args.weather_csv:
        table = pd.read_csv(args.weather_csv)
        time_col = "ts" if "ts" in table.columns else "DateTime"
        table.index = pd.to_datetime(table.pop(time_col), format="mixed")
        table.columns = [c.replace("_Temp", "_Dry_Bulb") for c in table.columns]
        observed = forecast = table
    else:
        observed, _ = load_isone_smd(args.smd, ZONES)
    if not args.weather_csv:
        forecast = pd.read_csv(args.forecast_weather, parse_dates=["ts"]).set_index("ts")

    rows = []
    for cell in pd.read_csv(args.manifest).itertuples():
        scored = apply_rule(read_predictions(cell.trained_path, cell.trained_model),
                            read_predictions(cell.zero_shot_path, cell.zero_shot_model),
                            observed, forecast, test_starts, int(cell.history_days), horizon,
                            int(rolling.get("validation_days", 28)), int(rolling.get("short_history_days", 90)))
        t, z, r = (rmse(scored[c] - scored["actual"]) for c in ("trained", "zero_shot", "rule"))
        if args.dump:
            scored.assign(history_days=cell.history_days, test_weather=cell.test_weather).to_csv(
                Path(args.dump) / f"forecasts_h{cell.history_days}_{cell.test_weather}.csv.gz", index=False)
        # Oracle (reference only, uses the outcome): the better model per forecast
        oracle = np.minimum(np.abs(scored["trained"] - scored["actual"]), np.abs(scored["zero_shot"] - scored["actual"]))
        best, worst = min(t, z), max(t, z)
        rows.append({"test_weather": cell.test_weather, "history_days": cell.history_days,
                     "forecasts": len(scored), "share_zero_shot": round(scored["use_zero_shot"].mean(), 3),
                     "trained": round(t, 3), "zero_shot": round(z, 3), "rule": round(r, 3), "rule_average": round(rmse(scored["rule_average"] - scored["actual"]), 3),
                     "oracle": round(rmse(oracle), 3),
                     "average": round(rmse((scored["trained"] + scored["zero_shot"]) / 2 - scored["actual"]), 3),
                     "rule_le_best": r <= best * (1 + TOLERANCE), "rule_le_best_strict": r <= best,
                     "rule_lt_worst": r < worst})
    table = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))
    n_best, all_worst = int(table["rule_le_best"].sum()), bool(table["rule_lt_worst"].all())
    passed = n_best >= args.min_best and all_worst
    print(f"\nH6': rule <= better model in {n_best}/{len(table)} cells (need {args.min_best}); "
          f"< worse model in all cells: {all_worst} -> {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
