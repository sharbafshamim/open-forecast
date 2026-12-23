"""Addendum A1 (PROTOCOL.md): seasonal coverage at a fixed 90-day training size.

Reads one rolling run per training design (``<root>/<design>``), scores every
design under each test weather on the origins 09:00 and 21:00, and tests H7a-c
with the 7-day moving-block bootstrap of analysis/breakeven.py. Chronos-2 and
any extra trained cells (``--reference LABEL=PATH``) are shown for context.

    python analysis/coverage_designs.py results/v6/coverage2025 \
        --zero-shot results/v6/factorial/fm_h730 \
        --reference h365=results/v6/factorial/h365_train-observed/trees \
        --reference h730=results/v6/factorial/h730_train-observed/trees \
        --out results/v6/coverage2025/h7.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from breakeven import BLOCK_DAYS, RESAMPLES, block_weights, daily_sums  # noqa: E402

DESIGNS = ["recent", "same_season_last_year", "spread", "opposite_season_6m", "opposite_season_18m"]
TESTS = {  # name: (better expected, worse expected)
    "H7a": ("same_season_last_year", "recent"),
    "H7b_6m": ("same_season_last_year", "opposite_season_6m"),
    "H7b_18m": ("same_season_last_year", "opposite_season_18m"),
    "H7c": ("spread", "recent"),
}


def load(path: Path, model: str, mode: str, hours: list[int]) -> pd.DataFrame:
    frame = pd.read_csv(path / "rolling_test_predictions.csv.gz")
    frame = frame[(frame["model"] == model) & (frame["feature_mode"] == mode)]
    frame = frame[pd.to_datetime(frame["forecast_origin"]).dt.hour.isin(hours)]
    if frame.empty:
        raise ValueError(f"no {model}/{mode} in {path}")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--zero-shot", type=Path, help="optional: zero-shot run shown for context")
    parser.add_argument("--reference", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument("--origin-hours", type=int, nargs="+", default=[9, 21])
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows, tests = [], []
    for weather in ["observed", "lead2"]:
        tag = "" if weather == "observed" else "@lead2"
        if weather != "observed" and not (args.root / DESIGNS[0] / "rolling_test_predictions.csv.gz").exists():
            continue
        try:
            cells = {d: load(args.root / d, f"hist_gradient_boosting{tag}", "weather_time_history", args.origin_hours)
                     for d in DESIGNS}
        except ValueError:
            if weather == "observed":
                raise
            continue  # no forecast-weather arm (GEFCom2012)
        if args.zero_shot:
            cells["chronos2"] = load(args.zero_shot, f"chronos2{tag}", "weather_time_history_weekly", args.origin_hours)
        for item in args.reference:
            label, path = item.split("=", 1)
            cells[label] = load(Path(path), f"hist_gradient_boosting{tag}", "weather_time_history", args.origin_hours)
        keys = {k: set(zip(v["forecast_origin"], v["zone"])) for k, v in cells.items()}
        base = keys["recent"]
        for k, v in keys.items():
            if v != base:
                raise ValueError(f"{k} is scored on different forecasts than 'recent'")
        sums = {k: daily_sums(v).sort_index() for k, v in cells.items()}
        n_days = len(sums["recent"])
        rmse = {k: float(np.sqrt(s["sse"].sum() / s["n"].sum())) for k, s in sums.items()}
        rng = np.random.default_rng(args.seed)
        draws = {k: [] for k in sums}
        for _ in range(args.resamples):
            w = block_weights(n_days, rng, BLOCK_DAYS)
            for k, s in sums.items():
                draws[k].append(np.sqrt((w * s["sse"].to_numpy()).sum() / (w * s["n"].to_numpy()).sum()))
        draws = {k: np.array(v) for k, v in draws.items()}
        for k in sums:
            rows.append({"test_weather": weather, "cell": k, "rmse": round(rmse[k], 2),
                         "vs_recent": round(rmse[k] - rmse["recent"], 2),
                         "vs_recent_lo": round(float(np.percentile(draws[k] - draws["recent"], 2.5)), 2),
                         "vs_recent_hi": round(float(np.percentile(draws[k] - draws["recent"], 97.5)), 2)})
        for name, (a, b) in TESTS.items():
            diff = draws[a] - draws[b]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            tests.append({"test_weather": weather, "test": name, "better": a, "worse": b,
                          "diff": round(rmse[a] - rmse[b], 2), "lo": round(float(lo), 2),
                          "hi": round(float(hi), 2), "holds": bool(hi < 0)})
    table, tests = pd.DataFrame(rows), pd.DataFrame(tests)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    tests.to_csv(args.out.with_name(args.out.stem + "_tests.csv"), index=False)
    print(table.to_string(index=False))
    print()
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
