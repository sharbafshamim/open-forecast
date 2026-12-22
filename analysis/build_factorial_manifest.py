"""Cell manifest of the v6 factorial for analysis/breakeven.py.

Scans results/v6/factorial/ and writes one row per (model, history, training
weather, test weather) cell:

* trained models: ``h{days}_train-{arm}/{trees|lstm}`` (LSTM seeds in
  ``seed_*`` sub-folders are separate rows, averaged by breakeven.py);
* foundation models: ``fm_h{days}``. Their context is min(512 h, history), so
  the 730-day run also stands for every history of at least 22 days.

Test weather comes from the model name suffix (``model@lead2``; no suffix =
observed); its weather MAE from results/v6/weather_error_factorial/weather_mae.csv.

Usage:
    python analysis/build_factorial_manifest.py --trained hist_gradient_boosting \
        --out results/v6/factorial/manifest_hgb.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FM_CONTEXT_DAYS = 512 / 24


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--factorial", type=Path, default=ROOT / "results/v6/factorial")
    parser.add_argument("--weather-mae", type=Path, default=ROOT / "results/v6/weather_error_factorial/weather_mae.csv")
    parser.add_argument("--trained", nargs="+", default=["hist_gradient_boosting"])
    parser.add_argument("--trained-mode", default="weather_time_history")
    parser.add_argument("--foundation", nargs="+", default=["chronos2"])
    parser.add_argument("--foundation-mode", default="weather_time_history_weekly")
    parser.add_argument("--references", nargs="*", default=[],
                        help="extra trained cells, as model:mode (e.g. hist_gradient_boosting:calendar_history)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    mae = pd.read_csv(args.weather_mae)
    mae = mae[mae["window"] == "all"].set_index("test_weather")["weather_mae"].to_dict()
    mae["observed"] = 0.0

    def weather_of(name: str) -> tuple[str, str]:
        base, _, label = name.partition("@")
        return base, (label or "observed")

    rows = []
    for folder in sorted(args.factorial.glob("h*_train-*")):
        history, arm = folder.name[1:].split("_train-")
        for sub in ("trees", "lstm"):
            paths = sorted((folder / sub).glob("seed_*")) or [folder / sub]
            for path in paths:
                summary = path / "rolling_summary.csv"
                if not summary.exists():
                    continue
                cells = pd.read_csv(summary)[["model", "feature_mode"]].drop_duplicates()
                for cell in cells.itertuples():
                    base, weather = weather_of(cell.model)
                    wanted = (base in args.trained and cell.feature_mode == args.trained_mode) or \
                             f"{base}:{cell.feature_mode}" in args.references
                    if not wanted or weather not in mae:
                        continue
                    is_main = base in args.trained and cell.feature_mode == args.trained_mode
                    label = base if is_main else f"{base}:{cell.feature_mode}"
                    rows.append({"path": str(path), "model": cell.model, "label": label,
                                 "feature_mode": cell.feature_mode, "history_days": int(history),
                                 "train_weather": arm, "test_weather": weather, "weather_mae": mae[weather],
                                 "seed": path.name.removeprefix("seed_") if path.name.startswith("seed_") else ""})
    histories = sorted({r["history_days"] for r in rows})
    for folder in sorted(args.factorial.glob("fm_h*")):
        run_history = int(folder.name[4:])
        summary = folder / "rolling_summary.csv"
        if not summary.exists():
            continue
        covers = [h for h in histories if (h >= FM_CONTEXT_DAYS) == (run_history >= FM_CONTEXT_DAYS)]
        cells = pd.read_csv(summary)[["model", "feature_mode"]].drop_duplicates()
        for cell in cells.itertuples():
            base, weather = weather_of(cell.model)
            if base not in args.foundation or cell.feature_mode != args.foundation_mode or weather not in mae:
                continue
            for h in covers if run_history >= FM_CONTEXT_DAYS else [run_history]:
                for arm in ("observed", "forecast"):     # zero-shot: identical under both training arms
                    rows.append({"path": str(folder), "model": cell.model, "label": base,
                                 "feature_mode": cell.feature_mode, "history_days": h, "train_weather": arm,
                                 "test_weather": weather, "weather_mae": mae[weather], "seed": ""})
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.groupby(["label", "train_weather"]).size().to_string())


if __name__ == "__main__":
    main()
