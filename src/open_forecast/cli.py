# define the command line runner
"""Command-line entry point for a reproducible forecasting experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .experiment import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run controlled feature-availability forecasting experiments."
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    run = subparsers.add_parser(
        "run",
        help="run models through the common experiment harness",
    )
    run.add_argument(
        "--config",
        type=Path,
        required=True,
    )
    run.add_argument(
        "--models",
        nargs="+",
        required=True,
    )
    run.add_argument(
        "--modes",
        nargs="+",
        required=True,
    )
    run.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    run.add_argument(
        "--epochs",
        type=int,
        help="override deep-model epochs for a smoke test",
    )
    for sub in (run,):
        _add_common(sub)

    price = subparsers.add_parser(
        "price",
        help="day-ahead price forecasting with rolling recalibration",
    )
    price.add_argument("--config", type=Path, required=True)
    price.add_argument("--models", nargs="+", default=["naive", "lear", "hist_gradient_boosting", "extra_trees"])
    price.add_argument("--information-sets", nargs="+", default=["price_only", "price_exogenous"])
    price.add_argument("--output", type=Path, required=True)

    rolling = subparsers.add_parser(
        "rolling",
        help="rolling-origin evaluation of the load harness over several test windows",
    )
    rolling.add_argument("--config", type=Path, required=True)
    rolling.add_argument("--models", nargs="+", required=True)
    rolling.add_argument("--modes", nargs="+", required=True)
    rolling.add_argument("--output", type=Path, required=True)
    rolling.add_argument("--epochs", type=int)
    _add_common(rolling)

    args = parser.parse_args()

    if args.command == "price":
        from .price import run_price_experiment
        config = yaml.safe_load(args.config.read_text())
        root = Path(__file__).resolve().parents[2]
        metrics = run_price_experiment(config, args.models, args.information_sets, args.output, root)
        print(metrics.to_string(index=False))
        return

    if args.command in ("rolling", "run"):
        base = yaml.safe_load(args.config.read_text())
        if args.weather_forecast:
            base["dataset"]["weather_forecast_csv"] = str(args.weather_forecast)
        if args.train_weather:
            base["dataset"]["train_weather_csv"] = str(args.train_weather)
        if args.test_weather_variants:
            base["dataset"]["test_weather_variants"] = dict(
                item.split("=", 1) for item in args.test_weather_variants)
        if getattr(args, "history_days", None):
            base.setdefault("rolling", {})["history_days"] = args.history_days
        if getattr(args, "train_design", None):
            base.setdefault("rolling", {})["train_design"] = args.train_design
        seeds = args.seeds or [None]
        for seed in seeds:
            config = yaml.safe_load(yaml.safe_dump(base))
            output = args.output
            if seed is not None:          # one sub-folder per training seed
                config["training"]["seed"] = seed
                output = args.output / f"seed_{seed}"
            if args.command == "rolling":
                from .rolling import run_rolling
                summary = run_rolling(config, args.models, args.modes, output, args.epochs)
                print(summary.to_string(index=False))
            else:
                metrics, _ = run_experiment(config, args.models, args.modes, output, args.epochs)
                print(metrics[(metrics["split"] == "test") & (metrics["scope"] == "aggregate")]
                      .sort_values(["feature_mode", "rmse"]).to_string(index=False))


def _add_common(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--seeds", nargs="+", type=int,
                     help="repeat the run for each training seed (outputs in <output>/seed_<s>)")
    sub.add_argument("--weather-forecast", type=Path,
                     help="CSV of archived day-ahead weather forecasts used for the test origins")
    sub.add_argument("--train-weather", type=Path,
                     help="v6: CSV of archived forecasts used as weather in training and validation "
                          "(hours the archive lacks are dropped, never filled)")
    sub.add_argument("--test-weather-variants", nargs="+", metavar="LABEL=CSV",
                     help="v6: extra test weathers scored with the same fitted models, "
                          "reported as <model>@<label>")
    sub.add_argument("--history-days", type=float,
                     help="v6 (rolling only): local training history in days before each window")
    sub.add_argument("--train-design", choices=["recent", "same_season_last_year", "opposite_season_6m",
                                                "opposite_season_18m", "spread"],
                     help="v6 addendum (rolling only): 90 days of training origins chosen by season, "
                          "features on the full series (see rolling.train_blocks)")


if __name__ == "__main__":
    main()
