# run everything under the same experiment setup
"""The common model-comparison harness."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
try:
    import torch
except ImportError:  # deep adapters unavailable; tree/naive runs still work
    torch = None

from .contracts import DatasetAudit, TabularPartition
from .evaluation import metric_rows, prediction_rows
from .features import (
    SequenceScaler,
    build_sequence_partitions,
    build_tabular_frame,
    chronological_split,
    tabular_partitions,
)
from . import models as _models
from .models import TreeForecaster, naive_prediction
from .preprocessing import load_hourly_dataset
from .visualization import save_forecast_trace, save_mode_comparison


TREE_MODELS = {
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
}
DEEP_MODELS = {
    "lstm",
    "cross_attention_transformer",
    "patchtst",
}
from .foundation import COVARIATE_MODELS as _COVARIATE_FM
from .foundation import FOUNDATION_MODELS as _FM

FOUNDATION_MODELS = set(_FM)
NAIVE_MODELS = {
    "persistence",
    "seasonal_naive",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(
            lambda: source.read(1024 * 1024),
            b"",
        ):
            digest.update(block)
    return digest.hexdigest()


def _source_tree_sha256(root: Path) -> str:
    """Hash source/configuration files while excluding generated outputs and Git state."""
    digest = hashlib.sha256()
    excluded = {
        ".git",
        ".pytest_cache",
        "__pycache__",
        "results",
        "data",
    }

    for path in sorted(root.rglob("*")):
        if (
            not path.is_file()
            or excluded.intersection(
                path.relative_to(root).parts
            )
        ):
            continue

        digest.update(
            str(path.relative_to(root)).encode()
        )
        digest.update(path.read_bytes())

    return digest.hexdigest()


def _write_manifest(
    output: Path,
    config: dict,
    audit: DatasetAudit,
    split_manifest: dict,
    models: list[str],
    modes: list[str],
) -> None:
    repository_root = Path(__file__).resolve().parents[2]

    try:
        git_revision = subprocess.check_output(
            [
                "git",
                "-C",
                str(repository_root),
                "rev-parse",
                "HEAD",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

        dirty = bool(
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(repository_root),
                    "status",
                    "--porcelain",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )

        if dirty:
            git_revision = (
                f"{git_revision} "
                "(dirty working tree; verify source_tree_sha256)"
            )

    except (OSError, subprocess.CalledProcessError):
        git_revision = (
            "unavailable "
            "(repository not initialized or committed)"
        )

    raw_paths = config["dataset"].get("paths") or [config["dataset"]["path"]]
    data_paths = [Path(p) if Path(p).is_absolute() else repository_root / p for p in raw_paths]

    manifest = {
        "framework": "open-forecast-framework",
        "models": models,
        "feature_modes": modes,
        "datetime_audit": asdict(audit),
        "split": split_manifest,
        "feature_availability": {
            "weather_time": (
                "target-time weather proxy + known calendar"
            ),
            "weather_time_history": (
                "weather_time + historical consumption"
            ),
            "weather_time_history_weekly": (
                "weather_time_history + target-aligned weekly lags"
            ),
        },
        "config": config,
        "provenance": {
            "git_revision": git_revision,
            "source_tree_sha256": _source_tree_sha256(
                repository_root
            ),
            "raw_data_sha256": (
                _sha256_file(data_paths[0]) if len(data_paths) == 1
                else {p.name: _sha256_file(p) for p in data_paths}
            ),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__ if torch is not None else "not installed",
        },
    }

    (output / "run_manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            default=str,
        )
    )


NAIVE_MODE = {"persistence": "weather_time_history", "seasonal_naive": "weather_time_history_weekly"}


def apply_weather_forecasts(hourly: pd.DataFrame, path: str | Path, weather: list[str],
                            fill_missing: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Copy of ``hourly`` whose weather columns hold archived forecasts.

    The CSV has a timestamp column ``ts`` on the same clock as ``hourly`` and one
    column per weather variable, each value being the forecast for that hour
    issued before the forecast origin (e.g. Open-Meteo ``previous_day2``).
    Hours the archive lacks keep the observed value when ``fill_missing``
    (the v5 behaviour) and become NaN otherwise, so that the rows that need
    them are dropped rather than silently scored on observed weather.
    Returns the frame and a boolean Series marking hours without a forecast.
    """
    fc = pd.read_csv(path, parse_dates=["ts"]).set_index("ts").sort_index()
    missing = sorted(set(weather) - set(fc.columns))
    if missing:
        raise ValueError(f"weather forecast file lacks columns: {missing}")
    out = hourly.copy()
    aligned = fc[weather].reindex(out.index)
    absent = aligned.isna().any(axis=1)
    out[weather] = aligned.where(aligned.notna(), out[weather]) if fill_missing else aligned
    return out, absent


def with_weather_forecasts(hourly: pd.DataFrame, path: str | Path, weather: list[str]) -> pd.DataFrame:
    """v5 interface: forecasts where available, observed weather elsewhere."""
    return apply_weather_forecasts(hourly, path, weather, fill_missing=True)[0]


def run_experiment(
    config: dict,
    models: list[str],
    modes: list[str],
    output: str | Path,
    epochs_override: int | None = None,
    split_builder=None,
    save_figures: bool = True,
    data_start: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all requested model/scenario combinations under one protocol.

    ``split_builder(common_index, horizon_hours) -> Split`` replaces the default
    fractional chronological split (used by the rolling-origin evaluation).
    ``data_start`` (v6 history cap) is the first hour a data-poor system would
    have: foundation-model contexts never reach before it.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(exist_ok=True)

    supported = TREE_MODELS | DEEP_MODELS | NAIVE_MODELS | FOUNDATION_MODELS
    if not set(models).issubset(supported):
        raise ValueError(
            f"Unsupported model requested: "
            f"{sorted(set(models) - supported)}"
        )

    if not set(modes).issubset(
        {"weather_time", "weather_time_history", "weather_time_history_weekly", "calendar_history"}
    ):
        raise ValueError(
            f"Unsupported feature mode: {modes}"
        )

    dataset = config["dataset"]
    forecast = config["forecast"]
    training = dict(config["training"])

    if epochs_override is not None:
        training["epochs"] = epochs_override

    if dataset.get("format") == "isone_smd":
        from .isone import load_isone_smd
        hourly, audit = load_isone_smd(dataset["paths"], dataset["target_columns"])
    else:
        hourly, audit = load_hourly_dataset(
            dataset["path"],
            dataset["datetime_column"],
            dataset["target_columns"],
            dataset["weather_columns"],
            allow_missing_targets=bool(dataset.get("allow_missing_targets", False)),
        )

    # Build every requested mode's frame once, then use the INTERSECTION of
    # their valid origins as the common index. Different modes trim different
    # rows (weather_time only trims the tail via the target shift;
    # weather_time_history also trims the head via lag/rolling features), so
    # no single mode is guaranteed to be a superset of the others.
    mode_frames: dict[
        str,
        tuple[pd.DataFrame, pd.DataFrame],
    ] = {}

    for mode in modes:
        mode_frames[mode] = build_tabular_frame(
            hourly,
            dataset["target_columns"],
            dataset["weather_columns"],
            mode,
            forecast["horizon_hours"],
            config["features"]["tree_lags"],
            config["features"]["rolling_windows"],
            config["features"].get("weekly_lags", [144, 168]),
            config["features"].get("weather_path_stats", False),
            holidays=config["features"].get("holidays"),
        )

    common_index = mode_frames[modes[0]][0].index
    for mode in modes[1:]:
        common_index = common_index.intersection(
            mode_frames[mode][0].index
        )

    if len(common_index) == 0:
        raise ValueError(
            "No forecast origins are valid across every requested feature mode."
        )

    if split_builder is not None:
        split = split_builder(common_index, forecast["horizon_hours"])
    else:
        split = chronological_split(
            common_index,
            forecast["horizon_hours"],
            config["split"]["train_fraction"],
            config["split"]["validation_fraction"],
        )

    _write_manifest(
        output,
        config,
        audit,
        split.manifest(),
        models,
        modes,
    )

    # Optional operational test: archived day-ahead weather FORECASTS replace the
    # observed-weather proxy in every future-weather input of the test origins
    # (dataset.weather_forecast_csv). v6 adds a training arm
    # (dataset.train_weather_csv): training and validation inputs use archived
    # forecasts too, and hours the archive lacks are dropped, never filled.
    weather = dataset["weather_columns"]
    test_start = split.test[0]
    test_end = split.test[-1] + pd.Timedelta(hours=forecast["horizon_hours"])
    weather_report: dict[str, object] = {}
    test_hourly = hourly
    if dataset.get("weather_forecast_csv"):
        test_hourly, absent = apply_weather_forecasts(hourly, dataset["weather_forecast_csv"], weather)
        in_test = absent[(absent.index > test_start) & (absent.index <= test_end)]
        weather_report["test_hours_without_forecast"] = int(in_test.sum())
        if in_test.any() and dataset.get("weather_forecast_strict", False):
            raise ValueError(f"{int(in_test.sum())} test-period hours lack an archived forecast")
    train_hourly = hourly
    if dataset.get("train_weather_csv"):
        train_hourly, absent = apply_weather_forecasts(
            hourly, dataset["train_weather_csv"], weather, fill_missing=False)
        # the training copy is never read at or after the test start; observed
        # values there keep the test-completeness checks meaningful
        after = train_hourly.index >= test_start
        train_hourly.loc[after, weather] = hourly.loc[after, weather]
        weather_report["training_hours_without_forecast"] = int(absent[~after].sum())
    # v6: several test weathers scored with the SAME fitted models (no retraining):
    # dataset.test_weather_variants = {label: csv}. Each variant's forecasts are
    # reported under the model name "<model>@<label>".
    variants: dict[str, pd.DataFrame] = {}
    for label, path in (dataset.get("test_weather_variants") or {}).items():
        frame, absent = apply_weather_forecasts(hourly, path, weather)
        in_test = absent[(absent.index > test_start) & (absent.index <= test_end)]
        weather_report[f"test_hours_without_forecast@{label}"] = int(in_test.sum())
        if in_test.any() and dataset.get("weather_forecast_strict", False):
            raise ValueError(f"{label}: {int(in_test.sum())} test-period hours lack an archived forecast")
        variants[label] = frame
    if weather_report:
        (output / "weather_inputs.json").write_text(json.dumps(weather_report, indent=2))
    holidays = config["features"].get("holidays")
    deep_log: list[dict] = []

    all_metrics: list[pd.DataFrame] = []
    all_predictions: list[pd.DataFrame] = []

    for mode in modes:
        tabular_x, tabular_y = mode_frames[mode]

        # Match every family to the origin set valid across every requested mode.
        tabular_x = tabular_x.loc[common_index]
        tabular_y = tabular_y.loc[common_index]
        tabs = tabular_partitions(
            tabular_x,
            tabular_y,
            split,
        )
        frame_args = (dataset["target_columns"], weather, mode, forecast["horizon_hours"],
                      config["features"]["tree_lags"], config["features"]["rolling_windows"],
                      config["features"].get("weekly_lags", [144, 168]),
                      config["features"].get("weather_path_stats", False))
        if train_hourly is not hourly:
            tx, ty = build_tabular_frame(train_hourly, *frame_args, holidays=holidays)
            for part in ("train", "validation"):
                rows = getattr(split, part).intersection(tx.index)
                tabs[part] = TabularPartition(tx.loc[rows], ty.loc[rows])
            # the archive may cover less than the declared history: report what was used
            weather_report[f"train_origins_used@{mode}"] = len(tabs["train"].x)
            weather_report[f"train_origins_declared@{mode}"] = len(split.train)
        if test_hourly is not hourly:
            fx, _ = build_tabular_frame(test_hourly, *frame_args, holidays=holidays)
            tabs["test"] = TabularPartition(fx.loc[split.test], tabs["test"].y)
        variant_tabs = {
            label: TabularPartition(build_tabular_frame(frame, *frame_args, holidays=holidays)[0]
                                    .loc[split.test], tabs["test"].y)
            for label, frame in variants.items()}

        if set(models) & DEEP_MODELS:
            sequences = build_sequence_partitions(
                hourly,
                dataset["target_columns"],
                dataset["weather_columns"],
                mode,
                forecast["horizon_hours"],
                forecast["lookback_hours"],
                split,
                config["features"].get("weekly_lags", [144, 168]),
                holidays=holidays,
            )
            seq_args = (dataset["target_columns"], weather, mode, forecast["horizon_hours"],
                        forecast["lookback_hours"], split,
                        config["features"].get("weekly_lags", [144, 168]))
            if train_hourly is not hourly:
                trained_on = build_sequence_partitions(train_hourly, *seq_args, holidays=holidays)
                sequences["train"], sequences["validation"] = trained_on["train"], trained_on["validation"]
            if test_hourly is not hourly:
                sequences["test"] = build_sequence_partitions(test_hourly, *seq_args, holidays=holidays)["test"]

            scaler = SequenceScaler()
            sequences["train"] = scaler.fit_transform(
                sequences["train"]
            )
            sequences["validation"] = scaler.transform(
                sequences["validation"]
            )
            sequences["test"] = scaler.transform(
                sequences["test"]
            )
            variant_sequences = {
                label: scaler.transform(build_sequence_partitions(frame, *seq_args, holidays=holidays)["test"])
                for label, frame in variants.items()}

        for model_name in models:
            # Benchmarks and foundation models are scored once, in the
            # information set whose data they use: persistence needs y(t) (B);
            # the weekly seasonal naive needs y(t+H-168) and the foundation
            # models a 512-h load context (B+). chronos2 also receives the
            # weather series as covariates; chronos-bolt is univariate.
            if model_name in NAIVE_MODELS and mode != NAIVE_MODE[model_name]:
                continue
            if model_name in FOUNDATION_MODELS and mode != "weather_time_history_weekly":
                continue

            if model_name in FOUNDATION_MODELS:
                from .foundation import predict_load

                settings = dict(config.get("foundation", {}))
                if settings.get("calendar_covariates"):
                    settings["holidays"] = holidays
                settings["context_start"] = data_start
                validation_pred = predict_load(
                    model_name, hourly, tabs["validation"].x.index,
                    dataset["target_columns"], dataset["weather_columns"],
                    forecast["horizon_hours"], settings,
                ) if settings.get("score_validation", False) else tabs["validation"].y.to_numpy() * np.nan
                test_pred = predict_load(
                    model_name, hourly, tabs["test"].x.index,
                    dataset["target_columns"], dataset["weather_columns"],
                    forecast["horizon_hours"], settings,
                    future_frame=test_hourly,
                )
                variant_preds = {
                    label: predict_load(model_name, hourly, tabs["test"].x.index,
                                        dataset["target_columns"], dataset["weather_columns"],
                                        forecast["horizon_hours"], settings, future_frame=frame)
                    for label, frame in variants.items()
                } if model_name in _COVARIATE_FM else {}
                validation_y = tabs["validation"].y.to_numpy()
                test_y = tabs["test"].y.to_numpy()
                validation_index = tabs["validation"].x.index
                test_index = tabs["test"].x.index

            elif model_name in NAIVE_MODELS:
                variant_preds = {}          # no weather input: identical under every variant
                validation_pred = naive_prediction(
                    model_name,
                    hourly,
                    tabs["validation"].x.index,
                    dataset["target_columns"],
                    forecast["horizon_hours"],
                )
                test_pred = naive_prediction(
                    model_name,
                    hourly,
                    tabs["test"].x.index,
                    dataset["target_columns"],
                    forecast["horizon_hours"],
                )

                validation_y = (
                    tabs["validation"].y.to_numpy()
                )
                test_y = tabs["test"].y.to_numpy()
                validation_index = (
                    tabs["validation"].x.index
                )
                test_index = tabs["test"].x.index

            elif model_name in TREE_MODELS:
                forecaster = TreeForecaster(
                    model_name,
                    config["models"][model_name],
                    training["seed"],
                )
                labels = list(variant_tabs)
                validation_pred, test_pred, *extra = forecaster.fit_predict_lean(
                    tabs["train"], [tabs["validation"], tabs["test"], *(variant_tabs[k] for k in labels)]
                )
                variant_preds = dict(zip(labels, extra))

                validation_y = (
                    tabs["validation"].y.to_numpy()
                )
                test_y = tabs["test"].y.to_numpy()
                validation_index = (
                    tabs["validation"].x.index
                )
                test_index = tabs["test"].x.index

            else:
                # Sequence and tabular origins are intentionally intersected,
                # preserving identical split semantics across model families.
                # v6: with training.cache_deep_models the fitted model is saved in the
                # fold folder and reused when the fold is re-run (for example to score
                # a test weather that was not available when the model was trained).
                # Scoring only: training is untouched, so cached and fresh runs agree.
                cache = Path(output) / f"model_{model_name}_{mode}.pt"
                if training.get("cache_deep_models") and cache.exists():
                    import torch

                    deep = torch.load(cache, weights_only=False)
                else:
                    deep = _models.DeepForecaster(
                        model_name,
                        config["models"][model_name],
                        training,
                        training["seed"],
                    ).fit(
                        sequences["train"],
                        sequences["validation"],
                    )
                    if training.get("cache_deep_models"):
                        import torch

                        torch.save(deep, cache)
                deep_log.append({"model": model_name, "feature_mode": mode,
                                 "best_epoch": deep.best_epoch_, "epochs_run": deep.epochs_run_,
                                 "train_samples": len(sequences["train"].y)})

                validation_pred = scaler.inverse_target(
                    deep.predict(
                        sequences["validation"]
                    )
                )
                test_pred = scaler.inverse_target(
                    deep.predict(
                        sequences["test"]
                    )
                )
                variant_preds = {label: scaler.inverse_target(deep.predict(seq))
                                 for label, seq in variant_sequences.items()}
                validation_y = scaler.inverse_target(
                    sequences["validation"].y
                )
                test_y = scaler.inverse_target(
                    sequences["test"].y
                )
                validation_index = (
                    sequences["validation"].index
                )
                test_index = sequences["test"].index

            scored = [("test", test_y, test_pred)]
            if not np.isnan(np.asarray(validation_pred, dtype=float)).all():
                scored.insert(0, ("validation", validation_y, validation_pred))
            all_metrics.extend(
                metric_rows(model_name, mode, name, truth, pred, dataset["target_columns"])
                for name, truth, pred in scored
            )

            all_predictions.append(
                prediction_rows(
                    model_name,
                    mode,
                    "test",
                    test_index,
                    test_y,
                    test_pred,
                    dataset["target_columns"],
                    forecast["horizon_hours"],
                )
            )
            for label, pred in variant_preds.items():
                name = f"{model_name}@{label}"
                all_metrics.append(metric_rows(name, mode, "test", test_y, pred, dataset["target_columns"]))
                all_predictions.append(prediction_rows(name, mode, "test", test_index, test_y, pred,
                                                       dataset["target_columns"], forecast["horizon_hours"]))

    metrics = pd.concat(
        all_metrics,
        ignore_index=True,
    )
    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    metrics.to_csv(
        output / "metrics.csv",
        index=False,
    )
    if weather_report:
        (output / "weather_inputs.json").write_text(json.dumps(weather_report, indent=2))
    if deep_log:   # v6: best epochs feed the short-history fixed-epoch rule
        pd.DataFrame(deep_log).to_csv(output / "deep_training.csv", index=False)
    metrics[
        metrics["split"] == "validation"
    ].to_csv(
        output / "validation_metrics.csv",
        index=False,
    )
    predictions.to_csv(
        output / "predictions.csv",
        index=False,
    )
    # compact test-set predictions (committed) so the significance tests can be
    # re-run without re-training: test split only, values rounded to 0.1 unit
    compact = predictions[predictions["split"] == "test"].drop(columns=["split", "target_time"])
    compact = compact.assign(actual=compact["actual"].round(1), predicted=compact["predicted"].round(1))
    compact.to_csv(output / "test_predictions.csv.gz", index=False, compression="gzip")

    if save_figures:
        save_mode_comparison(
            metrics,
            output / "figures",
        )
        save_forecast_trace(
            predictions,
            output / "figures",
            unit=dataset.get("unit", "dataset units"),
        )

    return metrics, predictions
