"""Rolling-origin evaluation: the same harness, many consecutive test windows.

A single chronological split evaluates every model on one test window. When the
window is atypical (e.g. unusually regular weeks) the model ranking can flip.
This module re-runs the unchanged experiment harness on consecutive test
windows with an expanding training set:

    train      = origins  < validation_start - H          (purged)
    validation = [test_start - validation_days, test_start - H)   (early stopping)
    test       = [test_start, test_start + window_days)

Every fold keeps the H-hour embargo between partitions, so no target used for
fitting overlaps a validation or test target.

v6 history cap (``rolling.history_days`` or ``--history-days``): the system is
treated as having data only from ``test_start - history_days``. Training origins
start late enough that every lag, rolling mean and lookback stays inside that
history; foundation-model contexts are cut at the same point. Histories shorter
than ``short_history_days`` (default 90) use the last quarter of the history for
validation and, for deep models, a fixed epoch count without validation-based
weight selection (``training.short_history_epochs``), as fixed in PROTOCOL.md.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .contracts import Split
from .experiment import run_experiment


TRAIN_DESIGNS = ("recent", "same_season_last_year", "opposite_season_6m", "opposite_season_18m", "spread")


def train_blocks(design: str, test_start: pd.Timestamp, validation_days: float, days: float = 90.0,
                 window_days: int = 28) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Training-origin periods of a fixed-size design (v6 addendum, H7).

    Every design has ``days`` days of training origins; the features still see
    the full series, so only which targets are learned from changes.

    * recent: the ``days`` days just before validation;
    * same_season_last_year: centred on the test window's centre one year earlier;
    * opposite_season_6m / _18m: centred 182 / 547 days before it (recency controls
      that bracket the one-year age of the same-season set);
    * spread: 12 equal blocks evenly spaced over the year before validation.
    """
    end = test_start - pd.Timedelta(days=validation_days)
    centre = test_start + pd.Timedelta(days=window_days / 2)
    half = pd.Timedelta(days=days / 2)
    if design == "recent":
        return [(end - pd.Timedelta(days=days), end)]
    if design in ("same_season_last_year", "opposite_season_6m", "opposite_season_18m"):
        back = {"same_season_last_year": 365, "opposite_season_6m": 182, "opposite_season_18m": 547}[design]
        c = centre - pd.Timedelta(days=back)
        return [(c - half, c + half)]
    if design == "spread":
        year_start = end - pd.Timedelta(days=365)
        block = pd.Timedelta(days=days / 12)
        return [(year_start + pd.Timedelta(days=365 * k / 12), year_start + pd.Timedelta(days=365 * k / 12) + block)
                for k in range(12)]
    raise ValueError(f"Unknown training design {design!r}; one of {TRAIN_DESIGNS}")


def make_fold_builder(test_start: pd.Timestamp, window_days: int, validation_days: float,
                      data_start: pd.Timestamp | None = None, lookback_hours: int = 0,
                      test_origin_hours: list[int] | None = None,
                      blocks: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None):
    """Fold with an H-hour embargo; with ``data_start`` (history cap) the first
    training origin is ``data_start + lookback_hours`` so no input reaches
    before the declared history."""
    def build(index: pd.DatetimeIndex, horizon: int) -> Split:
        h = pd.Timedelta(hours=horizon)
        test_end = test_start + pd.Timedelta(days=window_days)
        validation_start = test_start - pd.Timedelta(days=validation_days)
        train = index[index < validation_start - h]
        if data_start is not None:
            train = train[train >= data_start + pd.Timedelta(hours=lookback_hours)]
        if blocks is not None:                 # v6 addendum: fixed-size training designs
            keep = pd.Series(False, index=train)
            for lo, hi in blocks:
                keep |= (train >= lo) & (train < hi)
            train = train[keep.to_numpy()]
        validation = index[(index >= validation_start) & (index < test_start - h)]
        test = index[(index >= test_start) & (index < test_end)]
        if test_origin_hours is not None:      # v6: score only these origin hours (costly models)
            test = test[test.hour.isin(test_origin_hours)]
        if min(len(train), len(validation), len(test)) == 0:
            raise ValueError(f"Empty partition for fold starting {test_start}")
        return Split(train, validation, test, horizon, horizon, horizon)

    return build


def input_lookback_hours(config: dict, modes: list[str]) -> int:
    """Hours of data before an origin that its inputs can reach (lags, rolling
    means, sequence lookback, weekly lags)."""
    features, forecast = config["features"], config["forecast"]
    reach = [max(features["tree_lags"]), max(features["rolling_windows"]) - 1,
             forecast["lookback_hours"] - 1]
    if "weather_time_history_weekly" in modes:
        reach.append(max(features.get("weekly_lags", [144, 168])) + forecast["lookback_hours"] - 1)
    return int(max(reach))


def fold_settings(config: dict, start: pd.Timestamp, modes: list[str], models: list[str] | None = None):
    """Validation length, data start and training overrides of one fold.

    The fixed-epoch rule is needed (and enforced) only when a deep model runs."""
    rolling = config["rolling"]
    history = rolling.get("history_days")
    if history is None:
        return config, float(rolling["validation_days"]), None, 0
    data_start = start - pd.Timedelta(days=history)
    if history >= rolling.get("short_history_days", 90):
        return config, float(rolling["validation_days"]), data_start, input_lookback_hours(config, modes)
    fold_config = yaml_copy(config)
    training = fold_config["training"]
    from .experiment import DEEP_MODELS

    if models is not None and not set(models) & set(DEEP_MODELS):
        return fold_config, history / 4.0, data_start, input_lookback_hours(config, modes)
    if training.get("short_history_epochs") is None:
        raise ValueError("training.short_history_epochs is required for histories under "
                         f"{rolling.get('short_history_days', 90)} days (see PROTOCOL.md)")
    training["epochs"] = int(training["short_history_epochs"])
    training["early_stopping_patience"] = training["epochs"] + 1
    training["restore_best"] = False
    return fold_config, history / 4.0, data_start, input_lookback_hours(config, modes)


def yaml_copy(config: dict) -> dict:
    import copy

    return copy.deepcopy(config)


def run_rolling(config: dict, models: list[str], modes: list[str], output: str | Path,
                epochs_override: int | None = None) -> pd.DataFrame:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rolling = config["rolling"]
    if rolling.get("test_starts"):            # v6: an explicit list of window starts
        starts = pd.DatetimeIndex(pd.to_datetime(rolling["test_starts"]))
    else:
        starts = pd.date_range(rolling["first_test_start"], rolling["last_test_start"],
                               freq=f"{rolling['window_days']}D")
    all_metrics, fold_predictions = [], []
    for fold, start in enumerate(starts):
        fold_dir = output / f"fold_{fold:02d}_{start.date()}"
        if (fold_dir / "metrics.csv").exists():
            metrics = pd.read_csv(fold_dir / "metrics.csv")
        else:
            fold_config, validation_days, data_start, lookback = fold_settings(config, start, modes, models)
            design = rolling.get("train_design")
            blocks = None if design is None else train_blocks(
                design, start, validation_days, float(rolling.get("train_design_days", 90)), rolling["window_days"])
            metrics, _ = run_experiment(
                fold_config, models, modes, fold_dir, epochs_override,
                split_builder=make_fold_builder(start, rolling["window_days"], validation_days,
                                                data_start, lookback, rolling.get("test_origin_hours"), blocks),
                save_figures=False,
                data_start=data_start,
            )
        metrics = metrics[metrics["split"] == "test"].copy()
        metrics.insert(0, "fold", fold)
        compact = fold_dir / "test_predictions.csv.gz"
        if compact.exists():
            fold_pred = pd.read_csv(compact)
            fold_pred.insert(0, "fold", fold)
            fold_predictions.append(fold_pred)
        metrics.insert(1, "test_start", str(start.date()))
        all_metrics.append(metrics)
        print(f"fold {fold} ({start.date()}) done", flush=True)
    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(output / "rolling_metrics.csv", index=False)
    if fold_predictions:   # all windows' test forecasts in one committed file
        pd.concat(fold_predictions, ignore_index=True).to_csv(
            output / "rolling_test_predictions.csv.gz", index=False, compression="gzip")

    agg = metrics[metrics["scope"] == "aggregate"]
    agg = agg.assign(rank=agg.groupby("fold")["rmse"].rank())
    summary = (
        agg.groupby(["model", "feature_mode"])
        .agg(folds=("fold", "nunique"), mean_rmse=("rmse", "mean"),
             median_rmse=("rmse", "median"), mean_rank=("rank", "mean"),
             wins=("rank", lambda r: int((r == 1).sum())))
        .reset_index()
        .sort_values("mean_rank")
    )
    summary.to_csv(output / "rolling_summary.csv", index=False)
    return summary
