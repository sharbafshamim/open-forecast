"""RQ2, RQ3 and RQ5: break-even history between trained and zero-shot models (v6).

Input: a cell manifest (CSV), one row per factorial cell and model:

    path            folder with rolling_test_predictions.csv.gz (one cell's run)
    model           e.g. hist_gradient_boosting, lstm, chronos2
    feature_mode    e.g. weather_time_history, weather_time_history_weekly
    history_days    local training history of the cell
    train_weather   observed | forecast
    test_weather    label of the test weather (observed, lead0, lead1, ...)
    weather_mae     mean absolute error of that test weather against observed (degF),
                    over the test hours; 0 for observed weather
    seed            optional; LSTM cells with several seeds are averaged

Every cell is scored on the same origins (checked). Load error is pooled over
zones and origins. nRMSE = 100 * RMSE / mean load.

Outputs (in --out):
    cells.csv       RMSE and nRMSE of every cell
    breakeven.csv   per trained model, train weather and test weather: the gap
                    (trained - foundation) at each history with a 95% CI, and the
                    break-even history = shortest history whose CI upper bound < 0
    interaction.csv RQ3: difference in break-even between two test weathers, CI
    rq5_fit.json    RQ5 curve parameters, n*(w) and bootstrap CIs

RQ5 curve (PROTOCOL.md), fitted on nRMSE:
    trained:     a + b * n^(-alpha) + s_T * w
    foundation:  c + s_FM * w
    n*(w) = (b / (c - a + (s_FM - s_T) * w)) ** (1 / alpha), none if the denominator <= 0

All CIs come from one moving-block bootstrap over test days (7-day blocks,
2,000 resamples) applied to every cell at once, so correlations between cells
scored on the same days are kept.

Usage:
    python analysis/breakeven.py cells_manifest.csv --foundation chronos2 --out results/factorial/analysis
    python analysis/breakeven.py ... --predict holdout_cells.csv   # RQ5 out-of-sample test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

BLOCK_DAYS = 7
RESAMPLES = 2000


# --------------------------------------------------------------------------
# Daily sufficient statistics: every metric is rebuilt from per-day sums, so a
# bootstrap over days only re-weights rows of a small matrix.
# --------------------------------------------------------------------------
def daily_sums(predictions: pd.DataFrame) -> pd.DataFrame:
    """Per test day: sum of squared errors, count and sum of actuals."""
    day = pd.to_datetime(predictions["forecast_origin"]).dt.normalize()
    error = predictions["predicted"] - predictions["actual"]
    return pd.DataFrame({"sse": (error ** 2).groupby(day).sum(),
                         "n": error.groupby(day).size(),
                         "load": predictions["actual"].groupby(day).sum()})


def load_cells(manifest: pd.DataFrame, root: Path, origin_hours: list[int] | None = None,
               test_starts: list[str] | None = None,
               window_days: int = 28) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Daily sums per manifest row; LSTM seeds of one cell are averaged.

    ``origin_hours`` keeps only forecasts issued at those hours, so cells scored
    on every hour and cells scored on a subsample are compared on the same origins."""
    sums, origins = {}, None
    for i, row in manifest.iterrows():
        path = Path(row["path"])
        path = path if path.is_absolute() else root / path
        frame = pd.read_csv(path / "rolling_test_predictions.csv.gz")
        frame = frame[(frame["model"] == row["model"]) & (frame["feature_mode"] == row["feature_mode"])]
        if origin_hours is not None:
            frame = frame[pd.to_datetime(frame["forecast_origin"]).dt.hour.isin(origin_hours)]
        if test_starts is not None:           # keep only these 28-day windows
            origin = pd.to_datetime(frame["forecast_origin"])
            keep = pd.Series(False, index=frame.index)
            for start in pd.to_datetime(test_starts):
                keep |= (origin >= start) & (origin < start + pd.Timedelta(days=window_days))
            frame = frame[keep]
        if frame.empty:
            raise ValueError(f"no predictions for {row['model']} / {row['feature_mode']} in {path}")
        key = set(zip(frame["forecast_origin"], frame["zone"]))
        if origins is None:
            origins = key
        elif key != origins:
            raise ValueError(f"cell {i} is scored on different origins than the first cell")
        sums[i] = daily_sums(frame)
    # ``label`` (if present) names the model; ``model`` is its name in the prediction
    # file, which carries the test-weather suffix (e.g. hist_gradient_boosting@lead2)
    manifest = manifest.assign(model_label=manifest["label"] if "label" in manifest else manifest["model"])
    cell_cols = ["model_label", "train_weather", "test_weather", "history_days"]
    groups = manifest.groupby(cell_cols, sort=False).groups
    cells, cell_sums = [], {}
    for j, (key, rows) in enumerate(groups.items()):
        cell_sums[j] = sum(sums[r] for r in rows) / len(rows)      # mean over seeds
        cells.append(dict(zip(cell_cols, key), weather_mae=float(manifest.loc[rows, "weather_mae"].mean()),
                          seeds=len(rows)))
    cells = pd.DataFrame(cells).rename(columns={"model_label": "model"})
    return cells, cell_sums


def scores(cell_sums: dict[int, pd.DataFrame], weights: np.ndarray | None = None) -> pd.DataFrame:
    """RMSE and nRMSE of every cell, optionally with bootstrap day weights."""
    out = {}
    for j, s in cell_sums.items():
        w = np.ones(len(s)) if weights is None else weights
        sse, n, load = (w * s["sse"].to_numpy()).sum(), (w * s["n"].to_numpy()).sum(), (w * s["load"].to_numpy()).sum()
        rmse = np.sqrt(sse / n)
        out[j] = (rmse, 100 * rmse / (load / n))
    return pd.DataFrame(out, index=["rmse", "nrmse"]).T


def block_weights(n_days: int, rng: np.random.Generator, block: int = BLOCK_DAYS) -> np.ndarray:
    """Day multiplicities of one moving-block bootstrap resample."""
    starts = rng.integers(0, max(n_days - block + 1, 1), size=int(np.ceil(n_days / block)))
    picks = np.concatenate([np.arange(s, min(s + block, n_days)) for s in starts])[:n_days]
    return np.bincount(picks, minlength=n_days).astype(float)


# --------------------------------------------------------------------------
# RQ5 curve
# --------------------------------------------------------------------------
def trained_curve(X, a, b, alpha, s):
    n, w = X
    return a + b * np.power(n, -alpha) + s * w


def fit_curves(cells: pd.DataFrame, nrmse: pd.Series, trained: str, foundation: str,
               train_weather: str = "observed") -> dict:
    t = cells[(cells["model"] == trained) & (cells["train_weather"] == train_weather)]
    f = cells[(cells["model"] == foundation) & (cells["train_weather"] == train_weather)]
    if t["history_days"].nunique() < 3 or len(t) < 6 or f.empty:
        raise ValueError("the RQ5 curve needs at least 3 histories and 6 cells of the trained model "
                         "plus foundation-model cells")
    y = nrmse.loc[t.index].to_numpy()
    X = (t["history_days"].to_numpy(dtype=float), t["weather_mae"].to_numpy(dtype=float))
    start = [y.min(), (y.max() - y.min()) * X[0].min() ** 0.5 + 1e-3, 0.5, 0.1]
    params, _ = curve_fit(trained_curve, X, y, p0=start,
                          bounds=([-np.inf, 0, 0.01, -np.inf], [np.inf, np.inf, 3.0, np.inf]), maxfev=20000)
    fy, fw = nrmse.loc[f.index].to_numpy(), f["weather_mae"].to_numpy(dtype=float)
    s_fm, c = np.polyfit(fw, fy, 1) if np.ptp(fw) > 0 else (0.0, fy.mean())
    residual = y - trained_curve(X, *params)
    a, b, alpha, s_t = params
    return {"a": a, "b": b, "alpha": alpha, "s_T": s_t, "c": float(c), "s_FM": float(s_fm),
            "residual_sd": float(residual.std(ddof=len(params))) if len(y) > len(params) else float("nan")}


def break_even(p: dict, w: float) -> float:
    """n*(w) in days; inf when the zero-shot model wins at every history."""
    denominator = p["c"] - p["a"] + (p["s_FM"] - p["s_T"]) * w
    return float((p["b"] / denominator) ** (1 / p["alpha"])) if denominator > 0 else float("inf")


def predicted_gap(p: dict, n: float, w: float) -> float:
    """Trained minus zero-shot nRMSE at history n and weather MAE w."""
    return p["a"] + p["b"] * n ** (-p["alpha"]) + p["s_T"] * w - (p["c"] + p["s_FM"] * w)


def interaction(table: pd.DataFrame, cells: pd.DataFrame, boot_rmse: pd.DataFrame,
                foundation: str, reference_weather: str = "observed") -> pd.DataFrame:
    """RQ3: break-even under each test weather minus under observed weather.

    Per bootstrap draw the break-even is the shortest history whose gap is below
    0 (the per-draw analogue of the CI rule), so the difference between two
    weathers gets a percentile CI. A draw with no break-even counts as the
    longest history + 1 and is reported in ``share_censored``.
    """
    rows = []
    for (model, tw), group in table.groupby(["model", "train_weather"]):
        histories = sorted(group["history_days"].unique())
        censor = max(histories) + 1

        def per_draw(weather: str) -> np.ndarray:
            gaps = []
            for h in histories:
                t = cells[(cells["model"] == model) & (cells["train_weather"] == tw)
                          & (cells["test_weather"] == weather) & (cells["history_days"] == h)]
                f = cells[(cells["model"] == foundation) & (cells["test_weather"] == weather)
                          & (cells["history_days"] == h)]
                if t.empty or f.empty:
                    return np.array([])
                gaps.append((boot_rmse.loc[t.index[0]] - boot_rmse.loc[f.index[0]]).to_numpy())
            gaps = np.vstack(gaps)                                   # histories x draws
            below = gaps < 0
            first = np.where(below.any(axis=0), np.array(histories)[below.argmax(axis=0)], censor)
            return first.astype(float)

        base = per_draw(reference_weather)
        if base.size == 0:
            continue
        for weather in sorted(set(group["test_weather"]) - {reference_weather}):
            other = per_draw(weather)
            if other.size == 0:
                continue
            diff = other - base
            rows.append({"model": model, "train_weather": tw, "test_weather": weather,
                         "versus": reference_weather, "median_difference_days": float(np.median(diff)),
                         "ci_lo": float(np.percentile(diff, 2.5)), "ci_hi": float(np.percentile(diff, 97.5)),
                         "share_censored": float(np.mean((base == censor) | (other == censor)))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--foundation", default="chronos2")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--origin-hours", type=int, nargs="+",
                        help="keep only forecasts issued at these hours (e.g. 9 21)")
    parser.add_argument("--test-starts", nargs="+", help="keep only these 28-day test windows")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--predict", type=Path,
                        help="RQ5 test cells: history_days, weather_mae, model, observed_gap (nRMSE points)")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    cells, cell_sums = load_cells(manifest, args.manifest.parent, args.origin_hours, args.test_starts)
    point = scores(cell_sums)
    cells = cells.join(point)
    args.out.mkdir(parents=True, exist_ok=True)
    cells.round(4).to_csv(args.out / "cells.csv", index_label="cell")

    n_days = len(next(iter(cell_sums.values())))
    rng = np.random.default_rng(args.seed)
    boot = [scores(cell_sums, block_weights(n_days, rng)) for _ in range(args.resamples)]
    boot_nrmse = pd.DataFrame({k: b["nrmse"] for k, b in enumerate(boot)})        # cells x resamples
    boot_rmse = pd.DataFrame({k: b["rmse"] for k, b in enumerate(boot)})

    # RQ2 / RQ3: gaps and break-even histories ------------------------------
    rows, breakevens = [], {}
    trained_models = sorted(set(cells["model"]) - {args.foundation})
    for model in trained_models:
        for (tw, ww), group in cells[cells["model"] == model].groupby(["train_weather", "test_weather"]):
            found_hist = None
            for _, cell in group.sort_values("history_days").iterrows():
                match = cells[(cells["model"] == args.foundation) & (cells["test_weather"] == ww)
                              & (cells["history_days"] == cell["history_days"])]
                if match.empty:
                    continue
                j = match.index[0]
                gap = point.loc[cell.name, "rmse"] - point.loc[j, "rmse"]
                draws = boot_rmse.loc[cell.name] - boot_rmse.loc[j]
                low, high = np.percentile(draws, [2.5, 97.5])
                rows.append({"model": model, "train_weather": tw, "test_weather": ww,
                             "history_days": cell["history_days"], "gap_rmse": gap,
                             "gap_lo": low, "gap_hi": high})
                if found_hist is None and high < 0:
                    found_hist = cell["history_days"]
            breakevens[(model, tw, ww)] = found_hist
    table = pd.DataFrame(rows)
    table["break_even_days"] = [breakevens[(r.model, r.train_weather, r.test_weather)] for r in table.itertuples()]
    table.round(3).to_csv(args.out / "breakeven.csv", index=False)
    interaction(table, cells, boot_rmse, args.foundation).round(3).to_csv(
        args.out / "interaction.csv", index=False)

    # RQ5: fitted curve, n*(w) with bootstrap CIs ---------------------------
    report = {}
    weathers = sorted(cells["weather_mae"].unique())
    for model in trained_models:
        try:
            p = fit_curves(cells, point["nrmse"], model, args.foundation)
        except (RuntimeError, ValueError) as error:
            report[model] = {"error": str(error)}
            continue
        draws = []
        for k in range(args.resamples):
            try:
                draws.append(fit_curves(cells, boot_nrmse[k], model, args.foundation))
            except (RuntimeError, ValueError):
                continue
        entry = {"parameters": p, "bootstrap_fits": len(draws), "break_even": {}}
        for w in weathers:
            values = np.array([break_even(d, w) for d in draws])
            finite = values[np.isfinite(values)]
            entry["break_even"][f"{w:.3f}"] = {
                "point_days": break_even(p, w),
                "ci_days": [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]
                if len(finite) else None,
                "share_no_break_even": float(np.mean(~np.isfinite(values))),
            }
        # RQ3 on the fitted curve: n*(w) - n*(0), finer than the history grid
        base_draws = np.array([break_even(d, 0.0) for d in draws])
        entry["difference_vs_observed"] = {}
        for w in weathers:
            if w == 0:
                continue
            diff = np.array([break_even(d, w) for d in draws]) - base_draws
            finite = diff[np.isfinite(diff)]
            entry["difference_vs_observed"][f"{w:.3f}"] = {
                "point_days": break_even(p, w) - break_even(p, 0.0),
                "ci_days": [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]
                if len(finite) else None}
        entry["_draws"] = draws
        report[model] = entry

    if args.predict:   # RQ5 out-of-sample: correct sign and inside the 95% prediction interval
        tests = pd.read_csv(args.predict)
        results = []
        for r in tests.itertuples():
            entry = report.get(r.model, {})
            if "parameters" not in entry:
                continue
            fitted = predicted_gap(entry["parameters"], r.history_days, r.weather_mae)
            spread = np.array([predicted_gap(d, r.history_days, r.weather_mae) for d in entry["_draws"]])
            sd = np.sqrt(spread.var() + entry["parameters"]["residual_sd"] ** 2)
            low, high = fitted - 1.96 * sd, fitted + 1.96 * sd
            results.append({"model": r.model, "history_days": r.history_days, "weather_mae": r.weather_mae,
                            "predicted_gap": fitted, "pi_lo": low, "pi_hi": high,
                            "observed_gap": r.observed_gap,
                            "sign_correct": bool(np.sign(fitted) == np.sign(r.observed_gap)),
                            "inside_interval": bool(low <= r.observed_gap <= high)})
        checked = pd.DataFrame(results)
        checked["pass"] = checked["sign_correct"] & checked["inside_interval"]
        checked.round(4).to_csv(args.out / "rq5_out_of_sample.csv", index=False)
        print(checked.round(3).to_string(index=False))
        for model, group in checked.groupby("model"):
            print(f"{model}: {int(group['pass'].sum())} of {len(group)} cells pass "
                  "(PROTOCOL.md rule: at least 3 of 4)")

    for entry in report.values():
        entry.pop("_draws", None)
    (args.out / "rq5_fit.json").write_text(json.dumps(report, indent=2, default=float))
    print(table.round(2).to_string(index=False))
    print(json.dumps(report, indent=2, default=float)[:2000])


if __name__ == "__main__":
    main()
