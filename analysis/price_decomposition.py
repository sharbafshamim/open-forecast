"""RQ4: where does a price model's error gap come from? (v6)

For every delivery day d the mean squared error over its 24 hours splits
exactly into a daily level part and an intraday shape part:

    MSE_d = mean_h(e_dh)^2  +  mean_h(e_dh - mean_h(e_dh))^2
            ^ level            ^ shape

``e`` is forecast minus actual, so a negative level bias means under-forecasting.
For each model the script reports MAE, MSE, the level and shape parts, the mean
bias, and the share of its MSE gap to a reference model (default Chronos-2 with
exogenous inputs) that comes from the level part, with a moving-block
bootstrap CI over days (7-day blocks). It also reports MAE by month and by
price regime. Regimes use only prices up to D-1 (PROTOCOL.md):

    trend       28-day mean price vs the 28 days before it: > +10 % rising,
                < -10 % falling, otherwise stable
    volatility  28-day std of daily mean prices vs a threshold: the median of
                the same statistic over a calibration history (--history-csv,
                daily mean prices before the test period); without it the
                threshold is the test period's own median and the output is
                labelled provisional

Usage:
    python analysis/price_decomposition.py results/price_isone_price \
        [--reference chronos2|price_exogenous] [--history-csv daily_prices.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BLOCK_DAYS = 7
RESAMPLES = 2000


def daily_parts(frame: pd.DataFrame) -> pd.DataFrame:
    """Per day: MSE, level, shape, bias and MAE of one model's 24 hourly errors."""
    error = frame["predicted"] - frame["actual"]
    grouped = error.groupby(frame["day"])
    mean = grouped.transform("mean")
    return pd.DataFrame({
        "mse": (error ** 2).groupby(frame["day"]).mean(),
        "level": grouped.mean() ** 2,
        "shape": ((error - mean) ** 2).groupby(frame["day"]).mean(),
        "bias": grouped.mean(),
        "mae": error.abs().groupby(frame["day"]).mean(),
    })


def block_indices(n: int, rng: np.random.Generator, block: int = BLOCK_DAYS) -> np.ndarray:
    """One moving-block bootstrap resample of positions 0..n-1."""
    starts = rng.integers(0, max(n - block + 1, 1), size=int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]


def level_share(model: pd.DataFrame, reference: pd.DataFrame, seed: int = 0) -> tuple[float, float, float]:
    """Share of the MSE gap (model - reference) due to the level part, with a 95% CI."""
    days = model.index.intersection(reference.index)
    gap_mse = (model.loc[days, "mse"] - reference.loc[days, "mse"]).to_numpy()
    gap_level = (model.loc[days, "level"] - reference.loc[days, "level"]).to_numpy()
    point = gap_level.mean() / gap_mse.mean() if gap_mse.mean() != 0 else np.nan
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(RESAMPLES):
        idx = block_indices(len(days), rng)
        denominator = gap_mse[idx].mean()
        if denominator != 0:
            draws.append(gap_level[idx].mean() / denominator)
    low, high = np.percentile(draws, [2.5, 97.5]) if draws else (np.nan, np.nan)
    return float(point), float(low), float(high)


def regimes(daily_price: pd.Series, test_days: pd.DatetimeIndex,
            volatility_threshold: float | None) -> tuple[pd.DataFrame, bool]:
    """Ex-ante regime labels for each test day from daily mean prices up to D-1."""
    price = daily_price.sort_index()
    recent = price.shift(1).rolling(28, min_periods=28).mean()
    before = price.shift(29).rolling(28, min_periods=28).mean()
    change = recent / before - 1
    trend = pd.Series(np.where(change > 0.10, "rising", np.where(change < -0.10, "falling", "stable")),
                      index=price.index).where(change.notna())
    vol = price.shift(1).rolling(28, min_periods=28).std()
    provisional = volatility_threshold is None
    threshold = float(vol.loc[test_days].median()) if provisional else volatility_threshold
    volatility = pd.Series(np.where(vol > threshold, "high", "low"), index=price.index).where(vol.notna())
    labels = pd.DataFrame({"trend": trend, "volatility": volatility}).reindex(test_days)
    return labels, provisional


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--reference", default="chronos2|price_exogenous")
    parser.add_argument("--history-csv", type=Path,
                        help="daily mean prices before the test period: columns day, price")
    parser.add_argument("--isone-smd", nargs="+", type=Path,
                        help="ISO-NE SMD workbooks: the daily mean DA price history is built from them")
    args = parser.parse_args()

    preds = pd.read_csv(args.result_dir / "price_predictions.csv.gz", parse_dates=["day"])
    preds["key"] = preds["model"] + "|" + preds["information_set"].astype(str)
    parts = {key: daily_parts(group) for key, group in preds.groupby("key")}
    if args.reference not in parts:
        raise SystemExit(f"reference {args.reference} not in {sorted(parts)}")
    reference = parts[args.reference]

    rows = []
    for key, part in sorted(parts.items()):
        share, low, high = (np.nan, np.nan, np.nan) if key == args.reference else level_share(part, reference)
        rows.append({"model": key, "mae": part["mae"].mean(), "mse": part["mse"].mean(),
                     "level": part["level"].mean(), "shape": part["shape"].mean(),
                     "level_fraction_of_mse": part["level"].mean() / part["mse"].mean(),
                     "mean_bias": part["bias"].mean(),
                     "gap_level_share": share, "gap_level_share_lo": low, "gap_level_share_hi": high})
    summary = pd.DataFrame(rows).sort_values("mae")

    out = args.result_dir / "decomposition"
    out.mkdir(exist_ok=True)
    summary.round(4).to_csv(out / "level_shape.csv", index=False)

    monthly = pd.DataFrame({key: part["mae"].groupby(part.index.month).mean() for key, part in parts.items()})
    monthly.index.name = "month"
    monthly.round(3).to_csv(out / "mae_by_month.csv")

    actual = preds.drop_duplicates(["day", "hour"]).groupby("day")["actual"].mean()
    threshold = None
    daily_price = actual
    history = None
    if args.isone_smd:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from open_forecast.price import load_isone_price

        hourly = load_isone_price(args.isone_smd).hourly["Price"]
        history = hourly.groupby(hourly.index.normalize()).mean()
    elif args.history_csv:
        history = pd.read_csv(args.history_csv, parse_dates=["day"]).set_index("day")["price"]
    if history is not None:
        history = history[history.index < actual.index.min()]
        daily_price = pd.concat([history, actual])
        hist_vol = history.shift(1).rolling(28, min_periods=28).std()
        threshold = float(hist_vol.median())
    labels, provisional = regimes(daily_price, actual.index, threshold)
    table = []
    for key, part in parts.items():
        joined = part.join(labels)
        for column in ("trend", "volatility"):
            for regime, group in joined.groupby(column):
                table.append({"model": key, "regime_type": column, "regime": regime,
                              "days": len(group), "mae": group["mae"].mean(), "bias": group["bias"].mean()})
    regime_table = pd.DataFrame(table)
    regime_table["threshold"] = "provisional (test-period median)" if provisional else "calibration history"
    regime_table.round(3).to_csv(out / "mae_by_regime.csv", index=False)

    print(summary.round(3).to_string(index=False))
    print(f"\nwritten to {out}/ (level_shape.csv, mae_by_month.csv, mae_by_regime.csv)"
          + ("  [volatility threshold provisional]" if provisional else ""))


if __name__ == "__main__":
    main()
