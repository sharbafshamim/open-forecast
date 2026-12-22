"""Synthetic test weathers for the weather-quality axis (v6, PROTOCOL.md).

Real archived forecasts span only weather MAE 1.5 to 3.5 degF over the 2025
test hours, too narrow to estimate the RQ5 weather slope. This script adds
autocorrelated Gaussian noise to the OBSERVED SMD weather so that each zone's
dry-bulb MAE equals a target w (degF); dew point gets noise scaled by the ratio
of dew-point to dry-bulb MAE of the lead-2 forecasts (1.07). Errors of real
forecasts persist for hours, so the noise is AR(1) with lag-1 correlation rho.
Each target uses its own seed; zones draw independent noise.

These are labelled synthetic everywhere they appear.

Usage:
    python analysis/make_noisy_weather.py --smd data/raw/isone/202{3,4,5}_smd_hourly.xlsx \
        --targets 5 7 --out data/raw/isone
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

DEW_RATIO = 1.07
RHO = 0.95


def ar1_noise(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance AR(1) series of length n."""
    shocks = rng.standard_normal(n) * np.sqrt(1 - rho ** 2)
    out = np.empty(n)
    out[0] = rng.standard_normal()
    for i in range(1, n):
        out[i] = rho * out[i - 1] + shocks[i]
    return out


def noisy(observed: pd.DataFrame, target_mae: float, seed: int, rho: float = RHO) -> pd.DataFrame:
    """Observed weather plus AR(1) noise whose MAE per column equals the target."""
    rng = np.random.default_rng(seed)
    out = observed.copy()
    for column in observed.columns:
        scale = target_mae * (DEW_RATIO if column.endswith("Dew_Point") else 1.0)
        noise = ar1_noise(len(observed), rho, rng)
        noise *= scale / np.abs(noise).mean()          # exact MAE over the whole series
        out[column] = observed[column] + noise
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--smd", nargs="+", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", type=float, default=[5.0, 7.0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from open_forecast.isone import ZONES, load_isone_smd

    hourly, _ = load_isone_smd(args.smd, ZONES)
    weather = [c for c in hourly.columns if c.endswith(("_Dry_Bulb", "_Dew_Point"))]
    for i, target in enumerate(args.targets):
        frame = noisy(hourly[weather], target, seed=1000 + i)
        frame.index.name = "ts"
        path = args.out / f"weather_synthetic_noise_{target:g}F.csv"
        frame.round(2).to_csv(path)
        mae = (frame - hourly[weather]).abs().mean()
        print(f"wrote {path}: dry-bulb MAE {mae.filter(like='Dry_Bulb').mean():.2f}, "
              f"dew-point MAE {mae.filter(like='Dew_Point').mean():.2f} degF")


if __name__ == "__main__":
    main()
