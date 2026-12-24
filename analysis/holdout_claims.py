"""Claims C2 and C3 on the 2026 holdout (PROTOCOL.md): per history x weather cell, the
difference in pooled RMSE (trained - zero-shot) on the shared origins 09:00 and 21:00,
with a 7-day moving-block bootstrap CI (2,000 resamples), as in analysis/breakeven.py.

    python analysis/holdout_claims.py results/v6/holdout2026/rule/manifest_hgb.csv --out ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from breakeven import BLOCK_DAYS, RESAMPLES, block_weights, daily_sums  # noqa: E402
from switch_rule import read_predictions  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--origin-hours", type=int, nargs="+", default=[9, 21])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = []
    for cell in pd.read_csv(args.manifest).itertuples():
        t = read_predictions(cell.trained_path, cell.trained_model)
        z = read_predictions(cell.zero_shot_path, cell.zero_shot_model)
        both = t.join(z["predicted"].rename("zero"), how="inner").reset_index()
        both = both[both["forecast_origin"].dt.hour.isin(args.origin_hours)]
        frames = {k: both.assign(predicted=both[c])[["forecast_origin", "zone", "actual", "predicted"]]
                  for k, c in (("trained", "predicted"), ("zero", "zero"))}
        sums = {k: daily_sums(v).sort_index() for k, v in frames.items()}
        rmse = {k: float(np.sqrt(s["sse"].sum() / s["n"].sum())) for k, s in sums.items()}
        rng = np.random.default_rng(args.seed)
        n = len(sums["trained"])
        diff = []
        for _ in range(RESAMPLES):
            w = block_weights(n, rng, BLOCK_DAYS)
            r = {k: np.sqrt((w * s["sse"].to_numpy()).sum() / (w * s["n"].to_numpy()).sum()) for k, s in sums.items()}
            diff.append(r["trained"] - r["zero"])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append({"history_days": cell.history_days, "test_weather": cell.test_weather,
                     "trained": round(rmse["trained"], 2), "zero_shot": round(rmse["zero"], 2),
                     "diff": round(rmse["trained"] - rmse["zero"], 2), "lo": round(lo, 2), "hi": round(hi, 2)})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
