"""Cell manifests for analysis/switch_rule.py (H6').

One row per (history, test weather): trained model under observed training
weather against the zero-shot model. The zero-shot run ``fm_h730`` stands for
every history of at least 22 days (context min(512 h, history)), ``fm_h14`` for 14.

    python analysis/rule_manifest.py --root results/v6/factorial --out results/v6/factorial/rule
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HISTORIES = [14, 30, 91, 182, 365, 730]
WEATHERS = ["observed", "lead2"]
FAMILIES = {"hgb": ("trees", "hist_gradient_boosting", ":weather_time_history"), "lstm": ("lstm", "lstm", "")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--zero-shot", default="chronos2")
    parser.add_argument("--zero-shot-dir", default="fm", help="run folders <dir>_h730 and <dir>_h14")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suffix", default="", help="appended to the file names, e.g. _2025")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for family, (sub, model, mode) in FAMILIES.items():
        rows = []
        for h in HISTORIES:
            folder = args.root / f"h{h}_train-observed" / sub
            seeds = sorted(folder.glob("seed_*"))
            path = ";".join(str(s) for s in seeds) if seeds else str(folder)
            for w in WEATHERS:
                tag = "" if w == "observed" else f"@{w}"
                rows.append({"history_days": h, "test_weather": w, "trained_path": path,
                             "trained_model": f"{model}{tag}{mode}",
                             "zero_shot_path": str(args.root / f"{args.zero_shot_dir}_h{14 if h == 14 else 730}"),
                             "zero_shot_model": f"{args.zero_shot}{tag}"})
        pd.DataFrame(rows).to_csv(args.out / f"manifest_{family}{args.suffix}.csv", index=False)
        print(f"wrote {args.out / f'manifest_{family}{args.suffix}.csv'}")


if __name__ == "__main__":
    main()
