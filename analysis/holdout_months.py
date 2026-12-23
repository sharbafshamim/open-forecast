"""Which 2026 windows and days enter the holdout (PROTOCOL.md, Freeze record).

Mechanical rule, fixed before the 2026 file is opened:

* a load window (28 days from a listed 2026 start) is kept only if the file has
  every hour from its start to 28 days + 24 h later, with no missing load or
  weather in any zone; otherwise it is removed from the holdout configs, never
  replaced by another window;
* the price test runs from 2026-01-01 to the last day whose 24 hours, and all
  hours before it, are complete.

The script reports completeness only (hour counts and dates), never load or price
values, and writes the result into the holdout configs, so that the commit made
after the tag changes nothing but these fields.

    python analysis/holdout_months.py data/raw/isone/2026_smd_hourly.xlsx --out results/v6/holdout2026/months.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from open_forecast.isone import ZONES, load_isone_smd  # noqa: E402

LOAD_CONFIGS = ["configs/isone_holdout2026.yaml", "configs/isone_holdout2026_fm.yaml",
                "configs/isone_holdout2026_lstm.yaml"]
PRICE_CONFIGS = ["configs/isone_price_holdout2026.yaml", "configs/isone_price_holdout2026_observed.yaml"]
WINDOW_DAYS, HORIZON_HOURS = 28, 24


def complete_hours(path: str) -> pd.DatetimeIndex:
    """Hours with load, dry bulb and dew point present in every zone."""
    hourly, _ = load_isone_smd([path], ZONES)
    ok = hourly.notna().all(axis=1)
    return hourly.index[ok.to_numpy()]


def last_complete_price_day(path: str, year: int) -> pd.Timestamp:
    """Last day D such that every day from Jan 1 to D has a DA LMP for each hour
    the day has (23-25 on DST days), from the ISO NE CA sheet."""
    sheet = pd.read_excel(path, sheet_name="ISO NE CA", usecols=["Date", "Hr_End", "DA_LMP"])
    sheet["Date"] = pd.to_datetime(sheet["Date"]).dt.normalize()
    per_day = sheet.dropna(subset=["DA_LMP"]).groupby("Date").size()
    day = pd.Timestamp(f"{year}-01-01")
    last = None
    while per_day.get(day, 0) >= 23:
        last, day = day, day + pd.Timedelta(days=1)
    if last is None:
        raise ValueError("No complete price day in the file.")
    return last


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("smd_2026")
    parser.add_argument("--out", required=True)
    parser.add_argument("--year", type=int, default=2026, help="other years only to test the script")
    parser.add_argument("--dry-run", action="store_true", help="report without editing the configs")
    args = parser.parse_args()

    hours = complete_hours(args.smd_2026)
    year = pd.date_range(f"{args.year}-01-01", f"{args.year}-12-31 23:00", freq="h")
    have = year.isin(hours)
    first_gap = year[~have][0] if (~have).any() else None
    last_day = last_complete_price_day(args.smd_2026, args.year)

    report = {"complete_hours": int(have.sum()), "first_missing_hour": str(first_gap),
              "last_complete_day": str(last_day.date()), "windows": {}}
    for cfg in LOAD_CONFIGS:
        text = Path(cfg).read_text()
        starts = re.findall(r"  - '(2026-\d\d-01)'\n", text)
        if args.year != 2026:
            starts = [s.replace("2026", str(args.year)) for s in starts]
        keep = []
        for s in starts:
            need = pd.date_range(s, pd.Timestamp(s) + pd.Timedelta(days=WINDOW_DAYS, hours=HORIZON_HOURS - 1), freq="h")
            if need.isin(hours).all():
                keep.append(s)
        report["windows"][cfg] = {"listed": starts, "kept": keep}
        if not args.dry_run:
            block = "  test_starts:\n" + "".join(f"  - '{s}'\n" for s in keep)
            text = re.sub(r"  test_starts:\n(  - '2026-\d\d-01'\n)+", block, text)
            Path(cfg).write_text(text)
    if not args.dry_run:
        for cfg in PRICE_CONFIGS:
            text = Path(cfg).read_text()
            Path(cfg).write_text(text.replace("end: 'LAST_COMPLETE_DAY'", f"end: '{last_day.date()}'"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
