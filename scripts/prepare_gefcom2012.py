"""Build data/raw/gefcom2012/gefcom2012_system.csv (PROTOCOL.md, addendum A3).

Source: the GEFCom2012 load track as distributed in the tscompdata R package
(github.com/robjhyndman/tscompdata, data/gefcom2012_load.rda and
data/gefcom2012_temp.rda, commit 668b345). Hourly from 2004-01-01 01:00 (hour
ending 1) to 2008-06-30 06:00; the 8 weeks withheld by the competition stay NaN.

    git clone --depth 1 https://github.com/robjhyndman/tscompdata /tmp/tscompdata
    pip install rdata
    python scripts/prepare_gefcom2012.py /tmp/tscompdata/data
"""
from __future__ import annotations

import argparse
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "gefcom2012"
SHA256 = {"gefcom2012_load.rda": "98e7f656466fbfcba8f6d19b1b8129c5c82167e93fe497e70f4a93896c907ddb",
          "gefcom2012_temp.rda": "37c1934db0a491fada729b1e265eb27e81a485ee11b66872e171812335d5840b"}


def main() -> None:
    import rdata

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="tscompdata/data")
    args = parser.parse_args()
    series = {}
    for name, prefix in (("load", "Z"), ("temp", "T")):
        path = args.folder / f"gefcom2012_{name}.rda"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != SHA256[path.name]:
            raise ValueError(f"{path.name}: sha256 {digest} differs from the one fixed in the protocol")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = rdata.conversion.convert(rdata.parser.parse_file(path))[f"gefcom2012_{name}"]
        for key, values in data.items():
            series[f"{prefix}{int(key):02d}"] = np.asarray(values, dtype=float)
    n = {len(v) for v in series.values()}
    if n != {39414}:
        raise ValueError(f"unexpected lengths {n}")
    index = pd.date_range("2004-01-01 01:00", periods=39414, freq="h")
    frame = pd.DataFrame(series, index=index)
    out = pd.DataFrame({"SYS": frame.filter(like="Z").sum(axis=1, min_count=20),
                        "SYS_Temp": frame.filter(like="T").mean(axis=1)})
    out.insert(0, "DateTime", out.index.strftime("%m/%d/%Y %H:%M"))
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "gefcom2012_system.csv", index=False)
    print(f"wrote {OUT / 'gefcom2012_system.csv'}: {out['SYS'].isna().sum()} missing load hours")


if __name__ == "__main__":
    main()
