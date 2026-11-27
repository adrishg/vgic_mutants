#!/usr/bin/env python3
"""Merge per-model OpenMM relaxation JSONs into master summary CSV and diagnostic tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    records = []
    for p in sorted(args.out_dir.rglob("metrics/*.json")):
        with p.open("r", encoding="utf-8") as fh:
            records.append(json.load(fh))

    if not records:
        raise SystemExit(f"No metrics JSON files found under {args.out_dir}")

    df = pd.DataFrame(records).sort_values(["relax_mode", "task_index"]).reset_index(drop=True)
    df["delta_r406_sc_t1531"] = df["post_r406_sc_t1531"] - df["pre_r406_sc_t1531"]
    df["delta_ca_406_1531"] = df["post_ca_406_1531"] - df["pre_ca_406_1531"]
    df["delta_ca_406_1528"] = df["post_ca_406_1528"] - df["pre_ca_406_1528"]
    df["delta_di_div_ca"] = df["post_di_div_ca_mean"] - df["pre_di_div_ca_mean"]
    df["pre_valid_ge2A"] = (df["pre_r406_sc_min_divs6"] >= 2.0).astype(float)
    df["post_valid_ge2A"] = (df["post_r406_sc_min_divs6"] >= 2.0).astype(float)
    df["pre_sb_d1528_lt4"] = (df["pre_r406_sb_d1528"] < 4.0).astype(float)
    df["post_sb_d1528_lt4"] = (df["post_r406_sb_d1528"] < 4.0).astype(float)
    df["pre_sb_d1533_lt4"] = (df["pre_r406_sb_d1533"] < 4.0).astype(float)
    df["post_sb_d1533_lt4"] = (df["post_r406_sb_d1533"] < 4.0).astype(float)

    master_csv = args.out_dir / "g406r_relaxation_master.csv"
    df.to_csv(master_csv, index=False)
    print(f"Merged {len(df)} records -> {master_csv}\n")

    summary = df.groupby(["relax_mode", "protocol", "stratum"]).agg(
        n=("task_index", "count"),
        pre_valid_pct=("pre_valid_ge2A", lambda s: 100 * s.mean()),
        post_valid_pct=("post_valid_ge2A", lambda s: 100 * s.mean()),
        pre_t1531_med=("pre_r406_sc_t1531", "median"),
        post_t1531_med=("post_r406_sc_t1531", "median"),
        d_ca_406_1531_med=("delta_ca_406_1531", "median"),
        loc_ca_rmsd_med=("local_dis6_divs6_ca_rmsd_A", "median"),
        pre_sb_1528_pct=("pre_sb_d1528_lt4", lambda s: 100 * s.mean()),
        post_sb_1528_pct=("post_sb_d1528_lt4", lambda s: 100 * s.mean()),
        pre_sb_1533_pct=("pre_sb_d1533_lt4", lambda s: 100 * s.mean()),
        post_sb_1533_pct=("post_sb_d1533_lt4", lambda s: 100 * s.mean()),
    ).reset_index()

    sum_csv = args.out_dir / "g406r_relaxation_by_stratum.csv"
    summary.to_csv(sum_csv, index=False)
    print(summary.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
