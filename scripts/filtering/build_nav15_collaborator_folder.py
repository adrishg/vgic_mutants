#!/usr/bin/env python3
"""Assemble the Nav1.5 filter-chain verdict tables into one folder to hand to a collaborator.

The chain writes one CSV per model set, with WT and QQQ in the same file. A collaborator who
works on a single cohort should not have to filter a column to find it, so this splits each
set into one file per condition and writes a README next to them.

Naming scheme, applied uniformly:

    nav15_<protocol>_<condition>_filter_verdicts_<date>.csv

so the filename alone says channel, protocol, condition and what the file holds.

The CSVs are not versioned - this repository's .gitignore keeps data out by policy - so the
folder this builds is the deliverable: real files to attach or copy.

Usage:
    python scripts/filtering/build_nav15_collaborator_folder.py [--source DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "analysis" / "filter_chain" / "nav15"
DATE = "2026-11-24"
OUT = SOURCE / f"nav15_filter_verdicts_for_collaborator_{DATE}"

# The Kv2.1-only form of the pore-VSD check. It is not implemented-but-silent: Nav1.5 is declared
# interface_qc = False in filter_stats/channels.py, and the 24 distance columns it reads (LYS429,
# GLU425, LYS422 against ASN181, VAL184, per chain) name Kv2.1 residues on four separate chains.
# The Kv2.1 distance tables carry 48 columns matching those residues; the Nav1.5 tables carry none,
# because Nav1.5 is a single-chain pseudo-tetramer. So the two measurement columns are empty and
# the verdict column reads not_applicable in all 3,000 rows, by construction. Carrying three such
# columns into a file an outside collaborator is asked to trust buys nothing, so they come out of
# the collaborator copies; the chain's own CSVs keep them, since there the same table also holds
# Kv2.1 cohorts where the check does fire.
DROP = ["pore_vsd_published_max_A", "pore_vsd_published_cutoff_A", "pore_vsd_published_result"]

PROTOCOLS = ["vanilla", "masked_v1", "masked_v2"]
CONDITIONS = ["WT", "QQQ"]
# The folder's own README is written for someone outside this project; it is kept in the repo
# (where it is versioned) and copied in, so the folder can be rebuilt from scratch at any time.
README_SOURCE = "COLLABORATOR_README.md"


def split_one(source: Path, out: Path, protocol: str) -> list[tuple[str, int, int]]:
    """Write one CSV per condition for a model set; returns (filename, rows, passed) per file."""
    table = pd.read_csv(source / f"nav15_{protocol}_filter_verdicts.csv")
    missing = [c for c in CONDITIONS if c not in set(table["condition"])]
    if missing:
        raise SystemExit(f"nav15_{protocol}_filter_verdicts.csv has no rows for {missing}")
    table = table.drop(columns=[c for c in DROP if c in table.columns])
    # removed_by / removed_because are empty exactly when a prediction passed, so a cohort that
    # lost nothing leaves them blank throughout; that is the answer, not a gap.
    expected_blank = {"removed_by", "removed_because"}
    still_empty = [c for c in table.columns if c not in expected_blank and table[c].isna().all()]
    if still_empty:
        raise SystemExit(f"nav15_{protocol}_filter_verdicts.csv has columns empty in every row that "
                         f"this script does not account for: {still_empty}")
    written = []
    for condition in CONDITIONS:
        rows = table[table["condition"] == condition]
        name = f"nav15_{protocol}_{condition}_filter_verdicts_{DATE}.csv"
        rows.to_csv(out / name, index=False)
        written.append((name, len(rows), int((rows["status"] == "passed").sum())))
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=SOURCE, help="folder holding the three verdict CSVs")
    ap.add_argument("--out", type=Path, default=OUT, help="folder to build")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    written = []
    for protocol in PROTOCOLS:
        written += split_one(args.source, args.out, protocol)
    readme = args.source / README_SOURCE
    if not readme.exists():
        raise SystemExit(f"{readme} is missing; the folder would go out without its explanation")
    shutil.copy2(readme, args.out / "README.md")

    print(f"folder: {args.out}")
    for name, rows, passed in written:
        print(f"  {name}  {rows} predictions, {passed} passed, {rows - passed} removed")


if __name__ == "__main__":
    main()
