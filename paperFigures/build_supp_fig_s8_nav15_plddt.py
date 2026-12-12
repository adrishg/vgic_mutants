#!/usr/bin/env python3
"""Reproduce Supplementary Figure S8 (NaV1.5 per-residue C-alpha pLDDT profiles).

Reads per-residue pLDDT / profile summaries directly via `shared.data_access`
across WT and QQQ NaV1.5 ensembles under vanilla, 50% targeted masking (v1/v2),
and optional 100% deterministic masking comparators.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from shared import data_access

OUT_DIR = Path(os.environ.get("VGIC_SUPP_OUT_DIR", str(REPO / "docs" / "figures" / "supplementary")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "svg.fonttype": "none",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.95,
})


def main() -> None:
    prof_p = data_access.resolve("nav15/dataRMSF/profiles/nav15_all_models_per_residue_profiles.csv")
    df = pd.read_csv(prof_p)
    plddt_col = next((c for c in df.columns if "plddt" in c.lower() and "med" in c.lower()), None)
    if plddt_col is None:
        plddt_col = next((c for c in df.columns if "plddt" in c.lower()), None)
    if plddt_col is None:
        print(f"No pLDDT column found in {prof_p.name}; columns={list(df.columns)[:12]}")
        return

    res_col = next(c for c in ("raw_residue_number", "residue_number", "residue", "resnum") if c in df.columns)
    grp_col = next(c for c in ("group_id", "cohort_id", "cohort", "dataset") if c in df.columns)

    fig, axes = plt.subplots(2, 1, figsize=(12.0, 6.8), sharex=True, sharey=True)
    specs = [
        (axes[0], "wt", "WT NaV1.5 per-residue Cα pLDDT"),
        (axes[1], "qqq", "QQQ NaV1.5 per-residue Cα pLDDT"),
    ]
    colors = {"vanilla": "#B995CA", "v1": "#7F4D96", "v2": "#4E2B62", "100": "#9B1B30"}
    for ax, bg, title in specs:
        sub_bg = df[df[grp_col].str.lower().str.contains(bg, na=False)]
        for gname, gdf in sub_bg.groupby(grp_col):
            gdf = gdf.sort_values(res_col)
            col = next((v for k, v in colors.items() if k in gname.lower()), "#555555")
            ax.plot(gdf[res_col], gdf[plddt_col], lw=1.2, color=col, label=gname)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Median Cα pLDDT", fontsize=10)
        ax.legend(fontsize=8, frameon=False, ncol=3)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[1].set_xlabel("NaV1.5C construct residue index", fontsize=10)
    out_png = OUT_DIR / "Supplementary_Figure_S8.png"
    fig.savefig(out_png, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
