#!/usr/bin/env python3
"""Reproduce Figure 6B–D (NaV1.5 IFM–CTD basin landscape and S6 activation gate).

Computes directly from the aligned Amber-relaxed r10 NaV1.5 C-alpha coordinate
tensor (`nav15/dataRMSF/merged/nav15_aligned_ca_coordinates.npy`, n = 3,000;
500 models per cohort across WT/QQQ x vanilla/50% v1/50% v2):
  - Panel B: Joint F/Q1486-N1659 (construct 1170-1343) vs. M1498-F1855
    (construct 1182-1539) C-alpha conformational landscape (IFM-bound/CTD-released
    vs. IFM-unbound/CTD-held basins; 2,998/3,000 clean two-basin partition).
  - Panel C: Opposing intracellular S6 activation gate dimensions DI-DIII
    (M414-I1470; construct 415-1154) vs. DII-DIV (A936-I1771; construct 742-1455).
  - Panel D: Gate spans plotted directly against F/Q1486-N1659 separation,
    confirming no concerted gate opening upon IFM release.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from shared import data_access

OUT_DIR = Path(os.environ.get("VGIC_FIG_OUT_DIR", str(REPO / "docs" / "figures")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "svg.fonttype": "none",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.95,
})

# Construct residue indices (1-based) -> canonical human SCN5A
RES_IFM = 1170   # F/Q1486
RES_N1659 = 1343 # N1659 (DIV pocket)
RES_M1498 = 1182 # M1498 (III-IV linker)
RES_F1855 = 1539 # F1855 (CTD)
RES_DI = 415     # M414
RES_DII = 742    # A936
RES_DIII = 1154  # I1470
RES_DIV = 1455   # I1771

COHORT_ORDER = [
    ("wt_vanilla", "WT | vanilla", "#B995CA"),
    ("wt_masked", "WT | 50% mask v1", "#7F4D96"),
    ("wt_masked_v2", "WT | 50% mask v2", "#4E2B62"),
    ("qqq_vanilla", "QQQ | vanilla", "#B995CA"),
    ("qqq_masked", "QQQ | 50% mask v1", "#7F4D96"),
    ("qqq_masked_v2", "QQQ | 50% mask v2", "#4E2B62"),
]


def _select_cohort(df: pd.DataFrame, col: str, cid: str) -> pd.DataFrame:
    """Exact case-insensitive match on cohort identifier (avoids 'wt_masked' matching 'wt_masked_v2')."""
    return df[df[col].astype(str).str.strip().str.lower() == cid.lower()]


def load_nav15_fig6_table() -> pd.DataFrame:
    coords_p = data_access.resolve("nav15/dataRMSF/merged/nav15_aligned_ca_coordinates.npy")
    meta_p = data_access.resolve("nav15/dataRMSF/merged/nav15_alignment_metadata.csv")
    res_p = data_access.resolve("nav15/dataRMSF/merged/nav15_raw_residue_numbers.npy")

    coords = np.load(coords_p)
    meta = pd.read_csv(meta_p)
    res_nums = np.load(res_p)
    idx_map = {int(r): int(i) for i, r in enumerate(res_nums)}

    def dist(r1: int, r2: int) -> np.ndarray:
        return np.linalg.norm(coords[:, idx_map[r1], :] - coords[:, idx_map[r2], :], axis=1)

    df = meta.copy()
    df["d_ifm_n1659"] = dist(RES_IFM, RES_N1659)
    df["d_m1498_f1855"] = dist(RES_M1498, RES_F1855)
    df["d_di_diii"] = dist(RES_DI, RES_DIII)
    df["d_dii_div"] = dist(RES_DII, RES_DIV)
    df["d_gate_mean"] = 0.5 * (df["d_di_diii"] + df["d_dii_div"])
    df["ifm_bound_1d"] = df["d_ifm_n1659"] < 18.95
    df["ifm_bound_2d"] = (df["d_ifm_n1659"] < 18.95) & (df["d_m1498_f1855"] >= 14.90)
    df["ctd_held_2d"] = (df["d_ifm_n1659"] >= 18.95) & (df["d_m1498_f1855"] < 14.90)
    return df


def build_figure(df: pd.DataFrame) -> None:
    # Determine cohort column name cleanly
    col = next(c for c in ("group_id", "cohort_id", "cohort", "dataset") if c in df.columns)

    fig = plt.figure(figsize=(13.5, 10.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 1.15], hspace=0.40, wspace=0.28)

    # Panel B: 2x3 IFM-CTD basin scatter
    for idx, (cid, title, color) in enumerate(COHORT_ORDER):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        sub = _select_cohort(df, col, cid)
        ax.scatter(sub["d_ifm_n1659"], sub["d_m1498_f1855"], s=14, alpha=0.55, color=color, edgecolors="none")
        ax.axvline(18.95, color="#94A3B8", ls="--", lw=0.9)
        ax.axhline(14.90, color="#94A3B8", ls="--", lw=0.9)
        n_b = int(sub["ifm_bound_1d"].sum())
        ax.text(0.04, 0.06, f"Bound: {n_b}/{len(sub)} ({100*n_b/max(1,len(sub)):.1f}%)",
                transform=ax.transAxes, fontsize=8.5, fontweight="bold")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlim(5, 35); ax.set_ylim(5, 33)
        if idx % 3 == 0:
            ax.set_ylabel("M1498–F1855 Cα (Å)", fontsize=9.5)
        if idx >= 3:
            ax.set_xlabel("F/Q1486–N1659 Cα (Å)", fontsize=9.5)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel C: WT & QQQ opposing S6 gate scatter
    for j, bg in enumerate(("wt", "qqq")):
        ax = fig.add_subplot(gs[2, j])
        for cid, title, color in COHORT_ORDER:
            if not cid.startswith(f"{bg}_"):
                continue
            sub = _select_cohort(df, col, cid)
            ax.scatter(sub["d_di_diii"], sub["d_dii_div"], s=12, alpha=0.42, color=color, label=title, edgecolors="none")
        ax.plot([12.5, 17.5], [12.5, 17.5], color="#94A3B8", ls="--", lw=0.9)
        ax.set_xlim(12.5, 17.5); ax.set_ylim(13.0, 21.2)
        ax.set_xlabel("DI–DIII: M414–I1470 Cα (Å)", fontsize=9.5)
        if j == 0:
            ax.set_ylabel("DII–DIV: A936–I1771 Cα (Å)", fontsize=9.5)
        ax.set_title(f"{bg.upper()} activation gate", fontsize=10, fontweight="bold")
        ax.legend(fontsize=7.5, frameon=False)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel D: IFM separation vs gate spans
    axD = fig.add_subplot(gs[2, 2])
    wt_v = _select_cohort(df, col, "wt_vanilla")
    axD.scatter(wt_v["d_ifm_n1659"], wt_v["d_di_diii"], s=12, alpha=0.45, color="#9B1B30", label="DI–DIII (WT van)")
    axD.scatter(wt_v["d_ifm_n1659"], wt_v["d_dii_div"], s=12, alpha=0.45, color="#C48A12", label="DII–DIV (WT van)")
    axD.axvline(18.95, color="#94A3B8", ls="--", lw=0.9)
    axD.set_xlabel("F/Q1486–N1659 Cα (Å)", fontsize=9.5)
    axD.set_ylabel("Opposing S6 span (Å)", fontsize=9.5)
    axD.set_title("IFM–gate coupling (WT vanilla)", fontsize=10, fontweight="bold")
    axD.legend(fontsize=8, frameon=False)
    axD.spines["top"].set_visible(False); axD.spines["right"].set_visible(False)

    out_png = OUT_DIR / "Figure_6_BD_reproduced.png"
    fig.savefig(out_png, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


def main() -> None:
    df = load_nav15_fig6_table()
    col = next(c for c in ("group_id", "cohort_id", "cohort", "dataset") if c in df.columns)
    two_basin = int((df["ifm_bound_2d"] | df["ctd_held_2d"]).sum())
    print(f"Total models: {len(df)} | Strict 2-basin partition: {two_basin}/{len(df)}")
    for cid, label, _ in COHORT_ORDER:
        sub = _select_cohort(df, col, cid)
        r_gate = spearmanr(sub["d_di_diii"], sub["d_dii_div"]).statistic
        r_di = spearmanr(sub["d_ifm_n1659"], sub["d_di_diii"]).statistic
        r_dii = spearmanr(sub["d_ifm_n1659"], sub["d_dii_div"]).statistic
        print(
            f"  {label:18s}: n={len(sub)} | bound(1D)={int(sub['ifm_bound_1d'].sum())} "
            f"| bound(2D)={int(sub['ifm_bound_2d'].sum())} | DI-DIII={sub['d_di_diii'].median():.2f} "
            f"| DII-DIV={sub['d_dii_div'].median():.2f} | rho(DI,DII)={r_gate:+.2f} "
            f"| rho(IFM,DI)={r_di:+.2f} | rho(IFM,DII)={r_dii:+.2f}"
        )
    build_figure(df)


if __name__ == "__main__":
    main()
