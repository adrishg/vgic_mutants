#!/usr/bin/env python3
"""Reproduce Supplementary Figure S9 (CaV1.2 G402S DIV-S6-aligned rigid-body hinge pivot).

Computes r10 seed-balanced mean C-alpha shifts (with 10,000-replicate unpaired
whole-seed cluster-bootstrap 95% CIs) across DI-S6 position 402 to DIV-S6
residues F1519-R1532 relative to WT vanilla, and per-network centroids (M1-M5).

Uses ``shared.data_access`` (default ``VGIC_PROTOCOL_SET=relaxed_50pct`` for
ColabFold Amber-relaxed r10 endpoints; set ``VGIC_PROTOCOL_SET=unrelaxed`` to
reproduce the unrelaxed r10 Supplementary Figure S9 caption values).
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
from shared.plotting import CAV12_PALETTE

OUT_DIR = Path(os.environ.get("VGIC_SUPP_OUT_DIR", str(REPO / "docs" / "figures" / "supplementary")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "svg.fonttype": "none",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.95,
})

PARTNERS = [
    "PHE1519", "VAL1520", "ALA1521", "VAL1522", "ILE1523", "MET1524",
    "ASP1525", "ASN1526", "PHE1527", "ASP1528", "TYR1529", "LEU1530",
    "THR1531", "ARG1532",
]


def _seed_col(df: pd.DataFrame) -> np.ndarray:
    return df["pdb_file"].str.extract(r"seed_(\d+)")[0].astype(int).to_numpy()


def _model_col(df: pd.DataFrame) -> np.ndarray:
    return df["pdb_file"].str.extract(r"model_(\d+)")[0].astype(int).to_numpy()


def _boot_diff_mean(vals_b: np.ndarray, seeds_b: np.ndarray, vals_a: np.ndarray, seeds_a: np.ndarray, n_boot: int = 10000, rng_seed: int = 20261124):
    sb_u = np.unique(seeds_b)
    sa_u = np.unique(seeds_a)
    mb = np.array([vals_b[seeds_b == s].mean() for s in sb_u])
    ma = np.array([vals_a[seeds_a == s].mean() for s in sa_u])
    est = float(mb.mean() - ma.mean())
    rng = np.random.default_rng(rng_seed)
    ib = rng.integers(0, len(mb), size=(n_boot, len(mb)))
    ia = rng.integers(0, len(ma), size=(n_boot, len(ma)))
    diffs = mb[ib].mean(axis=1) - ma[ia].mean(axis=1)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return est, float(lo), float(hi)


def _filter_r10(df: pd.DataFrame) -> pd.DataFrame:
    rec = df["pdb_file"].str.extract(r"\.r(\d+)\.pdb$")[0].astype(float)
    if (rec == 10).any():
        return df.loc[rec == 10].copy()
    return df.copy()


def _merge_extra_if_needed(df: pd.DataFrame, extra_rel: str, required_col: str) -> pd.DataFrame:
    if required_col in df.columns:
        return df
    extra_df = pd.read_csv(data_access.resolve(extra_rel))
    new_cols = [c for c in extra_df.columns if c not in df.columns]
    if not new_cols:
        return df
    return df.merge(extra_df[["pdb_file"] + new_cols], on="pdb_file", how="left")


def main() -> None:
    wt_v = pd.read_csv(data_access.resolve("cav12/dataDistances/26-02-10_Cav12_wt_vanillaAF2_distances_all_ok_rmsd_3A.csv"))
    g402_v = pd.read_csv(data_access.resolve("cav12/dataDistances/26-02-10_Cav12_g402s_vanillaAF2_distances_all_ok_rmsd_3A.csv"))
    g402_m = pd.read_csv(data_access.resolve("cav12/dataDistances/26-11-10_Cav12_g402s_masked_v3_50pct_AF2_distances_all_ok_rmsd_3A.csv"))
    g402_m = _merge_extra_if_needed(
        g402_m,
        "cav12/dataDistances/26-11-10_Cav12_g402s_masked_v3_50pct_AF2_distances_extra_all_ok_rmsd_3A.csv",
        "CA_SER402_CA-PHE1519_CA",
    )

    wt_r10 = _filter_r10(wt_v)
    gv_r10 = _filter_r10(g402_v)
    gm_r10 = _filter_r10(g402_m)

    xs = np.arange(len(PARTNERS))
    est_v, lo_v, hi_v = [], [], []
    est_m, lo_m, hi_m = [], [], []
    for pi, p in enumerate(PARTNERS):
        c_wt = f"CA_GLY402_CA-{p}_CA"
        c_mt = f"CA_SER402_CA-{p}_CA"
        ev, lv, hv = _boot_diff_mean(gv_r10[c_mt].to_numpy(float), _seed_col(gv_r10), wt_r10[c_wt].to_numpy(float), _seed_col(wt_r10), rng_seed=100 + pi)
        em, lm, hm = _boot_diff_mean(gm_r10[c_mt].to_numpy(float), _seed_col(gm_r10), wt_r10[c_wt].to_numpy(float), _seed_col(wt_r10), rng_seed=200 + pi)
        est_v.append(ev); lo_v.append(lv); hi_v.append(hv)
        est_m.append(em); lo_m.append(lm); hi_m.append(hm)

    fig, (axB, axC) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axB.axhline(0, color="#666666", ls="--", lw=1.0)
    axB.axvspan(2.6, 4.4, color="#FFF3D6", alpha=0.8, label="Stationary hinge (V1522–I1523)")
    axB.plot(xs, est_v, color=CAV12_PALETTE["G402S_VAN"], ls="--", marker="o", ms=5, label="G402S | vanilla − WT | vanilla")
    axB.fill_between(xs, lo_v, hi_v, color=CAV12_PALETTE["G402S_VAN"], alpha=0.18)
    axB.plot(xs, est_m, color=CAV12_PALETTE["G402S_HM"], lw=2.0, marker="s", ms=5.5, label="G402S | masked − WT | vanilla")
    axB.fill_between(xs, lo_m, hi_m, color=CAV12_PALETTE["G402S_HM"], alpha=0.22)
    axB.set_xticks(xs); axB.set_xticklabels([p[0] + p[3:] for p in PARTNERS], rotation=45, ha="right", fontsize=8.5)
    axB.set_ylabel("r10 seed-balanced mean ΔCα (Å)", fontsize=10)
    axB.set_title("B. DI-S6/DIV-S6 spatial hinge shift profile", fontsize=11, fontweight="bold")
    axB.legend(fontsize=8.2, frameon=False)
    axB.spines["top"].set_visible(False); axB.spines["right"].set_visible(False)

    # Panel C: Per-network (M1-M5) seesaw centroids (402-V1520 vs 402-D1528)
    for m in range(1, 6):
        w_m = wt_r10[_model_col(wt_r10) == m]
        v_m = gv_r10[_model_col(gv_r10) == m]
        k_m = gm_r10[_model_col(gm_r10) == m]
        xw, yw = w_m["CA_GLY402_CA-VAL1520_CA"].mean(), w_m["CA_GLY402_CA-ASP1528_CA"].mean()
        xv, yv = v_m["CA_SER402_CA-VAL1520_CA"].mean(), v_m["CA_SER402_CA-ASP1528_CA"].mean()
        xk, yk = k_m["CA_SER402_CA-VAL1520_CA"].mean(), k_m["CA_SER402_CA-ASP1528_CA"].mean()
        axC.scatter([xw], [yw], marker="s", s=55, color="#8C7E6A", edgecolor="#333333", zorder=4, label=("WT vanilla (M1–M5)" if m == 1 else None))
        axC.annotate("", xy=(xk, yk), xytext=(xv, yv), arrowprops=dict(arrowstyle="->", color=CAV12_PALETTE["G402S_HM"], lw=1.6))
        axC.text(xk - 0.05, yk + 0.05, f"M{m}", fontsize=8.5, fontweight="bold", color=CAV12_PALETTE["G402S_HM"])
    axC.set_xlabel("Upper pore 402–V1520 Cα (Å)", fontsize=10)
    axC.set_ylabel("Cytosolic 402–D1528 Cα (Å)", fontsize=10)
    axC.set_title("C. Network-consistent seesaw pivot (M1–M5)", fontsize=11, fontweight="bold")
    axC.legend(fontsize=8.5, frameon=False)
    axC.spines["top"].set_visible(False); axC.spines["right"].set_visible(False)

    out_png = OUT_DIR / "Supplementary_Figure_S9_reproduced.png"
    fig.savefig(out_png, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
