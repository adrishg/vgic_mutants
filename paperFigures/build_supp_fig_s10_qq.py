#!/usr/bin/env python3
"""Build Supplementary Figure S10: Nonparametric Empirical Q-Q Plots and Quantile Shift Functions
across KV2.1, NaV1.5, and CaV1.2 (ColabFold Amber-relaxed r10 ensembles) + export Supplementary Table S8.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from shared import data_access
from shared.plotting import CAV12_PALETTE, KV21_PALETTE, NAV15_PALETTE

_RLX_ENV = os.environ.get("VGIC_RELAXED_DATA_ROOT")
RELAXED = Path(_RLX_ENV).expanduser() if _RLX_ENV else None
OUT_DIR = Path(os.environ.get("VGIC_SUPP_OUT_DIR", str(REPO / "docs" / "figures" / "supplementary")))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_relaxed(rel_path: str) -> Path:
    """Resolve a relaxed r10 table via VGIC_RELAXED_DATA_ROOT or shared.data_access."""
    if RELAXED is not None:
        cand = RELAXED / rel_path
        if cand.is_file():
            return cand
    return data_access.resolve(rel_path)


def apply_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.95,
    })


def canonical_channel_palettes() -> dict[str, dict[str, str]]:
    return {
        "kv21": {
            "WT_vanilla": KV21_PALETTE["WT_VAN"],
            "WT_masked": KV21_PALETTE["WT_HM"],
            "L403A_vanilla": KV21_PALETTE["L403A_VAN"],
            "L403A_masked": KV21_PALETTE["L403A_HM"],
            "F412L_vanilla": KV21_PALETTE["F412L_VAN"],
            "F412L_masked": KV21_PALETTE["F412L_HM"],
        },
        "nav15": {
            "WT_vanilla": NAV15_PALETTE["WT_VAN"],
            "WT_std_mask": NAV15_PALETTE["WT_HM"],
            "WT_res_mask": NAV15_PALETTE["WT_MASKED_V2"],
            "QQQ_vanilla": NAV15_PALETTE["QQQ_VAN"],
            "QQQ_std_mask": NAV15_PALETTE["QQQ_MASKED"],
            "QQQ_res_mask": NAV15_PALETTE["QQQ_MASKED_V2"],
        },
        "cav12": {
            "WT_vanilla": CAV12_PALETTE["WT_VAN"],
            "WT_masked": CAV12_PALETTE["WT_HM"],
            "G402S_vanilla": CAV12_PALETTE["G402S_VAN"],
            "G402S_masked": CAV12_PALETTE["G402S_HM"],
            "G406R_vanilla": CAV12_PALETTE["G406R_VAN"],
            "G406R_masked": CAV12_PALETTE["G406R_HM"],
        },
    }


def _is_light(hex_color: str) -> bool:
    r, g, b = to_rgb(hex_color)
    return (0.299 * r + 0.587 * g + 0.114 * b) > 0.72


def _darken(hex_color: str, factor: float = 0.72) -> tuple[float, float, float]:
    r, g, b = to_rgb(hex_color)
    return (r * factor, g * factor, b * factor)

SEED_RE = re.compile(r"seed_(\d+)")
Q_DENSE = np.linspace(0.05, 0.95, 37)              # smooth empirical Q-Q curve (5th..95th pct)
Q_KEY   = np.array([0.05, 0.25, 0.50, 0.75, 0.95]) # highlighted landmark quantiles on Q-Q
Q_SHIFT = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])  # shift function grid


def extract_seed(df: pd.DataFrame) -> np.ndarray:
    return np.array([int(SEED_RE.search(str(x)).group(1)) for x in df["pdb_file"]], dtype=int)


def boot_quantile_diff_ci(
    vals_a: np.ndarray, seeds_a: np.ndarray,
    vals_b: np.ndarray, seeds_b: np.ndarray,
    qs: np.ndarray, n_boot: int = 2000, rng_seed: int = 20261201,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpaired whole-seed cluster bootstrap 95% CI for quantile differences Q_A(q) - Q_B(q)."""
    est = np.quantile(vals_a, qs) - np.quantile(vals_b, qs)
    ua = np.unique(seeds_a)
    ub = np.unique(seeds_b)
    grp_a = [vals_a[seeds_a == s] for s in ua]
    grp_b = [vals_b[seeds_b == s] for s in ub]
    rng = np.random.default_rng(rng_seed)
    diffs = np.empty((n_boot, len(qs)), dtype=float)
    for b in range(n_boot):
        ia = rng.integers(0, len(ua), size=len(ua))
        ib = rng.integers(0, len(ub), size=len(ub))
        sa = np.concatenate([grp_a[i] for i in ia])
        sb = np.concatenate([grp_b[i] for i in ib])
        diffs[b] = np.quantile(sa, qs) - np.quantile(sb, qs)
    lo = np.quantile(diffs, 0.025, axis=0)
    hi = np.quantile(diffs, 0.975, axis=0)
    return est, lo, hi


def load_kv21_relaxed():
    kd = "kv21/dataDistances"
    specs = [
        ("WT_vanilla",    f"{kd}/26-02-11_Kv2.1_wt_vanillaAF2_distances_all_ok_rmsd_3A_structural_interface_qc.csv",
                          f"{kd}/26-02-11_Kv2.1_wt_vanilla_topology_verdicts.csv"),
        ("WT_masked",     f"{kd}/26-11-20_Kv2.1_wt_masked_common99_50pct_AF2_distances_all_ok_rmsd_3A_structural_interface_qc.csv",
                          f"{kd}/26-11-20_Kv2.1_wt_masked_common99_50pct_topology_verdicts.csv"),
        ("L403A_vanilla", f"{kd}/26-02-11_Kv2.1_l403a_vanillaAF2_distances_all_ok_rmsd_3A_structural_interface_qc.csv",
                          f"{kd}/26-02-11_Kv2.1_l403a_vanilla_topology_verdicts.csv"),
        ("L403A_masked",  f"{kd}/26-11-19_Kv2.1_l403a_masked_common99_50pct_AF2_distances_all_ok_rmsd_3A_structural_interface_qc.csv",
                          f"{kd}/26-11-19_Kv2.1_l403a_masked_common99_50pct_topology_verdicts.csv"),
        ("F412L_vanilla", f"{kd}/26-02-11_Kv2.1_f412l_vanillaAF2_distances_all_ok_rmsd_3A_structural_interface_qc.csv",
                          f"{kd}/26-02-11_Kv2.1_f412l_vanilla_topology_verdicts.csv"),
        ("F412L_masked",  f"{kd}/26-11-20_Kv2.1_f412l_masked_common99_50pct_AF2_distances_all_ok_rmsd_3A_structural_interface_qc.csv",
                          f"{kd}/26-11-20_Kv2.1_f412l_masked_common99_50pct_topology_verdicts.csv"),
    ]
    e423_cols = [f"CA_CA_{c}_GLU425_CA-{c}_ASN181_CA" for c in "ABCD"]
    out = {}
    for key, dp_rel, tp_rel in specs:
        df = pd.read_csv(_resolve_relaxed(dp_rel), low_memory=False)
        vt = pd.read_csv(_resolve_relaxed(tp_rel), low_memory=False)
        pcol = next(c for c in ("pdb_file", "model_file", "pdb", "file", "filename") if c in vt.columns)
        ok_set = set(vt.loc[vt["topology_ok"].astype(bool), pcol].map(lambda x: Path(str(x)).name))
        df = df[df["pdb_file"].map(lambda x: Path(str(x)).name).isin(ok_set)].copy()
        vals = df[e423_cols].apply(pd.to_numeric, errors="coerce").max(axis=1).to_numpy(float)
        seeds = extract_seed(df)
        mask = np.isfinite(vals)
        out[key] = (vals[mask], seeds[mask])
    return out


def load_nav15_relaxed():
    nd = "nav15/dataDistances"
    specs = [
        ("WT_vanilla",   "PHE", f"{nd}/26-07-27_Nav15_wt_vanillaAF2_distances_extra_ifm.csv"),
        ("WT_std_mask",  "PHE", f"{nd}/26-11-10_Nav15_wt_masked_v1_50pct_AF2_distances_extra_ifm.csv"),
        ("WT_res_mask",  "PHE", f"{nd}/26-11-10_Nav15_wt_masked_v2_50pct_AF2_distances_extra_ifm.csv"),
        ("QQQ_vanilla",  "GLN", f"{nd}/26-07-27_Nav15_qqq_vanilla_AF2_distances_extra_ifm.csv"),
        ("QQQ_std_mask", "GLN", f"{nd}/26-11-10_Nav15_qqq_masked_v1_50pct_AF2_distances_extra_ifm.csv"),
        ("QQQ_res_mask", "GLN", f"{nd}/26-11-10_Nav15_qqq_masked_v2_50pct_AF2_distances_extra_ifm.csv"),
    ]
    out = {}
    for key, motif, dp_rel in specs:
        df = pd.read_csv(_resolve_relaxed(dp_rel), low_memory=False)
        col = f"CA_{motif}1170_CA-ASN1343_CA"
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        seeds = extract_seed(df)
        mask = np.isfinite(vals)
        out[key] = (vals[mask], seeds[mask])
    return out


def load_cav12_relaxed():
    cd = "cav12/dataDistances"
    specs = [
        ("WT_vanilla",    "WT",    f"{cd}/26-02-10_Cav12_wt_vanillaAF2_distances_all_ok_rmsd_3A.csv"),
        ("WT_masked",     "WT",    f"{cd}/26-11-10_Cav12_wt_masked_v3_50pct_AF2_distances_all_ok_rmsd_3A.csv"),
        ("G402S_vanilla", "G402S", f"{cd}/26-02-10_Cav12_g402s_vanillaAF2_distances_all_ok_rmsd_3A.csv"),
        ("G402S_masked",  "G402S", f"{cd}/26-11-10_Cav12_g402s_masked_v3_50pct_AF2_distances_all_ok_rmsd_3A.csv"),
        ("G406R_vanilla", "G406R", f"{cd}/26-07-25_Cav1.2_g406r_vanillaAF2_distances_all_ok_rmsd_3A.csv"),
        ("G406R_masked",  "G406R", f"{cd}/26-11-10_Cav12_g406r_masked_v3_50pct_AF2_distances_all_ok_rmsd_3A.csv"),
    ]
    out = {}
    for key, bg, dp_rel in specs:
        df = pd.read_csv(_resolve_relaxed(dp_rel), low_memory=False)
        r402 = "SER402" if (bg == "G402S" and f"CA_SER402_CA-VAL1520_CA" in df.columns) else "GLY402"
        r406 = "ARG406" if (bg == "G406R" and f"CA_ARG406_CA-THR1531_CA" in df.columns) else "GLY406"
        seeds = extract_seed(df)
        out[key] = {
            "V1520": (pd.to_numeric(df[f"CA_{r402}_CA-VAL1520_CA"], errors="coerce").to_numpy(float), seeds),
            "I1523": (pd.to_numeric(df[f"CA_{r402}_CA-ILE1523_CA"], errors="coerce").to_numpy(float), seeds),
            "D1528": (pd.to_numeric(df[f"CA_{r402}_CA-ASP1528_CA"], errors="coerce").to_numpy(float), seeds),
            "T1531": (pd.to_numeric(df[f"CA_{r406}_CA-THR1531_CA"], errors="coerce").to_numpy(float), seeds),
        }
    return out


def style_clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#EEEEEE", lw=0.65, zorder=0)
    ax.tick_params(labelsize=9.0)


def main():
    apply_pub_style()
    pals = canonical_channel_palettes()

    kv = load_kv21_relaxed()
    nv = load_nav15_relaxed()
    cv = load_cav12_relaxed()

    # Export exact nonparametric quantile summary table (Supplementary Table S8)
    rows_tbl = []
    def add_row(ch, cohort, metric, vals):
        q5, q25, q50, q75, q95 = np.quantile(vals, [0.05, 0.25, 0.50, 0.75, 0.95])
        rows_tbl.append({
            "Channel": ch, "Cohort": cohort, "Coordinate": metric, "n": len(vals),
            "Q5": round(float(q5), 2), "Q25": round(float(q25), 2),
            "Median (Q50)": round(float(q50), 2), "Q75": round(float(q75), 2),
            "Q95": round(float(q95), 2), "IQR": round(float(q75 - q25), 2),
        })

    for k, lbl in [("WT_vanilla", "WT | vanilla"), ("WT_masked", "WT | masked"),
                   ("L403A_vanilla", "L403A | vanilla"), ("L403A_masked", "L403A | masked"),
                   ("F412L_vanilla", "F412L | vanilla"), ("F412L_masked", "F412L | masked")]:
        add_row("KV2.1", lbl, "max E423–N179 Cα (Å)", kv[k][0])
    for k, lbl in [("WT_vanilla", "WT | vanilla"), ("WT_std_mask", "WT | 50% v1"),
                   ("WT_res_mask", "WT | 50% v2"), ("QQQ_vanilla", "QQQ | vanilla"),
                   ("QQQ_std_mask", "QQQ | 50% v1"), ("QQQ_res_mask", "QQQ | 50% v2")]:
        add_row("NaV1.5", lbl, "F/Q1486–N1659 Cα (Å)", nv[k][0])
    for k, lbl in [("WT_vanilla", "WT | vanilla"), ("WT_masked", "WT | masked"),
                   ("G402S_vanilla", "G402S | vanilla"), ("G402S_masked", "G402S | masked")]:
        add_row("CaV1.2", lbl, "402–V1520 Cα (Å)", cv[k]["V1520"][0])
        add_row("CaV1.2", lbl, "402–I1523 Cα (Å)", cv[k]["I1523"][0])
        add_row("CaV1.2", lbl, "402–D1528 Cα (Å)", cv[k]["D1528"][0])
    for k, lbl in [("G406R_vanilla", "G406R | vanilla"), ("G406R_masked", "G406R | masked")]:
        add_row("CaV1.2", lbl, "406–T1531 Cα (Å)", cv[k]["T1531"][0])

    tbl_df = pd.DataFrame(rows_tbl)
    tbl_csv = OUT_DIR / "Supplementary_Table_S8_quantiles.csv"
    tbl_df.to_csv(tbl_csv, index=False)
    print(f"Saved quantile table: {tbl_csv} ({len(tbl_df)} rows)")
    print(tbl_df.to_string(index=False))

    # =========================================================================
    # FIGURE: 3 rows x 2 columns (Left: Empirical Q-Q, Right: Quantile Shift Function)
    # =========================================================================
    fig = plt.figure(figsize=(13.6, 14.8), dpi=300, facecolor="white")
    fig.suptitle(
        "Nonparametric quantile diagnostics across VGIC ensembles (ColabFold Amber-relaxed r10; Q5–Q95)",
        fontsize=12.6, fontweight="bold", y=0.985, color="#111111",
    )

    gs = GridSpec(3, 2, figure=fig, hspace=0.46, wspace=0.28,
                  left=0.075, right=0.975, top=0.915, bottom=0.050)

    q_ticks_x = np.arange(len(Q_SHIFT))
    q_tick_lbls = [f"Q{int(round(q*100))}" for q in Q_SHIFT]

    # -------------------------------------------------------------------------
    # ROW A: KV2.1 (Upper-tail / bimodal mode emergence in F412L)
    # -------------------------------------------------------------------------
    axA1 = fig.add_subplot(gs[0, 0])
    axA2 = fig.add_subplot(gs[0, 1])
    style_clean(axA1); style_clean(axA2)
    pk = pals["kv21"]

    axA1.plot([9.5, 16.0], [9.5, 16.0], color="#666666", ls="--", lw=1.1, zorder=1, label="Identity (y = x)")
    axA1.axhline(13.36, color="#C62828", ls="-.", lw=0.95, alpha=0.75, zorder=1)
    axA1.axhline(14.17, color="#B07D16", ls=":", lw=1.15, alpha=0.85, zorder=1)
    axA1.text(9.70, 13.48, "F412L elongated cutoff (13.36 Å)", fontsize=7.6, color="#C62828", va="bottom")
    axA1.text(9.70, 14.29, "8SDA cryo-EM (14.17 Å)", fontsize=7.6, color="#9A6B12", va="bottom")

    axA2.axhline(0.0, color="#666666", ls="--", lw=1.1, zorder=1)
    kv_pairs = [
        ("WT",    "WT_masked",    "WT_vanilla",    pk["WT_masked"],    "s"),
        ("L403A", "L403A_masked", "L403A_vanilla", pk["L403A_masked"], "D"),
        ("F412L", "F412L_masked", "F412L_vanilla", pk["F412L_masked"], "o"),
    ]
    for ci, (lbl, km, kv_k, col, mk) in enumerate(kv_pairs):
        vm, sm = kv[km]; vv, sv = kv[kv_k]
        qx, qy = np.quantile(vv, Q_DENSE), np.quantile(vm, Q_DENSE)
        axA1.plot(qx, qy, color=col, lw=2.2, zorder=3, label=f"{lbl} (masked vs. vanilla)")
        axA1.scatter(np.quantile(vv, Q_KEY), np.quantile(vm, Q_KEY), marker=mk, s=42,
                     facecolor=col, edgecolor="white", lw=0.8, zorder=4)

        est, lo, hi = boot_quantile_diff_ci(vm, sm, vv, sv, Q_SHIFT, rng_seed=100 + ci)
        axA2.fill_between(q_ticks_x, lo, hi, color=col, alpha=0.18, zorder=2)
        axA2.plot(q_ticks_x, est, color=col, lw=2.2, marker=mk, markersize=6.0,
                  markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.75, zorder=4, label=lbl)

    # Annotate Q50 & Q75 on F412L Q-Q kink
    f_v50, f_m50 = np.quantile(kv["F412L_vanilla"][0], 0.50), np.quantile(kv["F412L_masked"][0], 0.50)
    f_v75, f_m75 = np.quantile(kv["F412L_vanilla"][0], 0.75), np.quantile(kv["F412L_masked"][0], 0.75)
    axA1.annotate("Q50", (f_v50, f_m50), xytext=(f_v50 + 0.35, f_m50 - 0.55), fontsize=8.0, fontweight="bold",
                  color=pk["F412L_masked"], arrowprops=dict(arrowstyle="-", color=pk["F412L_masked"], lw=0.9))
    axA1.annotate("Q75 (upper-tail kink)", (f_v75, f_m75), xytext=(f_v75 - 1.75, f_m75 + 0.55), fontsize=8.0, fontweight="bold",
                  color=pk["F412L_masked"], arrowprops=dict(arrowstyle="-", color=pk["F412L_masked"], lw=0.9))

    axA1.set_xlim(9.5, 15.8); axA1.set_ylim(9.5, 15.8)
    axA1.set_xlabel("Vanilla max E423–N179 Cα quantile (Å)", fontsize=9.8)
    axA1.set_ylabel("50%-masked quantile (Å)", fontsize=9.8)
    axA1.set_title("Empirical Q–Q: Masked vs. Vanilla", fontsize=10.6, fontweight="bold", pad=6)
    legA1 = [
        Line2D([0], [0], color="#666666", ls="--", lw=1.1, label="Identity (y = x)"),
    ] + [
        Line2D([0], [0], color=col, lw=2.2, marker=mk, markersize=5.8,
               markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.75,
               label=f"{lbl} (masked vs. vanilla)")
        for lbl, _, _, col, mk in kv_pairs
    ]
    axA1.legend(handles=legA1, loc="lower right", frameon=True, facecolor="white", edgecolor="#DCDCDC", fontsize=8.2)

    axA2.set_xticks(q_ticks_x); axA2.set_xticklabels(q_tick_lbls)
    axA2.set_xlabel("Quantile (r10 Step-4 topology-filtered)", fontsize=9.8)
    axA2.set_ylabel("ΔQ = Masked − Vanilla (Å)\n(whole-seed bootstrap 95% CI)", fontsize=9.6)
    axA2.set_title("Quantile shift function (upper-tail emergence in F412L)", fontsize=10.6, fontweight="bold", pad=6)

    # -------------------------------------------------------------------------
    # ROW B: NaV1.5 (Bimodal -> unimodal basin collapse)
    # -------------------------------------------------------------------------
    axB1 = fig.add_subplot(gs[1, 0])
    axB2 = fig.add_subplot(gs[1, 1])
    style_clean(axB1); style_clean(axB2)
    pn = pals["nav15"]

    axB1.plot([7.5, 32.0], [7.5, 32.0], color="#666666", ls="--", lw=1.1, zorder=1, label="Identity (y = x)")
    axB1.axvline(18.95, color="#888888", ls=":", lw=1.0, zorder=1)
    axB1.axhline(18.95, color="#888888", ls=":", lw=1.0, zorder=1)
    axB1.text(19.3, 9.2, "IFM-bound / CTD-held\nboundary (18.95 Å)", fontsize=7.6, color="#666666")
    axB2.axhline(0.0, color="#666666", ls="--", lw=1.1, zorder=1)

    wv_v, wv_s = nv["WT_vanilla"]
    nv_series = [
        ("WT | 50% v1",  "WT_std_mask",  pn["WT_std_mask"],  "s", "-"),
        ("WT | 50% v2",  "WT_res_mask",  pn["WT_res_mask"],  "^", "--"),
        ("QQQ | vanilla","QQQ_vanilla",  pn["QQQ_vanilla"],  "o", "-"),
        ("QQQ | 50% v2", "QQQ_res_mask", pn["QQQ_res_mask"], "D", ":"),
    ]
    for ci, (lbl, key, col, mk, ls) in enumerate(nv_series):
        va, sa = nv[key]
        stroke = _darken(col, 0.72) if _is_light(col) else col
        axB1.plot(np.quantile(wv_v, Q_DENSE), np.quantile(va, Q_DENSE), color=stroke, ls=ls, lw=2.1, zorder=3, label=lbl)
        axB1.scatter(np.quantile(wv_v, Q_KEY), np.quantile(va, Q_KEY), marker=mk, s=40,
                     facecolor=col, edgecolor=(stroke if _is_light(col) else "white"), lw=0.85, zorder=4)

        est, lo, hi = boot_quantile_diff_ci(va, sa, wv_v, wv_s, Q_SHIFT, rng_seed=200 + ci)
        axB2.fill_between(q_ticks_x, lo, hi, color=col, alpha=0.16, zorder=2)
        axB2.plot(q_ticks_x, est, color=stroke, ls=ls, lw=2.1, marker=mk, markersize=5.8,
                  markerfacecolor=col, markeredgecolor=(stroke if _is_light(col) else "white"), markeredgewidth=0.8, zorder=4, label=lbl)

    axB1.text(8.5, 25.0, "Q5–Q50: WT vanilla bound (~9 Å)\nvs. QQQ / masked CTD-held (~30 Å)",
              fontsize=7.8, fontweight="semibold", color="#4E2B62",
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAF7FC", edgecolor="#D8CCE0", lw=0.8))
    axB1.set_xlim(7.5, 32.0); axB1.set_ylim(7.5, 32.0)
    axB1.set_xlabel("WT | vanilla F1486–N1659 Cα quantile (Å)", fontsize=9.8)
    axB1.set_ylabel("Comparison cohort quantile (Å)", fontsize=9.8)
    axB1.set_title("Empirical Q–Q vs. WT | vanilla (bimodal → unimodal)", fontsize=10.6, fontweight="bold", pad=6)
    axB1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DCDCDC", fontsize=8.0)

    axB2.set_xticks(q_ticks_x); axB2.set_xticklabels(q_tick_lbls)
    axB2.set_xlabel("Quantile (Amber-relaxed r10, n = 500 per cohort)", fontsize=9.8)
    axB2.set_ylabel("ΔQ vs. WT | vanilla (Å)\n(whole-seed bootstrap 95% CI)", fontsize=9.6)
    axB2.set_title("Quantile shift function (Q5–Q50 jump; Q75–Q95 anchored)", fontsize=10.6, fontweight="bold", pad=6)

    # -------------------------------------------------------------------------
    # ROW C: CaV1.2 (Uniform opposite-sign location shift across all quantiles!)
    # -------------------------------------------------------------------------
    axC1 = fig.add_subplot(gs[2, 0])
    axC2 = fig.add_subplot(gs[2, 1])
    style_clean(axC1); style_clean(axC2)

    axC1.plot([5.5, 11.2], [5.5, 11.2], color="#666666", ls="--", lw=1.1, zorder=1, label="Identity (y = x)")
    axC2.axhline(0.0, color="#666666", ls="--", lw=1.1, zorder=1)

    hinge_specs = [
        ("V1520", "402–V1520 (upper)",     "#C0433A", "v"),
        ("I1523", "402–I1523 (hinge)",     "#C48C19", "s"),
        ("D1528", "402–D1528 (cytosolic)", "#2457A0", "^"),
    ]
    for ci, (pkey, lbl, col, mk) in enumerate(hinge_specs):
        vw, sw = cv["WT_vanilla"][pkey]
        vm, sm = cv["G402S_masked"][pkey]
        vv, sv = cv["G402S_vanilla"][pkey]

        # Q-Q: G402S masked vs WT vanilla (solid) and G402S vanilla vs WT vanilla (faint dashed)
        axC1.plot(np.quantile(vw, Q_DENSE), np.quantile(vv, Q_DENSE), color=col, ls=":", lw=1.4, alpha=0.65, zorder=2)
        axC1.plot(np.quantile(vw, Q_DENSE), np.quantile(vm, Q_DENSE), color=col, ls="-", lw=2.3, zorder=3, label=f"{lbl} (masked)")
        axC1.scatter(np.quantile(vw, Q_KEY), np.quantile(vm, Q_KEY), marker=mk, s=44,
                     facecolor=col, edgecolor="white", lw=0.8, zorder=4)

        # Shift function: G402S vanilla (dashed open) vs G402S masked (solid filled)
        est_v, lo_v, hi_v = boot_quantile_diff_ci(vv, sv, vw, sw, Q_SHIFT, rng_seed=300 + ci)
        est_m, lo_m, hi_m = boot_quantile_diff_ci(vm, sm, vw, sw, Q_SHIFT, rng_seed=400 + ci)

        axC2.plot(q_ticks_x, est_v, color=col, ls="--", lw=1.5, alpha=0.70, marker=mk, markersize=4.8,
                  markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.1, zorder=3)
        axC2.fill_between(q_ticks_x, lo_m, hi_m, color=col, alpha=0.16, zorder=2)
        axC2.plot(q_ticks_x, est_m, color=col, ls="-", lw=2.3, marker=mk, markersize=6.0,
                  markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.75, zorder=4, label=f"{lbl}")

    axC1.text(5.75, 10.55, "Solid: G402S | masked\nDotted: G402S | vanilla (near y = x)",
              fontsize=7.8, color="#333333", va="top",
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#FAFAFA", edgecolor="#DCDCDC", lw=0.8))
    axC1.set_xlim(5.5, 11.2); axC1.set_ylim(5.5, 11.2)
    axC1.set_xlabel("WT | vanilla Cα distance quantile (Å)", fontsize=9.8)
    axC1.set_ylabel("G402S Cα distance quantile (Å)", fontsize=9.8)
    axC1.set_title("Empirical Q–Q: G402S vs. WT | vanilla (parallel hinge shift)", fontsize=10.6, fontweight="bold", pad=6)
    axC1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DCDCDC", fontsize=8.0)

    axC2.set_xticks(q_ticks_x); axC2.set_xticklabels(q_tick_lbls)
    axC2.set_xlabel("Quantile (Amber-relaxed r10, n = 500 per cohort)", fontsize=9.8)
    axC2.set_ylabel("ΔQ vs. WT | vanilla (Å)\n(whole-seed bootstrap 95% CI)", fontsize=9.6)
    axC2.set_title("Quantile shift function (solid = masked, dashed = vanilla)", fontsize=10.6, fontweight="bold", pad=6)
    axC2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DCDCDC", fontsize=8.0)

    # Row banners (A, B, C) cleanly above each row
    banners = [
        (axA1, "A", r"$\mathbf{K}_{\mathbf{V}}\mathbf{2.1}$ | max E423–N179 Cα (Step-4 topology-filtered Amber-relaxed r10; upper-tail emergence)"),
        (axB1, "B", r"$\mathbf{Na}_{\mathbf{V}}\mathbf{1.5}$ | F/Q1486–N1659 Cα (Amber-relaxed r10, n = 500/cohort; bimodal → unimodal collapse)"),
        (axC1, "C", r"$\mathbf{Ca}_{\mathbf{V}}\mathbf{1.2}$ | DI-S6/DIV-S6 hinge coordinates (Amber-relaxed r10, n = 500/cohort; uniform opposite-sign shift)"),
    ]
    for ax_ref, let, hdr in banners:
        top_y = ax_ref.get_position().y1
        fig.text(0.018, top_y + 0.032, let, fontsize=16, fontweight="bold", va="bottom", ha="left", color="#111111")
        fig.text(0.048, top_y + 0.034, hdr, fontsize=10.6, fontweight="bold", va="bottom", ha="left", color="#111111")

    png_out = OUT_DIR / "Supplementary_Figure_S10.png"
    svg_out = OUT_DIR / "Supplementary_Figure_S10.svg"
    fig.savefig(png_out, dpi=300, facecolor="white")
    fig.savefig(svg_out, facecolor="white")
    plt.close(fig)
    print(f"Saved {png_out} and {svg_out}")


if __name__ == "__main__":
    main()
