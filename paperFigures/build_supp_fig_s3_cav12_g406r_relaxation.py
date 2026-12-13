#!/usr/bin/env python3
"""
Build upgraded, 100% pure-Arial Supplementary Figure S3 (SVG + 300-dpi PNG)
in docs/figures/supplementary/ (or $VGIC_SUPP_OUT_DIR) matching the repository Cav1.2 visual vibe.

Panels:
  - A: R406-T1531 steric overlaps clear after relaxation (pre vs. post across all 4 arms).
  - B: Post-relaxation R406-D1528 and R406-D1533 polar distance distributions
       directly comparing ColabFold Amber (left) vs. GBn2 (right) split violins.
  - C: Post-relaxation R406 partner choice across AlphaFold2 models (model_1-5).
  - D: Matched 3D ChimeraX close-up of the exact same G406R masked model
       (model_2, seed 56, r10) relaxed under ColabFold Amber (R406-D1528 = 2.74 A)
       versus GBn2 (R406-D1533 = 2.81 A) on a nearly rigid backbone (C-alpha RMSD 0.23-0.27 A).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
RLX_ROOT = Path(os.environ.get("VGIC_RELAXED_DATA_ROOT", os.environ.get("VGIC_DATA_ROOT", str(REPO))))
sys.path.insert(0, str(REPO))
from shared import data_access
from shared.plotting import CAV12_PALETTE

DATA_CSV = (REPO / "cav12/dataExtra/g406r_relaxation/g406r_relaxation_master.csv") if (REPO / "cav12/dataExtra/g406r_relaxation/g406r_relaxation_master.csv").is_file() else data_access.resolve("cav12/dataExtra/g406r_relaxation/g406r_relaxation_master.csv")
OUT_DIR = Path(os.environ.get("VGIC_SUPP_OUT_DIR", str(REPO / "docs" / "figures" / "supplementary")))
CHIMERA_PNG = Path(os.environ.get("VGIC_FIGS3D_PNG", str(RLX_ROOT / "cav12" / "dataExtra" / "g406r_relaxation" / "SuppFigS3D_G406R_Amber_vs_GBn2.png")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "svg.fonttype": "none",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.0,
})

# Strictly channel-safe Cav1.2 teal-blue + neutral cool slate-gray palette
C_VAN_LIGHT = CAV12_PALETTE["G406R_VAN"]   # #B8E2F0
C_VAN_MID   = "#7EB8D4"
C_MSK       = CAV12_PALETTE["G406R_HM"]    # #217D9A (Amber)
C_SLATE_LT  = "#D4DBE2"
C_SLATE_MID = "#9BA7B4"
C_SLATE_DK  = "#4B5662"                    # (GBn2)


def style_ax(ax):
    ax.set_facecolor("white")
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", linewidth=0.5, alpha=0.35, color="#CCCCCC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=10.2)


def build_figure():
    df = pd.read_csv(DATA_CSV)
    assert len(df) == 2000

    van_cf = df[(df["protocol"] == "vanilla") & (df["relax_mode"] == "colabfold_amber")]
    van_gb = df[(df["protocol"] == "vanilla") & (df["relax_mode"] == "sc_free_gb")]
    msk_cf = df[(df["protocol"] == "masked_v3_50pct") & (df["relax_mode"] == "colabfold_amber")]
    msk_gb = df[(df["protocol"] == "masked_v3_50pct") & (df["relax_mode"] == "sc_free_gb")]

    fig = plt.figure(figsize=(13.6, 10.8), facecolor="white")
    fig.text(
        0.50, 0.982,
        "Cav1.2 | G406R | Post-relaxation steric resolution, salt-bridge redistribution, and protocol sensitivity (n = 1,000 r10)",
        ha="center", va="top", fontsize=12.6, fontweight="bold", fontfamily="Arial", color="#1A1A1A",
    )

    axA = fig.add_axes([0.070, 0.548, 0.405, 0.352])
    axB = fig.add_axes([0.568, 0.548, 0.410, 0.352])
    axC = fig.add_axes([0.070, 0.088, 0.405, 0.345])
    axD = fig.add_axes([0.542, 0.052, 0.440, 0.388])

    for lx, ly, let in [(0.014, 0.928, "A"), (0.512, 0.928, "B"), (0.014, 0.462, "C"), (0.512, 0.462, "D")]:
        fig.text(lx, ly, let, ha="left", va="top", fontsize=17.5, fontweight="bold", fontfamily="Arial")

    # =========================================================================
    # PANEL A: Pre vs Post R406-T1531 distance (all 4 arms)
    # =========================================================================
    style_ax(axA)
    axA.axvspan(0.50, 2.0, color="#EEF4F8", alpha=0.80, zorder=0, label="Pre-relax overlap (< 2.0 Å)")
    axA.axhline(2.0, color="#556677", ls=":", lw=1.2, zorder=2)
    axA.axvline(2.0, color="#556677", ls=":", lw=1.2, zorder=2)
    axA.plot([0.5, 4.5], [0.5, 4.5], color="#888888", ls="--", lw=1.0, zorder=1)

    axA.scatter(van_gb["pre_r406_sc_t1531"], van_gb["post_r406_sc_t1531"],
                s=15, alpha=0.42, color=C_SLATE_MID, marker="^", edgecolors="none", label="Vanilla | GBn2", zorder=2)
    axA.scatter(van_cf["pre_r406_sc_t1531"], van_cf["post_r406_sc_t1531"],
                s=18, alpha=0.60, color=C_VAN_MID, edgecolors="none", label="Vanilla | Amber", zorder=3)
    axA.scatter(msk_gb["pre_r406_sc_t1531"], msk_gb["post_r406_sc_t1531"],
                s=16, alpha=0.50, color=C_SLATE_DK, marker="^", edgecolors="none", label="Masked | GBn2", zorder=3)
    axA.scatter(msk_cf["pre_r406_sc_t1531"], msk_cf["post_r406_sc_t1531"],
                s=18, alpha=0.68, color=C_MSK, edgecolors="none", label="Masked | Amber", zorder=4)

    msk_pre_t = 100.0 * (msk_cf["pre_r406_sc_t1531"] < 2.0).mean()
    msk_cf_t = 100.0 * (msk_cf["post_r406_sc_t1531"] < 2.0).mean()
    msk_gb_t = 100.0 * (msk_gb["post_r406_sc_t1531"] < 2.0).mean()
    van_pre_t = 100.0 * (van_cf["pre_r406_sc_t1531"] < 2.0).mean()
    van_cf_t = 100.0 * (van_cf["post_r406_sc_t1531"] < 2.0).mean()
    van_gb_t = 100.0 * (van_gb["post_r406_sc_t1531"] < 2.0).mean()
    axA.text(
        0.03, 0.96,
        f"Steric overlaps (< 2.0 Å): pre → post\n"
        f"  Masked: {msk_pre_t:.1f}% → {msk_cf_t:.1f}% (Amber) / {msk_gb_t:.1f}% (GBn2)\n"
        f"  Vanilla: {van_pre_t:.1f}% → {van_cf_t:.1f}% (Amber) / {van_gb_t:.1f}% (GBn2)",
        transform=axA.transAxes, ha="left", va="top", fontsize=8.2, fontfamily="Arial", color="#1A1A1A",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FAFAFA", edgecolor="#D0D5DA", linewidth=0.9),
    )
    axA.text(0.62, 1.72, "Remaining post-relax < 2.0 Å\n(0.4–2.2% across all 4 arms)",
             ha="left", va="center", fontsize=8.0, style="italic", fontfamily="Arial", color="#556677")

    axA.set_xlim(0.55, 4.10)
    axA.set_ylim(1.45, 5.05)
    axA.set_xlabel("Pre-relaxation R406–T1531 shortest distance (Å)", fontsize=10.8, fontfamily="Arial", labelpad=5)
    axA.set_ylabel("Post-relaxation R406–T1531 distance (Å)", fontsize=10.8, fontfamily="Arial", labelpad=5)
    axA.set_title("R406–T1531 steric overlaps clear after relaxation", fontsize=11.6,
                  fontweight="bold", fontfamily="Arial", pad=8, color="#1A1A1A")
    axA.legend(loc="lower right", ncol=1, frameon=True, facecolor="#FAFAFA", edgecolor="#D8DCE0",
               fontsize=8.2, borderpad=0.30, labelspacing=0.22, markerscale=1.15)

    # =========================================================================
    # PANEL B (NEW): Clean split-violin comparison Amber vs GBn2 on R406-D1528 & R406-D1533
    # =========================================================================
    style_ax(axB)
    recs_b = []
    for mode_key, mode_lbl in [("colabfold_amber", "ColabFold Amber"), ("sc_free_gb", "GBn2 (unrestrained SC)")]:
        for prot_key, prot_lbl in [("vanilla", "vanilla"), ("masked_v3_50pct", "masked")]:
            sub = df[(df["relax_mode"] == mode_key) & (df["protocol"] == prot_key)]
            for col, p_lbl in [("post_r406_sb_d1528", "R406–D1528"), ("post_r406_sb_d1533", "R406–D1533")]:
                vals = pd.to_numeric(sub[col], errors="coerce").dropna().to_numpy()
                grp = f"{p_lbl}\n({prot_lbl})"
                recs_b.append(pd.DataFrame({"Group": grp, "Method": mode_lbl, "Distance": vals}))
    tab_b = pd.concat(recs_b, ignore_index=True)
    order_b = ["R406–D1528\n(vanilla)", "R406–D1528\n(masked)", "R406–D1533\n(vanilla)", "R406–D1533\n(masked)"]

    sns.violinplot(
        data=tab_b, x="Group", y="Distance", hue="Method",
        order=order_b, hue_order=["ColabFold Amber", "GBn2 (unrestrained SC)"],
        split=True, inner="quartile", cut=0, density_norm="width",
        linewidth=0.95, width=0.80,
        palette={"ColabFold Amber": C_MSK, "GBn2 (unrestrained SC)": C_SLATE_LT},
        ax=axB,
    )
    if axB.get_legend():
        axB.get_legend().remove()

    axB.axhline(3.5, color="#555555", ls="--", lw=1.15, zorder=2)

    # Clean percentage-below-3.5A readout placed directly above each violin's peak (ZERO overlap!)
    for xi, (prot_key, col) in enumerate([
        ("vanilla", "post_r406_sb_d1528"),
        ("masked_v3_50pct", "post_r406_sb_d1528"),
        ("vanilla", "post_r406_sb_d1533"),
        ("masked_v3_50pct", "post_r406_sb_d1533"),
    ]):
        v_cf = df[(df["relax_mode"] == "colabfold_amber") & (df["protocol"] == prot_key)][col].dropna()
        v_gb = df[(df["relax_mode"] == "sc_free_gb") & (df["protocol"] == prot_key)][col].dropna()
        p_cf = 100.0 * (v_cf < 3.5).mean()
        p_gb = 100.0 * (v_gb < 3.5).mean()
        top_y = max(float(v_cf.max()), float(v_gb.max()))
        axB.text(xi, top_y + 0.35, f"<3.5 Å:\n{p_cf:.0f}% | {p_gb:.0f}%",
                 ha="center", va="bottom", fontsize=8.1, fontweight="bold", fontfamily="Arial", color="#222222")

    axB.set_ylim(2.0, 14.0)
    axB.set_xlim(-0.55, 3.55)
    axB.set_xlabel("G406R polar contact pair and MSA protocol", fontsize=10.8, fontfamily="Arial", labelpad=5)
    axB.set_ylabel("Post-relaxation polar distance (Å)", fontsize=10.8, fontfamily="Arial", labelpad=5)
    axB.set_title("Protocol sensitivity: Amber vs. GBn2 salt-bridge distances", fontsize=11.6,
                  fontweight="bold", fontfamily="Arial", pad=8, color="#1A1A1A")
    legB = [
        Patch(facecolor=C_MSK, edgecolor="#164E63", linewidth=0.8, label="ColabFold Amber (left)"),
        Patch(facecolor=C_SLATE_LT, edgecolor="#4B5662", linewidth=0.8, label="GBn2, unrestrained side chains (right)"),
        Line2D([0], [0], color="#555555", ls="--", lw=1.25, label="3.5 Å salt-bridge cutoff"),
    ]
    axB.legend(handles=legB, loc="upper left", frameon=True, facecolor="#FAFAFA", edgecolor="#D8DCE0",
               fontsize=8.2, borderpad=0.30, labelspacing=0.22)

    # =========================================================================
    # PANEL C: 100%-stacked mutually exclusive R406 salt-bridge states (V vs M, model_1..5, GBn2)
    # =========================================================================
    style_ax(axC)
    models_x = np.arange(1, 6)
    bw = 0.34
    gap = 0.19

    C_BOTH = "#1B3F66"       # deep Cav1.2 navy (bidentate D1528 + D1533)
    C_OPEN = "#E7EDF2"       # pale cool ice-gray (neither / unpaired >= 3.5 A)

    def state_pcts(sub):
        d28 = (sub["post_r406_sb_d1528"] < 3.5).to_numpy()
        d33 = (sub["post_r406_sb_d1533"] < 3.5).to_numpy()
        n = len(sub)
        return (
            100.0 * (d28 & ~d33).sum() / n,   # D1528 only
            100.0 * (d28 & d33).sum() / n,    # Both
            100.0 * (~d28 & d33).sum() / n,   # D1533 only
            100.0 * (~d28 & ~d33).sum() / n,  # Unpaired (>= 3.5 A)
        )

    for prot_key, dx, p_lbl in [("vanilla", -gap, "V"), ("masked_v3_50pct", +gap, "M")]:
        s_28, s_both, s_33, s_open = [], [], [], []
        for mnum in range(1, 6):
            sub = df[(df["protocol"] == prot_key) & (df["relax_mode"] == "sc_free_gb") & (df["model_number"] == mnum)]
            a, b, c, o = state_pcts(sub)
            s_28.append(a); s_both.append(b); s_33.append(c); s_open.append(o)
        s_28, s_both, s_33, s_open = map(np.array, (s_28, s_both, s_33, s_open))
        xp = models_x + dx
        axC.bar(xp, s_28, width=bw, color=C_MSK, edgecolor="#333333", lw=0.6, zorder=3)
        axC.bar(xp, s_both, width=bw, bottom=s_28, color=C_BOTH, edgecolor="#333333", lw=0.6, zorder=3)
        axC.bar(xp, s_33, width=bw, bottom=s_28 + s_both, color=C_SLATE_DK, edgecolor="#333333", lw=0.6, zorder=3)
        axC.bar(xp, s_open, width=bw, bottom=s_28 + s_both + s_33, color=C_OPEN, edgecolor="#8A96A3", lw=0.6, zorder=3)
        for x_i in xp:
            axC.text(x_i, -4.5, p_lbl, ha="center", va="top", fontsize=8.4, fontweight="bold",
                     fontfamily="Arial", color="#444444" if p_lbl == "V" else C_MSK)

    axC.set_xticks(models_x)
    axC.set_xticklabels([f"model_{i}" for i in range(1, 6)], fontsize=10.2, fontfamily="Arial")
    axC.tick_params(axis="x", pad=15)
    axC.set_xlabel("AlphaFold2 model  (V = vanilla, M = masked)", fontsize=10.4, fontfamily="Arial", labelpad=5)
    axC.set_ylim(0, 126)
    axC.set_yticks([0, 20, 40, 60, 80, 100])
    axC.set_ylabel("GBn2 post-relaxation state (%)", fontsize=10.8, fontfamily="Arial", labelpad=5)
    axC.set_title("Post-relaxation R406 state composition across AF2 models", fontsize=11.4,
                  fontweight="bold", fontfamily="Arial", pad=8, color="#1A1A1A")
    legC = [
        Patch(facecolor=C_MSK, edgecolor="#333333", linewidth=0.6, label="R406–D1528 only (<3.5 Å)"),
        Patch(facecolor=C_BOTH, edgecolor="#333333", linewidth=0.6, label="Both D1528 & D1533"),
        Patch(facecolor=C_SLATE_DK, edgecolor="#333333", linewidth=0.6, label="R406–D1533 only (<3.5 Å)"),
        Patch(facecolor=C_OPEN, edgecolor="#8A96A3", linewidth=0.6, label="Unpaired / open (≥3.5 Å)"),
    ]
    axC.legend(handles=legC, loc="upper center", ncol=2, frameon=True, facecolor="#FAFAFA", edgecolor="#D8DCE0",
               fontsize=8.0, borderpad=0.28, columnspacing=0.8, labelspacing=0.24)

    # =========================================================================
    # PANEL D (NEW): 3D ChimeraX structural close-up (Matched Amber vs GBn2 model!)
    # =========================================================================
    axD.set_facecolor("white")
    if CHIMERA_PNG.is_file():
        imgD = np.asarray(Image.open(CHIMERA_PNG).convert("RGB"))
        dh, dw = imgD.shape[:2]
        axD.imshow(imgD, interpolation="antialiased")
        axD.set_xlim(0, dw)
        axD.set_ylim(dh, 0)
        axD.axis("off")
        # Clean thin neutral border around 3D close-up
        axD.add_patch(Rectangle((2, 2), dw - 4, dh - 4, fill=False, edgecolor="#B8C2CC", linewidth=1.2, zorder=5))
        axD.set_title("Matched G406R model: Amber vs. GBn2 (model_2, seed 56)", fontsize=11.4,
                      fontweight="bold", fontfamily="Arial", pad=8, color="#1A1A1A")

        # Crisp vector Arial distance labels matching consistent clean pill style
        axD.text(dw * 0.575, dh * 0.435, "2.74 Å", ha="left", va="center",
                 fontsize=10.0, fontweight="bold", fontfamily="Arial", color=C_MSK,
                 bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#D0D5DA", linewidth=0.8, alpha=0.94), zorder=6)
        axD.text(dw * 0.24, dh * 0.56, "2.81 Å", ha="left", va="center",
                 fontsize=10.0, fontweight="bold", fontfamily="Arial", color=C_SLATE_DK,
                 bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#D0D5DA", linewidth=0.8, alpha=0.94), zorder=6)

        # Clean bottom-left legend box inside Panel D
        legD = [
            Patch(facecolor=C_MSK, edgecolor="#164E63", linewidth=0.8,
                  label="Amber: R406–D1528 = 2.74 Å (T1531 = 2.93 Å)"),
            Patch(facecolor=C_SLATE_DK, edgecolor="#2F3740", linewidth=0.8,
                  label="GBn2: R406–D1533 = 2.81 Å (T1531 = 3.25 Å)"),
        ]
        axD.legend(
            handles=legD, loc="lower left", bbox_to_anchor=(0.015, 0.015),
            frameon=True, facecolor="white", edgecolor="#D0D5DA", fontsize=8.3,
            borderpad=0.32, labelspacing=0.26,
            title="Same masked r10 model (local Cα RMSD 0.23–0.27 Å)", title_fontsize=8.1,
        )
    else:
        axD.axis("off")
        axD.add_patch(Rectangle((0.02, 0.02), 0.96, 0.96, transform=axD.transAxes,
                                fill=False, edgecolor="#B8C2CC", linestyle="--", linewidth=1.2))
        axD.set_title("Matched G406R model: Amber vs. GBn2 (model_2, seed 56)", fontsize=11.4,
                      fontweight="bold", fontfamily="Arial", pad=8, color="#1A1A1A")
        axD.text(0.5, 0.5,
                 "Optional 3D ChimeraX render not found.\nSet VGIC_FIGS3D_PNG to embed Panel D.",
                 transform=axD.transAxes, ha="center", va="center", fontsize=9.5, color="#555555")

    out_svg = OUT_DIR / "Supplementary_Figure_S3.svg"
    out_png = OUT_DIR / "Supplementary_Figure_S3.png"
    fig.savefig(out_svg, format="svg", facecolor="white")
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    im = Image.open(out_png)
    print(f"Saved: {out_svg} and {out_png} ({im.size}, 300 dpi)")


if __name__ == "__main__":
    build_figure()
