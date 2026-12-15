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
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
_RLX_ENV = os.environ.get("VGIC_RELAXED_DATA_ROOT") or os.environ.get("VGIC_DATA_ROOT")
RLX_ROOT = Path(_RLX_ENV).expanduser() if _RLX_ENV else REPO
sys.path.insert(0, str(REPO))
from shared import data_access
from shared.plotting import CAV12_PALETTE

OUT_DIR = Path(os.environ.get("VGIC_SUPP_OUT_DIR", str(REPO / "docs" / "figures" / "supplementary")))
CHIMERA_PNG = Path(os.environ.get("VGIC_FIGS3D_PNG", str(RLX_ROOT / "cav12" / "dataExtra" / "g406r_relaxation" / "SuppFigS3D_G406R_Amber_vs_GBn2.png")))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_master_csv() -> Path:
    rel = "cav12/dataExtra/g406r_relaxation/g406r_relaxation_master.csv"
    for cand in (RLX_ROOT / rel, REPO / rel):
        if cand.is_file():
            return cand
    try:
        return data_access.resolve(rel)
    except Exception as exc:
        raise FileNotFoundError(
            f"Missing {rel}. Clear VGIC_OFFLINE to fetch from Hugging Face "
            "or point VGIC_RELAXED_DATA_ROOT to a local copy."
        ) from exc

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
    df = pd.read_csv(_resolve_master_csv())
    assert len(df) == 2000

    van_cf = df[(df["protocol"] == "vanilla") & (df["relax_mode"] == "colabfold_amber")]
    van_gb = df[(df["protocol"] == "vanilla") & (df["relax_mode"] == "sc_free_gb")]
    msk_cf = df[(df["protocol"] == "masked_v3_50pct") & (df["relax_mode"] == "colabfold_amber")]
    msk_gb = df[(df["protocol"] == "masked_v3_50pct") & (df["relax_mode"] == "sc_free_gb")]

    fig = plt.figure(figsize=(13.8, 10.8), facecolor="white")
    fig.text(
        0.50, 0.982,
        r"$\mathbf{Ca}_{\mathbf{V}}\mathbf{1.2}$ | G406R | Post-relaxation steric resolution, salt-bridge redistribution, and protocol sensitivity (n = 1,000 r10)",
        ha="center", va="top", fontsize=12.4, fontweight="bold", fontfamily="Arial", color="#1A1A1A",
    )

    axA = fig.add_axes([0.070, 0.548, 0.405, 0.352])
    axB = fig.add_axes([0.568, 0.548, 0.410, 0.352])
    axC = fig.add_axes([0.145, 0.125, 0.338, 0.285])
    caxC = fig.add_axes([0.492, 0.125, 0.012, 0.285])
    axD = fig.add_axes([0.558, 0.052, 0.425, 0.388])

    for lx, ly, let in [(0.014, 0.928, "A"), (0.512, 0.928, "B"), (0.014, 0.462, "C"), (0.525, 0.462, "D")]:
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
        axB.text(xi, top_y + 0.35, f"<3.5 Å:\n{p_cf:.1f}% | {p_gb:.1f}%",
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", fontfamily="Arial", color="#222222")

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
    # PANEL C: Annotated 4x10 percentage heatmap (GBn2 R406 state across AF2 models)
    # =========================================================================
    def state_pcts(sub):
        d28 = (sub["post_r406_sb_d1528"] < 3.5).to_numpy()
        d33 = (sub["post_r406_sb_d1533"] < 3.5).to_numpy()
        n = len(sub)
        return [
            100.0 * (d28 & ~d33).sum() / n,   # D1528 only
            100.0 * (d28 & d33).sum() / n,    # Both
            100.0 * (~d28 & d33).sum() / n,   # D1533 only
            100.0 * (~d28 & ~d33).sum() / n,  # Unpaired (>= 3.5 A)
        ]

    mat = np.zeros((4, 10), dtype=float)
    for m_idx, mnum in enumerate(range(1, 6)):
        for p_idx, prot_key in enumerate(["vanilla", "masked_v3_50pct"]):
            sub = df[(df["protocol"] == prot_key) & (df["relax_mode"] == "sc_free_gb") & (df["model_number"] == mnum)]
            mat[:, m_idx * 2 + p_idx] = state_pcts(sub)

    cmap_c = mcolors.LinearSegmentedColormap.from_list(
        "cav12_teal", ["#F7FAFC", "#C9E3EE", "#5EA6C2", "#217D9A", "#134358"]
    )
    im_c = axC.imshow(mat, aspect="auto", cmap=cmap_c, vmin=0.0, vmax=100.0, interpolation="nearest")

    for r in range(5):
        axC.axhline(r - 0.5, color="white", lw=1.4, zorder=3)
    for c in range(11):
        lw = 2.0 if c % 2 == 0 else 0.8
        col_line = "#222222" if (c % 2 == 0 and 0 < c < 10) else "white"
        axC.axvline(c - 0.5, color=col_line, lw=lw, zorder=3)

    for r in range(4):
        for c in range(10):
            val = mat[r, c]
            txt_col = "white" if val >= 52.0 else "#1A1A1A"
            wt = "bold" if val >= 20.0 else "normal"
            axC.text(c, r, f"{val:.0f}%", ha="center", va="center",
                     fontsize=8.2, fontweight=wt, fontfamily="Arial", color=txt_col, zorder=4)

    row_labels = [
        "R406–D1528 only\n(<3.5 Å)",
        "Both D1528\n& D1533",
        "R406–D1533 only\n(<3.5 Å)",
        "Unpaired / open\n(≥3.5 Å)",
    ]
    axC.set_yticks(range(4))
    axC.set_yticklabels(row_labels, fontsize=8.8, fontfamily="Arial")
    axC.set_xticks(range(10))
    axC.set_xticklabels(["V", "M"] * 5, fontsize=8.8, fontweight="bold", fontfamily="Arial")
    for idx_lbl, lbl in enumerate(axC.get_xticklabels()):
        lbl.set_color("#444444" if idx_lbl % 2 == 0 else C_MSK)

    for m_idx in range(5):
        axC.text(m_idx * 2 + 0.5, 3.88, f"model_{m_idx + 1}", ha="center", va="top",
                 fontsize=9.2, fontweight="medium", fontfamily="Arial", color="#1A1A1A", clip_on=False)

    axC.set_xlabel("AlphaFold2 model  (V = vanilla, M = masked)", fontsize=10.2, fontfamily="Arial", labelpad=28)
    axC.set_title("GBn2 post-relaxation R406 state (%) across AF2 models", fontsize=11.0,
                  fontweight="bold", fontfamily="Arial", pad=10, color="#1A1A1A")
    for sp in axC.spines.values():
        sp.set_edgecolor("#444444")
        sp.set_linewidth(0.9)
    axC.tick_params(length=0, pad=4)

    cb = fig.colorbar(im_c, cax=caxC)
    cb.set_ticks([0, 25, 50, 75, 100])
    cb.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cb.ax.tick_params(labelsize=8.0, length=2.5)
    cb.outline.set_edgecolor("#666666")
    cb.outline.set_linewidth(0.7)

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
