#!/usr/bin/env python3
"""
Build high-legibility, 100% pure-Arial Supplementary Figure S1 (SVG + 300-dpi PNG)
in Figures_VGIC_mutants/SuppFigS1/.

Upgrades over previous washed-out thin-bar S1:
  - Top panel: Crisp bold continuous profile curves + translucent fills across all
    264 residues (170–433, 8SD3 numbering) instead of hairline side-by-side bars
    that washed out to white at print scale.
  - Bottom panel: Full-width solid difference bars (width=0.92, no white edge gaps)
    with strong high-contrast colors for WT, L403A, and F412L.
  - Pure Arial typography enlarged for clear legibility from afar, clean titles,
    exact Step-4 topology-filtered counts, and exact common99 masked blocks
    (254–258, 274–278, 286–326, 368–415).
"""

from __future__ import annotations

import os
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("VGIC_UNRELAXED_DATA_ROOT", os.environ.get("VGIC_DATA_ROOT", str(REPO))))
WORK_V17 = Path(os.environ.get("VGIC_TOPO_RMSF_DIR", str(DATA_ROOT / "kv21" / "dataRMSF" / "profiles")))
OUT_DIR = Path(os.environ.get("VGIC_SUPP_OUT_DIR", str(REPO / "docs" / "figures" / "supplementary")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "svg.fonttype": "none",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.0,
})

# Kv2.1 transmembrane segments (8SD3 numbering, matching manuscript Supp. Fig. S1)
SEGMENTS = [
    (180, 204, "S1", "#48739B"),
    (225, 247, "S2", "#48739B"),
    (254, 276, "S3", "#48739B"),
    (290, 312, "S4", "#48739B"),
    (312, 327, "S4–S5", "#7B9EC0"),
    (327, 350, "S5", "#48739B"),
    (357, 370, "P", "#2F587D"),
    (372, 378, "SF", "#224463"),
    (387, 416, "S6", "#48739B"),
]

# High-contrast, print-legible palettes matching manuscript Kv2.1 color families
SPECS = [
    dict(
        letter="A", key="wt", title="Kv2.1 | WT | vanilla vs. masked",
        c_van_line="#7F9988", c_van_fill="#C2D4C8", c_msk_line="#2E543E", c_msk_fill="#527C64",
        c_pos="#38664C", c_neg="#8AA394",
    ),
    dict(
        letter="B", key="l403a", title="Kv2.1 | L403A | vanilla vs. masked",
        c_van_line="#6FA67F", c_van_fill="#B8DCBF", c_msk_line="#146334", c_msk_fill="#2D8B55",
        c_pos="#146E3A", c_neg="#74A882",
    ),
    dict(
        letter="C", key="f412l", title="Kv2.1 | F412L | vanilla vs. masked",
        c_van_line="#589E94", c_van_fill="#ADD9D2", c_msk_line="#005244", c_msk_fill="#0D7A67",
        c_pos="#005B4B", c_neg="#64A39A",
    ),
]


def contiguous_spans(arr: np.ndarray) -> list[tuple[int, int]]:
    arr = np.sort(arr.astype(int))
    if len(arr) == 0:
        return []
    spans = []
    s = p = int(arr[0])
    for v in arr[1:]:
        v = int(v)
        if v == p + 1:
            p = v
        else:
            spans.append((s, p))
            s = p = v
    spans.append((s, p))
    return spans


def build_figure():
    raw = pd.read_csv(WORK_V17 / "kv21_all_ok_3_topo_rmsf_raw.csv")
    orig = pd.read_csv(
        DATA_ROOT / "kv21/dataRMSF/profiles/kv21_all_ok_3_symmetry_averaged_profiles.csv",
        usecols=["dataset", "raw_residue_number", "directly_masked"],
    )
    df = raw.merge(orig, on=["dataset", "raw_residue_number"], how="left")
    df["disp_res"] = df["raw_residue_number"] - 2
    df = df[df["disp_res"].between(170, 433)].copy()

    masked_spans = contiguous_spans(
        df[(df["dataset"] == "wt_masked") & (df["directly_masked"] == True)]["disp_res"].to_numpy()
    )
    print("Masked 8SD3 intervals:", masked_spans)

    fig = plt.figure(figsize=(13.6, 15.8), facecolor="white")

    # 3 clean rows (A, B, C), generous breathing room between Panel A/B/C x-labels & next titles!
    row_bottoms = [0.715, 0.385, 0.055]
    h_top = 0.130
    h_bot = 0.100
    gap_sub = 0.014

    for spec, y0 in zip(SPECS, row_bottoms):
        k = spec["key"]
        van = df[df["dataset"] == f"{k}_vanilla"].sort_values("disp_res")
        msk = df[df["dataset"] == f"{k}_masked"].sort_values("disp_res")
        xs = van["disp_res"].to_numpy()
        yv = van["symmetry_averaged_rmsf_A"].to_numpy()
        ym = msk["symmetry_averaged_rmsf_A"].to_numpy()
        diff = ym - yv
        n_van = int(van["number_of_models"].iloc[0])
        n_msk = int(msk["number_of_models"].iloc[0])

        ax_bot = fig.add_axes([0.072, y0, 0.908, h_bot])
        ax_top = fig.add_axes([0.072, y0 + h_bot + gap_sub, 0.908, h_top], sharex=ax_bot)

        fig.text(0.014, y0 + h_bot + gap_sub + h_top + 0.025, spec["letter"],
                 ha="left", va="top", fontsize=18, fontweight="bold", fontfamily="Arial")

        for ax in (ax_top, ax_bot):
            ax.set_facecolor("white")
            for a, b in masked_spans:
                ax.axvspan(a - 0.5, b + 0.5, color="#F6DFB9", alpha=0.56, zorder=0)
            ax.grid(axis="x", visible=False)
            ax.grid(axis="y", linewidth=0.5, alpha=0.40, color="#CCCCCC")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        # Top: crisp high-contrast per-residue bars (no white edgecolor -> zero washout!)
        bw = 0.48
        ax_top.bar(xs - bw / 2, yv, width=bw, color=spec["c_neg"], edgecolor="none", zorder=3)
        ax_top.bar(xs + bw / 2, ym, width=bw, color=spec["c_pos"], edgecolor="none", zorder=4)

        ymax = max(yv.max(), ym.max()) * 1.26
        ax_top.set_ylim(0, ymax)
        ax_top.set_ylabel("Ensemble RMSF (Å)", fontsize=11.4, fontfamily="Arial")
        ax_top.yaxis.set_label_coords(-0.048, 0.5)
        ax_top.set_title(spec["title"], loc="left", fontsize=12.8, fontweight="bold",
                         fontfamily="Arial", pad=8, color="#1A1A1A")
        ax_top.tick_params(axis="x", labelbottom=False)
        ax_top.tick_params(axis="y", labelsize=10.6)

        leg_handles = [
            Patch(facecolor=spec["c_neg"], edgecolor="none", label=f"Vanilla (n={n_van:,})"),
            Patch(facecolor=spec["c_pos"], edgecolor="none", label=f"Masked (n={n_msk:,})"),
            Patch(facecolor="#F6DFB9", alpha=0.80, edgecolor="#D8BE90", linewidth=0.7,
                  label="Directly masked (99 residues)"),
        ]
        ax_top.legend(handles=leg_handles, loc="upper left", ncol=3, frameon=True,
                      facecolor="white", edgecolor="#D5D8DC", fontsize=9.8,
                      borderpad=0.32, columnspacing=1.2, handlelength=1.8)

        # Bottom: solid full-width bars (zero hairline washout!)
        bar_cols = [spec["c_pos"] if d >= 0 else spec["c_neg"] for d in diff]
        ax_bot.bar(xs, diff, width=0.92, color=bar_cols, edgecolor="none", zorder=3)
        ax_bot.axhline(0.0, color="#333333", lw=0.95, zorder=4)
        ax_bot.set_ylabel("Masked − vanilla (Å)", fontsize=11.4, fontfamily="Arial")
        ax_bot.yaxis.set_label_coords(-0.048, 0.5)
        ax_bot.set_xlabel("Kv2.1 sequence residue number (8SD3 numbering)", fontsize=11.4,
                          fontfamily="Arial", labelpad=26)
        ax_bot.tick_params(axis="both", labelsize=10.6)
        ax_bot.set_xlim(169.0, 434.0)

        # Clean, crisp transmembrane segment bars below ticks
        for s0, s1, lbl, col in SEGMENTS:
            ax_bot.plot([s0, s1], [-0.27, -0.27], color=col, lw=10.0, solid_capstyle="butt",
                        transform=ax_bot.get_xaxis_transform(), clip_on=False)
            ax_bot.text((s0 + s1) / 2.0, -0.27, lbl, transform=ax_bot.get_xaxis_transform(),
                        ha="center", va="center", fontsize=8.4, color="white",
                        fontweight="bold", fontfamily="Arial", clip_on=False)

    out_svg = OUT_DIR / "Supplementary_Figure_S1.svg"
    out_png = OUT_DIR / "Supplementary_Figure_S1.png"
    fig.savefig(out_svg, format="svg", facecolor="white")
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    im = Image.open(out_png)
    print(f"Saved: {out_svg} and {out_png} ({im.size}, 300 dpi)")


if __name__ == "__main__":
    build_figure()
