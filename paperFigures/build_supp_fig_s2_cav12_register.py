#!/usr/bin/env python3
"""
Build clean, balanced, 100% pure-Arial Supplementary Figure S2 (SVG + 300-dpi PNG)
in Figures_VGIC_mutants/SuppFigS2/.

Upgrades over previous S2:
  - 100% pure Arial typography throughout (replacing DejaVu Sans).
  - Balanced, readable font sizes across top violins (A–C) and bottom heatmaps (D).
  - Properly aligned panel letters A, B, C, D with clean margins and zero oversized
    mismatched mid-title.
  - Exact 50% all_ok_3 Cav1.2 WT, G402S, and G406R final-trajectory register data.
"""

from __future__ import annotations

import csv
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
UNRLX_ROOT = Path(os.environ.get("VGIC_UNRELAXED_DATA_ROOT", os.environ.get("VGIC_DATA_ROOT", str(REPO))))
RLX_ROOT = Path(os.environ.get("VGIC_RELAXED_DATA_ROOT", os.environ.get("VGIC_DATA_ROOT", str(REPO))))
os.environ.setdefault("VGIC_DATA_ROOT", str(UNRLX_ROOT))
os.environ.setdefault("VGIC_PROTOCOL_SET", "unrelaxed")
sys.path.insert(0, str(REPO))

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

from shared.data_access import resolve
from shared.dataset_selection import filtered_masked_distance_path

OUT_DIR = Path(os.environ.get("VGIC_SUPP_OUT_DIR", str(REPO / "docs" / "figures" / "supplementary")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "svg.fonttype": "none",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.0,
})

COLORS = {
    ("WT", "vanilla"): "#DCEBF8",
    ("WT", "masked"): "#3978B5",
    ("G402S", "vanilla"): "#C8DAF6",
    ("G402S", "masked"): "#315FAF",
    ("G406R", "vanilla"): "#B8E2F0",
    ("G406R", "masked"): "#217D9A",
}

DI = list(range(400, 409))
DIV = list(range(1519, 1536))

RELAX_DD = RLX_ROOT / "cav12" / "dataDistances"
CONDITIONS = [
    ("WT", "vanilla", RELAX_DD / "26-02-10_Cav12_wt_vanillaAF2_distances_all_ok_rmsd_3A.csv"),
    ("WT", "masked", RELAX_DD / "26-11-10_Cav12_wt_masked_v3_50pct_AF2_distances_all_ok_rmsd_3A.csv"),
    ("G402S", "vanilla", RELAX_DD / "26-02-10_Cav12_g402s_vanillaAF2_distances_all_ok_rmsd_3A.csv"),
    ("G402S", "masked", RELAX_DD / "26-11-10_Cav12_g402s_masked_v3_50pct_AF2_distances_all_ok_rmsd_3A.csv"),
    ("G406R", "vanilla", RELAX_DD / "26-07-25_Cav1.2_g406r_vanillaAF2_distances_all_ok_rmsd_3A.csv"),
    ("G406R", "masked", RELAX_DD / "26-11-10_Cav12_g406r_masked_v3_50pct_AF2_distances_all_ok_rmsd_3A.csv"),
]


def trajectory_key(path: str):
    m = re.search(r"model_(\d+)_seed_(\d+)\.r(\d+)\.pdb$", path)
    return ((int(m.group(1)), int(m.group(2))), int(m.group(3))) if m else (None, None)


def final_rows(path: Path):
    with open(path, newline="") as h:
        rows = list(csv.DictReader(h))
    extra_p = Path(str(path).replace("_all_ok_rmsd_3A", "_extra_all_ok_rmsd_3A"))
    extra_map = {}
    if extra_p.is_file():
        with open(extra_p, newline="") as eh:
            for er in csv.DictReader(eh):
                extra_map[er["pdb_file"]] = er
    chosen = {}
    for row in rows:
        key, r = trajectory_key(row["pdb_file"])
        if key is not None and (key not in chosen or r > chosen[key][0]):
            if row["pdb_file"] in extra_map:
                merged = dict(row)
                for k, v in extra_map[row["pdb_file"]].items():
                    if k not in merged:
                        merged[k] = v
                chosen[key] = (r, merged)
            else:
                chosen[key] = (r, row)
    return [v[1] for v in chosen.values()]


def matrix_columns(fieldnames, prefix="shortest"):
    out = defaultdict(list)
    pat = re.compile(rf"{prefix}_[A-Z]{{3}}(40[0-8])(?:_CA)?-[A-Z]{{3}}(15(?:19|2[0-9]|3[0-5]))(?:_CA)?$")
    for c in fieldnames:
        m = pat.match(c)
        if m:
            out[int(m.group(1))].append((c, int(m.group(2))))
    return out


def extract(rows, prefix="shortest"):
    cols = matrix_columns(rows[0].keys(), prefix)
    records = []
    for row in rows:
        partners, minima = {}, {}
        for i in DI:
            vals = []
            for c, j in cols.get(i, []):
                try:
                    v = float(row[c])
                    if np.isfinite(v):
                        vals.append((v, j))
                except (TypeError, ValueError):
                    pass
            if vals:
                d, j = min(vals)
                partners[i] = j
                minima[i] = d
        records.append({"pdb_file": row["pdb_file"], "partners": partners, "minima": minima})
    return records


def build_figure():
    datasets = {}
    for mutant, protocol, path in CONDITIONS:
        rows = final_rows(path)
        datasets[(mutant, protocol)] = extract(rows, "shortest")
        print(f"Loaded {mutant:5s} {protocol:7s}: {len(rows)} final trajectories")

    wt = datasets[("WT", "vanilla")]
    wt_map = {i: Counter(r["partners"][i] for r in wt if i in r["partners"]).most_common(1)[0][0] for i in DI}

    scores = {}
    for mutant, protocol, _ in CONDITIONS:
        exclude = {402} if mutant == "G402S" else ({406} if mutant == "G406R" else set())
        ans = []
        for rec in datasets[(mutant, protocol)]:
            use = [i for i in DI if i not in exclude and i in rec["partners"]]
            if len(use) < 6:
                continue
            delta = np.array([rec["partners"][i] - wt_map[i] for i in use], float)
            ans.append({
                **rec,
                "register_shift": float(np.median(delta)),
                "register_disruption": float(np.mean(delta != 0)),
                "packing_gap": float(np.median([rec["minima"][i] for i in use])),
            })
        scores[(mutant, protocol)] = ans

    fig = plt.figure(figsize=(13.6, 16.4), facecolor="white")

    # =========================================================================
    # TOP SECTION: A, B, C split violins (crisp, wide, legible Arial!)
    # =========================================================================
    fig.text(0.50, 0.986, "Cav1.2 | DI-S6/DIV-S6 packing and register relationships (ColabFold Amber-relaxed r10)",
             ha="center", va="top", fontsize=13.4, fontweight="bold", fontfamily="Arial", color="#1A1A1A")

    legend_handles = [
        Patch(facecolor=COLORS[(m, p)], edgecolor="#334A5E", linewidth=0.85, label=f"{m} | {p}")
        for m in ["WT", "G402S", "G406R"] for p in ["vanilla", "masked"]
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.960),
        ncol=6, frameon=True, facecolor="#FAFAFA", edgecolor="#D8DCE0",
        fontsize=9.8, columnspacing=1.0, handlelength=1.4, borderpad=0.35,
    )

    def violin_panel(ax, metric, ylabel, ylim=None):
        xs, labels = [], []
        for x, mutant in enumerate(["WT", "G402S", "G406R"]):
            for protocol in ["vanilla", "masked"]:
                v = np.array([r[metric] for r in scores[(mutant, protocol)]])
                p = ax.violinplot(v, [x], widths=0.76, showmedians=True, showextrema=False)
                for b in p["bodies"]:
                    b.set_facecolor(COLORS[(mutant, protocol)])
                    b.set_edgecolor("#334A5E")
                    b.set_linewidth(0.85)
                    b.set_alpha(0.95)
                    for path in b.get_paths():
                        if protocol == "vanilla":
                            path.vertices[:, 0] = np.minimum(path.vertices[:, 0], x)
                        else:
                            path.vertices[:, 0] = np.maximum(path.vertices[:, 0], x)
                p["cmedians"].set_color("#1A1A1A")
                p["cmedians"].set_linewidth(1.55)
                segs = p["cmedians"].get_segments()
                if segs:
                    y = segs[0][0, 1]
                    segs[0] = np.array([
                        [x - 0.32 if protocol == "vanilla" else x, y],
                        [x if protocol == "vanilla" else x + 0.32, y],
                    ])
                    p["cmedians"].set_segments(segs)
            xs.append(x)
            labels.append(mutant)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=11.0, fontfamily="Arial")
        ax.set_ylabel(ylabel, fontsize=11.4, fontfamily="Arial", labelpad=6)
        ax.tick_params(axis="y", labelsize=10.6)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", linewidth=0.5, alpha=0.35, color="#CCCCCC")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ylim:
            ax.set_ylim(*ylim)

    top_y, top_h, top_w = 0.728, 0.186, 0.258
    axA = fig.add_axes([0.072, top_y, top_w, top_h])
    axB = fig.add_axes([0.398, top_y, top_w, top_h])
    axC = fig.add_axes([0.722, top_y, top_w, top_h])

    for lx, let in [(0.014, "A"), (0.340, "B"), (0.664, "C")]:
        fig.text(lx, 0.928, let, ha="left", va="top", fontsize=18, fontweight="bold", fontfamily="Arial")

    violin_panel(axA, "register_shift", "Register displacement\n(DIV-S6 residues)", (-0.15, 3.15))
    axA.axhline(0, color="#444444", lw=1.0, ls="--", zorder=2)
    violin_panel(axB, "register_disruption", "Fraction of DI-S6 positions\nwith altered nearest partner", (-0.02, 1.03))
    violin_panel(axC, "packing_gap", "Median nearest heavy-atom\ndistance (Å)", (3.7, 7.1))

    # =========================================================================
    # BOTTOM SECTION: PANEL D (3 x 2 WT-relative offset heatmaps + clean colorbar)
    # =========================================================================
    fig.text(0.014, 0.678, "D", ha="left", va="top", fontsize=18, fontweight="bold", fontfamily="Arial")
    fig.text(0.49, 0.676, "DI-S6 → DIV-S6 packing-register shifts relative to WT",
             ha="center", va="top", fontsize=13.2, fontweight="bold", fontfamily="Arial", color="#1A1A1A")

    offsets = np.arange(-6, 7)
    row_ys = [0.474, 0.278, 0.082]
    col_xs = [0.082, 0.506]
    hm_w, hm_h = 0.378, 0.166

    im_last = None
    for idx, (mutant, protocol, _) in enumerate(CONDITIONS):
        r = idx // 2
        c = idx % 2
        ax = fig.add_axes([col_xs[c], row_ys[r], hm_w, hm_h])
        recs = scores[(mutant, protocol)]
        M = np.zeros((len(DI), len(offsets)))
        for a, i in enumerate(DI):
            ds = [rec["partners"][i] - wt_map[i] for rec in recs if i in rec["partners"]]
            for b, o in enumerate(offsets):
                M[a, b] = np.mean(np.array(ds) == o) if ds else np.nan
        im_last = ax.imshow(M, origin="lower", aspect="auto", vmin=0, vmax=0.75,
                            cmap="Blues", extent=[-6.5, 6.5, 399.5, 408.5])
        ax.axvline(0, color="white", lw=1.2, ls="--")
        ax.set_title(f"{mutant} | {protocol}", fontsize=12.0, fontweight="bold",
                     fontfamily="Arial", pad=6, color="#1A1A1A")
        seq = {
            400: "V", 401: "L", 402: "S" if mutant == "G402S" else "G",
            403: "V", 404: "L", 405: "S", 406: "R" if mutant == "G406R" else "G",
            407: "E", 408: "F",
        }
        ax.set_xticks([-6, -3, 0, 3, 6])
        ax.set_yticks(DI)
        ax.set_yticklabels([f"{seq[i]}{i}" for i in DI], fontsize=10.2, fontfamily="Arial")
        ax.tick_params(axis="x", labelsize=10.4, labelbottom=(r == 2))
        if c == 0:
            ax.set_ylabel("DI-S6 sequence", fontsize=11.4, fontfamily="Arial", labelpad=6)
        if r == 2:
            ax.set_xlabel("Partner offset from WT register (DIV-S6 positions)",
                          fontsize=11.2, fontfamily="Arial", labelpad=6)

    cax = fig.add_axes([0.908, 0.110, 0.022, 0.500])
    cbar = fig.colorbar(im_last, cax=cax)
    cbar.set_label("Trajectory fraction", fontsize=11.6, fontfamily="Arial", labelpad=8)
    cbar.ax.tick_params(labelsize=10.4)

    fig.text(0.49, 0.018, "DIV-S6 sequence 1519–1535:   F V A V I M D N F D Y L T R D W S",
             ha="center", va="bottom", fontsize=10.8, fontfamily="Arial", color="#222222")

    out_svg = OUT_DIR / "Supplementary_Figure_S2.svg"
    out_png = OUT_DIR / "Supplementary_Figure_S2.png"
    fig.savefig(out_svg, format="svg", facecolor="white")
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    im = Image.open(out_png)
    print(f"Saved: {out_svg} and {out_png} ({im.size}, 300 dpi)")


if __name__ == "__main__":
    build_figure()
