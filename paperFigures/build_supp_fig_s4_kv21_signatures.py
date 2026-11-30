#!/usr/bin/env python3
"""Build compact, publication-grade Supplementary Figure S4 (formerly S5):
Subunit-resolved Kv2.1 experimental signatures in Step-4 topology-filtered WT and L403A ensembles (A-G).

Polish upgrades:
  - Panel letters A-G aligned directly inline with each subplot title (minimal vertical whitespace!).
  - Compact overall aspect ratio (13.6 x 10.8 in) with zero wasted margins.
  - Clear 3-item legend included for BOTH upper panels (A-C) AND lower panels (E-G).
  - Clean titles without '(topology-filtered)', crisp cell gridlines in D, 100% pure Arial.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("VGIC_UNRELAXED_DATA_ROOT", os.environ.get("VGIC_DATA_ROOT", str(REPO))))
D_KV = DATA_ROOT / "kv21" / "dataDistances"
OUT_DIR = Path(os.environ.get("VGIC_SUPP_OUT_DIR", str(REPO / "docs" / "figures" / "supplementary")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["VGIC_DATA_ROOT"] = str(DATA_ROOT)
os.environ.setdefault("VGIC_PROTOCOL_SET", "unrelaxed")
sys.path.insert(0, str(REPO))

from shared import data_access
from shared.dataset_selection import filtered_masked_distance_path
from shared.plotting import ensemble_protocol_palette


def load_kv21_topo_map() -> dict[str, set[str]]:
    out = {}
    for bg in ("WT", "L403A"):
        b = bg.lower()
        for is_m in (False, True):
            if is_m:
                p = data_access.resolve(filtered_masked_distance_path(REPO, "kv21", bg))
                tf = list(D_KV.glob(f"*{b}*common99*topology_verdicts.csv"))[0]
            else:
                p = D_KV / f"26-02-11_Kv2.1_{b}_vanillaAF2_distances_all_ok_rmsd_3A_structural_interface_qc.csv"
                tf = D_KV / f"26-02-11_Kv2.1_{b}_vanilla_topology_verdicts.csv"
            df = pd.read_csv(p, usecols=lambda c: "pdb" in c.lower() or "model_name" in c.lower() or "file" in c.lower())
            bns = set(df.iloc[:, 0].map(lambda x: Path(str(x)).name))
            topo = pd.read_csv(tf, usecols=["pdb_file", "topology_ok"])
            ok = set(topo.loc[topo["topology_ok"] == True, "pdb_file"].map(lambda x: Path(str(x)).name))
            out[f"{b}_{'masked' if is_m else 'vanilla'}"] = bns & ok
    return out


def main() -> None:
    topo_map = load_kv21_topo_map()

    metrics_info = [
        ("kink_angle_deg", "PIP/S6 kink angle (°)"),
        ("whole_s6_rotation_vs_8SD3_deg", "Whole-S6 rotation (°)"),
        ("I401_azimuth_deg", "I401 azimuth (°)"),
        ("I405_azimuth_deg", "I405 azimuth (°)"),
        ("I401_pore_facing_score", "I401 pore-facing score"),
        ("I405_pore_facing_score", "I405 pore-facing score"),
        ("linker_radial_distance_A", "S4–S5 radial position (Å)"),
        ("linker_residue_ca_displacement_max_A", "Max linker Cα displacement (Å)"),
        ("F412_sidechain_centroid_displacement_vs_8SD3_A", "F412 side-chain displacement (Å)"),
        ("F412_L316_same_shortest_heavy_A", "F412–L316 contact (Å)"),
        ("F412_L329_neighbor_shortest_heavy_A", "F412–L329 contact (Å)"),
        ("F412_403_neighbor_shortest_heavy_A", "F412–403 neighbor contact (Å)"),
    ]
    metric_cols = [m[0] for m in metrics_info]
    usecols = ["dataset", "condition", "protocol", "canonical_subunit", "seed", "model_number", "source_path"] + metric_cols
    df = pd.read_csv(
        DATA_ROOT / "kv21" / "dataExtra" / "kv21_l403a_conformational_metrics_chain_resolved.csv",
        usecols=usecols, low_memory=False,
    )
    exp8sd3 = df[df["dataset"] == "8SD3"].set_index("canonical_subunit")
    exp8sda = df[df["dataset"] == "8SDA"].set_index("canonical_subunit")
    exp_delta = {m: {s: float(exp8sda.loc[s, m] - exp8sd3.loc[s, m]) for s in "ABCD"} for m in metric_cols}

    pred = df[df["condition"].isin(["wt", "l403a"]) & df["protocol"].isin(["vanilla", "masked"])].copy()
    pred["bn"] = pred["source_path"].map(lambda x: Path(str(x)).name)
    valid_sets = {
        ("wt", "vanilla"): topo_map["wt_vanilla"],
        ("wt", "masked"): topo_map["wt_masked"],
        ("l403a", "vanilla"): topo_map["l403a_vanilla"],
        ("l403a", "masked"): topo_map["l403a_masked"],
    }
    pred = pred[pred.apply(lambda r: r["bn"] in valid_sets[(r["condition"], r["protocol"])], axis=1)].copy()

    traj = pred.groupby(["condition", "protocol", "canonical_subunit", "seed", "model_number"], as_index=False)[metric_cols].median()
    by_seed = traj.groupby(["condition", "protocol", "canonical_subunit", "seed"], as_index=False)[metric_cols].mean()

    rng = np.random.default_rng(20261124)

    def delta_boot(metric: str, sub: str, prot: str, n_boot: int = 1000):
        w = by_seed[(by_seed["condition"] == "wt") & (by_seed["protocol"] == prot) & (by_seed["canonical_subunit"] == sub)][metric].dropna().to_numpy()
        l = by_seed[(by_seed["condition"] == "l403a") & (by_seed["protocol"] == prot) & (by_seed["canonical_subunit"] == sub)][metric].dropna().to_numpy()
        est = float(l.mean() - w.mean())
        boots = l[rng.integers(0, len(l), (n_boot, len(l)))].mean(axis=1) - w[rng.integers(0, len(w), (n_boot, len(w)))].mean(axis=1)
        return est, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    err_mat = np.zeros((len(metrics_info), 8))
    col_labels = [f"{s}\n{prot.capitalize()}" for s in "ABCD" for prot in ("vanilla", "masked")]
    stats_cache = {}
    for ri, (m, _) in enumerate(metrics_info):
        for si, s in enumerate("ABCD"):
            ed = exp_delta[m][s]
            for pi, prot in enumerate(("vanilla", "masked")):
                est, lo, hi = delta_boot(m, s, prot)
                stats_cache[(m, s, prot)] = (est, lo, hi, ed)
                if abs(ed) > 0.05:
                    ne = 1.0 if est * ed <= 0 else float(np.clip(abs(est - ed) / abs(ed), 0.0, 1.0))
                else:
                    ne = float(np.clip(abs(est - ed) / 0.25, 0.0, 1.0))
                err_mat[ri, si * 2 + pi] = ne

    pal = ensemble_protocol_palette("kv21", "l403a")

    mpl.rcParams.update({
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E1E1E",
        "ytick.color": "#1E1E1E",
        "text.color": "#1A1A1A",
    })
    sns.set_style("whitegrid", {
        "grid.color": "#ECECEC",
        "grid.linewidth": 0.7,
        "axes.edgecolor": "#555555",
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
    })

    # Tight, compressed height (13.6 x 10.9 in) with inline letters & dual legends!
    fig = plt.figure(figsize=(13.6, 10.9), dpi=300, facecolor="white")

    gs1 = fig.add_gridspec(1, 3, left=0.072, right=0.975, top=0.945, bottom=0.768, wspace=0.24)
    axD = fig.add_axes([0.215, 0.348, 0.675, 0.342])
    caxD = fig.add_axes([0.903, 0.356, 0.013, 0.326])
    gs3 = fig.add_gridspec(1, 3, left=0.072, right=0.975, top=0.254, bottom=0.088, wspace=0.24)

    def plot_frac_panel(ax, letter, title, metric, raw_mode=False):
        xs = np.arange(4)
        for prot, off, col in [("vanilla", -0.14, pal["Vanilla"]), ("masked", 0.14, pal["Masked"])]:
            ys, ylo, yhi = [], [], []
            for s in "ABCD":
                est, lo, hi, ed = stats_cache[(metric, s, prot)]
                if raw_mode:
                    ys.append(est); ylo.append(est - lo); yhi.append(hi - est)
                else:
                    scale = ed if abs(ed) > 0.05 else np.nan
                    if np.isfinite(scale):
                        f_est = est / scale
                        f_lo, f_hi = sorted([lo / scale, hi / scale])
                        ys.append(f_est); ylo.append(max(0, f_est - f_lo)); yhi.append(max(0, f_hi - f_est))
                    else:
                        ys.append(np.nan); ylo.append(0); yhi.append(0)
            ax.errorbar(
                xs + off, ys, yerr=[ylo, yhi], fmt="o", color=col, markersize=7.0,
                markeredgecolor="#2A2A2A", markeredgewidth=0.5,
                elinewidth=1.65, capsize=3.0, zorder=5,
            )
        if raw_mode:
            eds = [exp_delta[metric][s] for s in "ABCD"]
            ax.scatter(xs, eds, marker="D", s=62, facecolor="white", edgecolor="#111111", lw=1.45, zorder=6)
            ax.set_ylabel("Pore-facing-score change", fontsize=10.5, fontweight="medium")
        else:
            ax.scatter(xs, [1.0] * 4, marker="D", s=62, facecolor="white", edgecolor="#111111", lw=1.45, zorder=6)
            ax.set_ylabel("Fraction of experimental change", fontsize=10.5, fontweight="medium")
        ax.axhline(0.0, ls="--", color="#555555", lw=1.0)
        ax.set_xticks(xs)
        ax.set_xticklabels(list("ABCD"), fontsize=10.5)
        ax.tick_params(axis="y", labelsize=9.8)
        ax.xaxis.grid(False)
        # Align bold panel letter directly inline on the exact baseline of the subplot title!
        ax.set_title(title, fontsize=11.8, fontweight="bold", pad=8)
        ax.text(-0.215, 1.055, letter, transform=ax.transAxes, fontsize=16, fontweight="bold", va="bottom", ha="left")
        sns.despine(ax=ax)

    axA = fig.add_subplot(gs1[0, 0])
    plot_frac_panel(axA, "A", "PIP/S6 kink geometry", "kink_angle_deg")
    axB = fig.add_subplot(gs1[0, 1])
    plot_frac_panel(axB, "B", "I401 orientation toward pore", "I401_pore_facing_score")
    axC = fig.add_subplot(gs1[0, 2])
    plot_frac_panel(axC, "C", "I405 orientation toward pore", "I405_pore_facing_score", raw_mode=True)

    def make_leg_handles():
        return [
            Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
                   markeredgecolor="#111111", markeredgewidth=1.45, markersize=6.8, label="Experiment: 8SD3 → 8SDA"),
            Line2D([0], [0], marker="o", color=pal["Vanilla"], markeredgecolor="#2A2A2A", markeredgewidth=0.5,
                   lw=1.65, markersize=6.8, label="Vanilla: WT → L403A"),
            Line2D([0], [0], marker="o", color=pal["Masked"], markeredgecolor="#2A2A2A", markeredgewidth=0.5,
                   lw=1.65, markersize=6.8, label="Targeted masking: WT → L403A"),
        ]

    # Upper legend neatly below Row 1 (A-C)
    leg1 = fig.legend(
        handles=make_leg_handles(), loc="center", ncol=3, frameon=True, facecolor="white",
        edgecolor="#DCDCDC", fontsize=9.8, bbox_to_anchor=(0.525, 0.728),
        handlelength=1.5, columnspacing=1.6,
    )
    fig.add_artist(leg1)

    # Panel D: Subunit-resolved target-error heatmap (letter D inline with D title!)
    hdf = pd.DataFrame(err_mat, index=[m[1] for m in metrics_info], columns=col_labels)
    sns.heatmap(
        hdf, annot=True, fmt=".2f", cmap="Greens", vmin=0.0, vmax=1.0,
        cbar=True, cbar_ax=caxD,
        linewidths=0.75, linecolor="white",
        annot_kws={"fontsize": 9.3, "fontweight": "semibold"}, ax=axD,
    )
    for txt, val in zip(axD.texts, err_mat.ravel()):
        txt.set_color("#FFFFFF" if val >= 0.56 else "#141414")
    for xsep in (2, 4, 6):
        axD.axvline(xsep, color="#1A1A1A", lw=1.6)
    axD.set_xlabel("Canonical subunit and protocol", fontsize=10.6, fontweight="medium", labelpad=3)
    axD.set_ylabel("")
    axD.set_title("Experimental-target error across subunit-resolved conformational panel",
                  fontsize=12.0, fontweight="bold", pad=8)
    # Place D inline with Panel D's title at the exact same left x as A & E!
    axD.text(-0.295, 1.022, "D", transform=axD.transAxes, fontsize=16, fontweight="bold", va="bottom", ha="left")
    axD.tick_params(axis="y", rotation=0, labelsize=9.6, length=0, pad=6)
    axD.tick_params(axis="x", rotation=0, labelsize=9.6, length=0, pad=4)
    caxD.set_ylabel("Normalized experimental-target error\n(0 = exact recovery; 1 = no/opposing recovery)",
                    fontsize=9.4, labelpad=7)
    caxD.tick_params(labelsize=9.0)

    # Row 3 (Panels E, F, G)
    axE = fig.add_subplot(gs3[0, 0])
    plot_frac_panel(axE, "E", "Whole-S6 rotation", "whole_s6_rotation_vs_8SD3_deg")
    axF = fig.add_subplot(gs3[0, 1])
    plot_frac_panel(axF, "F", "S4–S5 linker displacement", "linker_residue_ca_displacement_max_A")
    axG = fig.add_subplot(gs3[0, 2])
    plot_frac_panel(axG, "G", "F412-centered displacement", "F412_sidechain_centroid_displacement_vs_8SD3_A")
    for ax in (axE, axF, axG):
        ax.set_xlabel("Canonical subunit", fontsize=10.3, fontweight="medium", labelpad=3)

    # Lower legend neatly below Row 3 (E-G) so lower panels have their own immediate legend!
    fig.legend(
        handles=make_leg_handles(), loc="center", ncol=3, frameon=True, facecolor="white",
        edgecolor="#DCDCDC", fontsize=9.8, bbox_to_anchor=(0.525, 0.022),
        handlelength=1.5, columnspacing=1.6,
    )

    svg_p = OUT_DIR / "Supplementary_Figure_S4.svg"
    png_p = OUT_DIR / "Supplementary_Figure_S4.png"
    fig.savefig(svg_p, format="svg", facecolor="white")
    fig.savefig(png_p, dpi=300, facecolor="white")
    plt.close(fig)
    print("Wrote", svg_p)
    print("Wrote", png_p)


if __name__ == "__main__":
    main()
