#!/usr/bin/env python3
"""Manuscript Fig. 7C/7D panels for the 50% Cav1.2 Timothy-syndrome ensembles.

By default (``VGIC_PROTOCOL_SET=relaxed``, or when pointed at the ColabFold
Amber-relaxed r10 data root via ``VGIC_DATA_ROOT``), both panels show the
post-relaxation r10 trajectories (n = 500 per cohort), matching main Figure 7C–D
of the manuscript while pre-relaxation steric overlaps and GBn2 sensitivity are
reported in Supplementary Figure S3.

7C: shortest side-chain non-hydrogen distance from R406 to T1531, D1533, D1528
    and F1527 in G406R vanilla (left half) and masked (right half) ensembles.
7D: S402 Cα distance to V1520, I1523, M1524 and D1528 (DIV-S6 N → C sequence
    order) in G402S vanilla and masked ensembles, with centered WT experimental
    references (8WE6, 8HLP, 8FD7).

Outputs: ``cav12/dataDistances/analysis/figures/fig7{c,d}_*.{png,pdf}`` and the
plotted summary tables in ``cav12/dataDistances/analysis/tables/``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared import data_access  # noqa: E402
from shared.dataset_selection import filtered_masked_distance_path  # noqa: E402
from shared.mutation_contact_analysis import cav12_experimental_shortest_distances  # noqa: E402
from shared.plotting import CAV12_PALETTE, experimental_reference_style  # noqa: E402
from shared.side_chain_supplements import apply_side_chain_supplement  # noqa: E402

mpl.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "svg.fonttype": "none",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.0,
})

VANILLA = {
    "G406R": "cav12/dataDistances/26-07-25_Cav1.2_g406r_vanillaAF2_distances_all_ok_rmsd_3A.csv",
    "G402S": "cav12/dataDistances/26-02-10_Cav12_g402s_vanillaAF2_distances_all_ok_rmsd_3A.csv",
}
PANELS = {
    "G406R": dict(
        site=406, residue="ARG406", label="R406",
        partners=["THR1531", "ASP1533", "ASP1528", "PHE1527"],
        column="shortest_ARG406-{partner}", exp_column="Shortest distance (Å)",
        xlabel="Partner of R406",
        ylabel="Shortest side-chain heavy-atom distance (Å)",
        stem="fig7c_g406r_r406_shortest_distances", experimental=False,
    ),
    "G402S": dict(
        site=402, residue="SER402", label="S402",
        partners=["VAL1520", "ILE1523", "MET1524", "ASP1528"],
        column="CA_SER402_CA-{partner}_CA", exp_column="Cα distance (Å)",
        xlabel="Partner of S402 (DIV-S6, N → C)",
        ylabel="Cα distance (Å)", stem="fig7d_g402s_s402_ca_distances", experimental=True,
    ),
}
ONE = {"THR": "T", "ASP": "D", "PHE": "F", "ILE": "I", "VAL": "V", "MET": "M"}


def short(partner: str) -> str:
    return ONE[partner[:3]] + partner[3:]


def is_relaxed_mode() -> bool:
    proto = os.environ.get("VGIC_PROTOCOL_SET", "").strip().lower()
    data_root = os.environ.get("VGIC_DATA_ROOT", "").strip().lower()
    return proto == "relaxed" or "relaxed" in data_root


def load(mutant: str, protocol: str) -> pd.DataFrame:
    if protocol == "vanilla":
        requested = VANILLA[mutant]
    else:
        requested = filtered_masked_distance_path(ROOT, "cav12", mutant)
    path = data_access.resolve(requested)
    frame = pd.read_csv(path, low_memory=False)
    extra = Path(str(path).replace("_all_ok_rmsd_3A", "_extra_all_ok_rmsd_3A"))
    if extra.is_file():
        companion = pd.read_csv(extra, low_memory=False)
        companion = companion[[c for c in companion if c == "pdb_file" or c not in frame]]
        frame = frame.merge(companion, on="pdb_file", how="left")
    if not is_relaxed_mode():
        frame = apply_side_chain_supplement(frame, Path(str(requested)).name)
    return frame


def build(mutant: str, spec: dict) -> pd.DataFrame:
    relaxed = is_relaxed_mode()
    rows = []
    counts = {}
    for protocol in ("vanilla", "masked"):
        frame = load(mutant, protocol)
        counts[protocol] = len(frame)
        for partner in spec["partners"]:
            values = pd.to_numeric(frame[spec["column"].format(partner=partner)], errors="coerce").dropna()
            rows.append(pd.DataFrame({
                "Mutant": mutant, "Protocol": protocol, "Partner": short(partner),
                "Distance (Å)": values.to_numpy(),
            }))
    table = pd.concat(rows, ignore_index=True)
    if spec["experimental"]:
        experimental = cav12_experimental_shortest_distances(ROOT, spec["site"], spec["partners"])
        experimental["Partner"] = experimental["Partner"].map(short)
    else:
        experimental = pd.DataFrame(columns=["Structure", "Partner", spec["exp_column"]])

    order = [short(p) for p in spec["partners"]]
    colors = {"vanilla": CAV12_PALETTE[f"{mutant}_VAN"], "masked": CAV12_PALETTE[f"{mutant}_HM"]}

    fig, ax = plt.subplots(figsize=(7.6, 5.2), facecolor="white")
    ax.set_facecolor("white")
    sns.violinplot(
        data=table, x="Partner", y="Distance (Å)", hue="Protocol", order=order,
        hue_order=["vanilla", "masked"], split=True, inner="quartile", cut=0,
        density_norm="width", palette=colors, linewidth=0.95, width=0.78, ax=ax,
    )
    if ax.get_legend() is not None:
        ax.get_legend().remove()

    if not spec["experimental"]:
        ax.axhline(4.0, color="#555555", linestyle="--", linewidth=1.15, zorder=1)
        ax.axhline(2.0, color="#B03A2E", linestyle=":", linewidth=1.20, alpha=0.85, zorder=1)
        ax.text(-0.47, 4.16, "4 Å proximity guide", ha="left", va="bottom", fontsize=9.8, color="#444444")
        ax.text(3.46, 1.84, "2 Å overlap flag", ha="right", va="top", fontsize=9.6, color="#A03226")
        ax.set_ylim(0.95, 10.6)
        ax.set_xlim(-0.52, 3.52)
        handles = [
            Patch(facecolor=colors[p], edgecolor="#444444", linewidth=0.8, label=f"{mutant} | {p} (n={counts[p]:,})")
            for p in ("vanilla", "masked")
        ]
        ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="#FAFAFA",
                  edgecolor="#D8DCE0", fontsize=10.0, borderpad=0.35)
    else:
        handles = [
            Patch(facecolor=colors[p], edgecolor="#444444", linewidth=0.8, label=f"{mutant} | {p}")
            for p in ("vanilla", "masked")
        ]
        for k, (reference, part) in enumerate(experimental.groupby("Structure", sort=False)):
            style = experimental_reference_style(reference, k)
            for i, partner in enumerate(order):
                values = part.loc[part["Partner"].eq(partner), spec["exp_column"]]
                ax.scatter(np.full(len(values), i), values, marker=style["marker"], s=70,
                           facecolor="white", edgecolor=style["color"], linewidth=1.6, zorder=8)
            handles.append(Line2D([0], [0], linestyle="", marker=style["marker"], markerfacecolor="white",
                                  markeredgecolor=style["color"], markeredgewidth=1.6, markersize=8.2,
                                  label=f"{reference} | WT"))
        ax.set_ylim(4.3, 15.1)
        ax.set_xlim(-0.52, 3.56)
        ax.legend(handles=handles, loc="upper center", ncol=3, frameon=True, facecolor="#FAFAFA",
                  edgecolor="#D8DCE0", fontsize=9.4, borderpad=0.32, columnspacing=0.85)

    suffix = " (Amber r10)" if relaxed else ""
    ax.set_xlabel(spec["xlabel"], fontsize=11.6)
    ax.set_ylabel(spec["ylabel"], fontsize=11.6)
    ax.set_title(f"Cav1.2 | {mutant} | {spec['label']}-centered distances{suffix}", fontsize=12.4, fontweight="bold", pad=9)
    ax.tick_params(axis="both", labelsize=10.6)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", linewidth=0.45, alpha=0.35, color="#CCCCCC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    figures = ROOT / "cav12/dataDistances/analysis/figures"
    tables = ROOT / "cav12/dataDistances/analysis/tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(figures / f"{spec['stem']}.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    summary = table.groupby(["Protocol", "Partner"])["Distance (Å)"].agg(
        n="size", median="median",
        within_4A=lambda s: float((s <= 4).mean()), below_2A=lambda s: float((s < 2).mean()),
    ).reset_index()
    summary["protocol_set"] = "colabfold_amber_r10" if relaxed else "unrelaxed_all_ok3"
    summary.to_csv(tables / f"{spec['stem']}_summary.csv", index=False)
    experimental.to_csv(tables / f"{spec['stem']}_experimental.csv", index=False)
    return summary


def main() -> None:
    for mutant, spec in PANELS.items():
        print(f"=== {mutant} ({'Amber r10 relaxed' if is_relaxed_mode() else 'unrelaxed'}) ===")
        print(build(mutant, spec).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
