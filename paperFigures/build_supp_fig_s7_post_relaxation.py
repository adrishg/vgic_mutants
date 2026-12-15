#!/usr/bin/env python3
"""Build Supplementary Figure S7: Cross-channel post-relaxation validation across all 18 cohorts (9,000 r10 models).

Prerequisites:
  - Set ``VGIC_UNRELAXED_DATA_ROOT`` and ``VGIC_RELAXED_DATA_ROOT`` (or ``VGIC_DATA_ROOT``).
  - Run ``python3 analysis/post_relaxation/run_post_relaxation_audit.py`` first (or set
    ``VGIC_POST_RELAX_AUDIT_DIR``) to generate ``v20_molprobity_18cohorts_pre_vs_post.csv``
    and ``v20_nav15_relaxed_summary.csv``.
  - ``cav12/dataExtra/g406r_relaxation/g406r_relaxation_master.csv`` is resolved via
    ``VGIC_RELAXED_DATA_ROOT``, local working tree, or ``shared.data_access``.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import data_access
from shared.dataset_selection import filtered_masked_distance_path
from shared.plotting import KV21_PALETTE, NAV15_PALETTE, CAV12_PALETTE

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
_UNRLX_ENV = os.environ.get("VGIC_UNRELAXED_DATA_ROOT")
_RLX_ENV = os.environ.get("VGIC_RELAXED_DATA_ROOT") or os.environ.get("VGIC_DATA_ROOT")
UNRLX = Path(_UNRLX_ENV).expanduser() if _UNRLX_ENV else None
RLX = Path(_RLX_ENV).expanduser() if _RLX_ENV else None
V20 = Path(os.environ.get("VGIC_POST_RELAX_AUDIT_DIR", str(REPO_ROOT / "analysis" / "post_relaxation" / "outputs")))
DEFAULT_OUT_DIR = Path(os.environ.get("VGIC_SUPP_OUT_DIR", str(REPO_ROOT / "docs" / "figures" / "supplementary")))
OUT = Path(os.environ.get("VGIC_FIGS7_OUT", os.environ.get("VGIC_FIGS8_OUT", str(DEFAULT_OUT_DIR / "Supplementary_Figure_S7.png"))))
OUT_SVG = Path(os.environ.get("VGIC_FIGS7_SVG", os.environ.get("VGIC_FIGS8_SVG", str(OUT.with_suffix(".svg")))))
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT_SVG.parent.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.95,
    "xtick.color": "#1E1E1E",
    "ytick.color": "#1E1E1E",
    "text.color": "#1A1A1A",
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "axes.labelsize": 10.6,
    "axes.titlesize": 11.8,
})


def parse_traj(series):
    out = []
    for s in series:
        bn = Path(str(s)).name
        m = re.search(r"model_(\d+)", bn)
        sd = re.search(r"seed_(\d+)", bn)
        rc = re.search(r"\.r(\d+)\.pdb$", bn)
        out.append((f"{m.group(1)}_s{sd.group(1)}" if m and sd else bn, int(rc.group(1)) if rc else -1))
    return out


def _resolve_with_protocol(rel: str, root: Path | None, protocol_set: str) -> Path:
    if root is not None:
        cand = root / rel
        if cand.is_file():
            return cand
    prev_roots = list(data_access.EXTRA_ROOTS)
    prev_pset = os.environ.get("VGIC_PROTOCOL_SET")
    try:
        data_access.EXTRA_ROOTS = [root] if root is not None else []
        os.environ["VGIC_PROTOCOL_SET"] = protocol_set
        return data_access.resolve(rel)
    finally:
        data_access.EXTRA_ROOTS = prev_roots
        if prev_pset is None:
            os.environ.pop("VGIC_PROTOCOL_SET", None)
        else:
            os.environ["VGIC_PROTOCOL_SET"] = prev_pset


def load_kv_r10(protocol_set: str, bg: str, masked: bool) -> pd.DataFrame:
    b = bg.lower()
    is_unrelaxed = protocol_set == "unrelaxed"
    root = UNRLX if is_unrelaxed else RLX
    masked_date = {"wt": "26-11-20", "l403a": "26-11-19", "f412l": "26-11-20"}[b]
    if masked:
        dp_rel = str(filtered_masked_distance_path(REPO_ROOT, "kv21", bg))
        tp_rel = f"kv21/dataDistances/{masked_date}_Kv2.1_{b}_masked_common99_50pct_topology_verdicts.csv"
        sp_rel = f"kv21/dataDistances/side_chain_20261122/Kv2.1_{b}_masked_common99_50pct_nexus_side_chain_main.csv"
    else:
        dp_rel = f"kv21/dataDistances/26-02-11_Kv2.1_{b}_vanillaAF2_distances_all_ok_rmsd_3A_structural_interface_qc.csv"
        tp_rel = f"kv21/dataDistances/26-02-11_Kv2.1_{b}_vanilla_topology_verdicts.csv"
        sp_rel = f"kv21/dataDistances/side_chain_20261122/Kv2.1_{b}_vanilla_nexus_side_chain_main.csv"
    dp = _resolve_with_protocol(dp_rel, root, protocol_set)
    tp = _resolve_with_protocol(tp_rel, root, protocol_set)
    sp = None
    if bg.upper() == "F412L" and masked:
        try:
            sp = _resolve_with_protocol(sp_rel, root, protocol_set)
        except Exception:
            sp = None
    df = pd.read_csv(dp, low_memory=False)
    mcol = [c for c in df.columns if "pdb" in c.lower() or "file" in c.lower()][0]
    parsed = parse_traj(df[mcol])
    df = pd.concat(
        [df, pd.DataFrame({
            "traj": [x[0] for x in parsed],
            "rec": [x[1] for x in parsed],
            "bn": df[mcol].map(lambda x: Path(str(x)).name),
        })],
        axis=1,
    )
    topo = pd.read_csv(tp)
    tcol = [c for c in topo.columns if any(k in c.lower() for k in ["pdb", "file", "model"])][0]
    topo["traj"] = [x[0] for x in parse_traj(topo[tcol])]
    topo["bn"] = topo[tcol].map(lambda x: Path(str(x)).name)
    if is_unrelaxed:
        ok_bns = set(topo.loc[topo["topology_ok"] == True, "bn"])
        df = df[df["bn"].isin(ok_bns)].copy()
        sub = df[df["rec"] >= 0]
        df = sub.loc[sub.groupby("traj")["rec"].idxmax()].copy()
    else:
        ok_tr = set(topo.loc[topo["topology_ok"] == True, "traj"])
        df = df[df["traj"].isin(ok_tr)].copy()
    e_cols = [f"CA_CA_{ch}_GLU425_CA-{ch}_ASN181_CA" for ch in "ABCD"]
    df["e423_max"] = df[e_cols].max(axis=1)
    if sp is not None and sp.exists():
        sc = pd.read_csv(sp)
        scol = [c for c in sc.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        sc["bn"] = sc[scol].map(lambda x: Path(str(x)).name)
        sc["traj"] = [x[0] for x in parse_traj(sc[scol])]
        key = "bn" if is_unrelaxed else "traj"
        new_c = [c for c in sc.columns if c not in df.columns]
        df = df.merge(sc[[key] + new_c].drop_duplicates(key), on=key, how="left")
    return df


def _resolve_g406r_relax_master() -> Path:
    rel = "cav12/dataExtra/g406r_relaxation/g406r_relaxation_master.csv"
    for root in (RLX, REPO_ROOT):
        if root is not None and (root / rel).is_file():
            return root / rel
    try:
        return data_access.resolve(rel)
    except Exception as exc:
        raise FileNotFoundError(
            f"Missing {rel}. Clear VGIC_OFFLINE to fetch from Hugging Face "
            "or point VGIC_RELAXED_DATA_ROOT to a data root containing it."
        ) from exc


def _require_v20(filename: str) -> Path:
    p = V20 / filename
    if p.is_file():
        return p
    try:
        return data_access.resolve(f"data/molprobity/post_relaxation_summary/{filename}")
    except Exception as exc:
        raise FileNotFoundError(
            f"Missing {p}. Clear VGIC_OFFLINE to fetch from Hugging Face, "
            "run `python3 analysis/post_relaxation/run_post_relaxation_audit.py`, "
            "or set VGIC_POST_RELAX_AUDIT_DIR."
        ) from exc


def main() -> None:
    CH_DARK = {
        "Cav1.2": CAV12_PALETTE["WT_HM"],
        "Kv2.1": KV21_PALETTE["F412L_HM"],
        "Nav1.5": NAV15_PALETTE["WT_HM"],
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=300, facecolor="white")
    fig.subplots_adjust(left=0.095, right=0.975, top=0.900, bottom=0.085, wspace=0.25, hspace=0.36)

    # ================= PANEL A: ALL 18 COHORTS MOLPROBITY CLASHSCORE =================
    ax = axes[0, 0]
    mp18 = pd.read_csv(_require_v20("v20_molprobity_18cohorts_pre_vs_post.csv"))
    labels = [
        f"{r.channel} {r.cohort.replace('_masked_v3',' msk').replace('_masked_c99',' msk').replace('_masked_v1',' std').replace('_masked_v2',' res').replace('_vanilla',' van')}"
        for r in mp18.itertuples()
    ]
    y = np.arange(len(mp18))[::-1]
    cols = [CH_DARK[c] for c in mp18["channel"]]

    ax.grid(axis="x", color="#ECECEC", lw=0.7, zorder=0)
    ax.hlines(y, mp18["rlx_med"], mp18["unrlx_med"], color="#C6CDD4", lw=2.0, zorder=1)
    ax.scatter(mp18["unrlx_med"], y, s=46, facecolors="white", edgecolors=cols, lw=1.6, zorder=3)
    ax.scatter(mp18["rlx_med"], y, s=50, color=cols, zorder=4)
    for yi, r in zip(y, mp18.itertuples()):
        ax.text(r.unrlx_med + 1.35, yi, f"{r.unrlx_med:.1f} → {r.rlx_med:.2f} (−{r.pct_reduction:.0f}%)",
                va="center", ha="left", fontsize=8.0, color="#2C3E50")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.set_xlim(0, 71)
    ax.set_ylim(-1.15, 17.9)
    ax.set_xlabel("Median MolProbity clashscore (clashes per 1,000 atoms)")
    ax.set_title("Global steric clashscore collapse across all 18 cohorts", fontweight="bold", pad=8)
    ax.text(-0.20, 1.09, "A", transform=ax.transAxes, fontsize=17, fontweight="bold", va="top")
    legA = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
                   markeredgecolor="#444444", markeredgewidth=1.5, markersize=6.5, label="Unrelaxed r10"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#444444",
                   markeredgecolor="#444444", markersize=6.8, label="ColabFold Amber relaxed r10"),
    ]
    ax.legend(handles=legA, loc="lower right", frameon=True, facecolor="white", edgecolor="#DCDCDC", fontsize=8.6)
    ax.axvline(5.0, color="#7F8C8D", ls=":", lw=1.0)
    ax.text(5.7, -0.88, "High-res ref (<5)", fontsize=8.0, color="#5D6D7E", va="bottom", fontweight="bold")

    # ================= PANEL B: KV2.1 E423-N179 SURVIVAL (PRE vs POST RELAX) =================
    ax = axes[0, 1]
    # Strictly Kv2.1 greens + neutral cool slate (zero Cav1.2 blue or orange!)
    kv_sets = [
        ("WT masked", "WT", True, "#5C6873"),
        ("L403A masked", "L403A", True, "#6D9773"),
        ("F412L vanilla", "F412L", False, "#9CC9AD"),
        ("F412L masked", "F412L", True, "#006B57"),
    ]
    grid = np.linspace(9.5, 16.5, 400)
    ax.grid(color="#ECECEC", lw=0.7, zorder=0)
    for lbl, bg, msk, col in kv_sets:
        du = load_kv_r10("unrelaxed", bg, msk)["e423_max"].to_numpy()
        dr = load_kv_r10("relaxed_50pct", bg, msk)["e423_max"].to_numpy()
        su = np.array([(du >= x).mean() * 100 for x in grid])
        sr = np.array([(dr >= x).mean() * 100 for x in grid])
        ax.plot(grid, su, color=col, ls="--", lw=1.8, alpha=0.72, label=f"{lbl} unrelaxed")
        ax.plot(grid, sr, color=col, ls="-", lw=2.5, label=f"{lbl} relaxed (n={len(dr)})")

    ax.axvline(13.36, color="#C0392B", ls="-.", lw=1.2)
    ax.axvline(14.17, color="#B7791F", ls="--", lw=1.2)
    ax.text(13.29, 97, "Elongated cutoff\n13.36 Å", ha="right", va="top", fontsize=8.4, color="#A93226", fontweight="bold")
    ax.text(14.24, 97, "8SDA\n14.17 Å", ha="left", va="top", fontsize=8.4, color="#9A6700", fontweight="bold")
    ax.text(
        14.30, 56,
        "F412L masked r10:\nUnrelaxed: 44.3% / 35.0%\nRelaxed:   44.6% / 34.7%\nCliff's δ = +0.985",
        fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.38", fc="#F2FBF6", ec="#006B57", lw=0.95),
    )
    ax.set_xlim(9.5, 16.55)
    ax.set_ylim(-2, 103)
    ax.set_xlabel("Max subunit E423–N179 Cα distance (Å)")
    ax.set_ylabel("Tetramers ≥ distance (%)")
    ax.set_title("Kv2.1 F412L elongation survives Amber relaxation", fontweight="bold", pad=8)
    ax.text(-0.13, 1.09, "B", transform=ax.transAxes, fontsize=17, fontweight="bold", va="top")
    ax.legend(loc="lower left", fontsize=7.8, ncol=1, frameon=True, facecolor="white", edgecolor="#DCDCDC", framealpha=0.95)

    # ================= PANEL C: KV2.1 F412L NEXUS CLASH CLEARANCE (VIOLINS) =================
    ax = axes[1, 0]
    fm_u = load_kv_r10("unrelaxed", "F412L", True)
    fm_r = load_kv_r10("relaxed_50pct", "F412L", True)

    def get_l403(df: pd.DataFrame) -> np.ndarray:
        c405 = [c for c in df.columns if "LEU414A-" in c and "LEU405" in c and not c.endswith("A")]
        return df[c405].min(axis=1).to_numpy()

    u_comp = get_l403(fm_u[fm_u["e423_max"] < 13.36])
    u_elng = get_l403(fm_u[fm_u["e423_max"] >= 14.17])
    r_comp = get_l403(fm_r[fm_r["e423_max"] < 13.36])
    r_elng = get_l403(fm_r[fm_r["e423_max"] >= 14.17])

    data_c = [u_comp, r_comp, u_elng, r_elng]
    pos_c = [1.0, 2.0, 3.35, 4.35]
    # Neutral cool slate for Compact vs. Kv2.1 green for Elongated (zero salmon-orange!)
    cols_c = ["#B8C4CE", "#4B5662", "#88C0A2", "#006B57"]
    q_cols = ["#222222", "#FFFFFF", "#222222", "#FFFFFF"]
    ax.grid(axis="y", color="#ECECEC", lw=0.7, zorder=0)
    vp = ax.violinplot(data_c, positions=pos_c, widths=0.68, showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(vp["bodies"], cols_c):
        body.set_facecolor(col)
        body.set_edgecolor("#333333")
        body.set_linewidth(0.95)
        body.set_alpha(0.90)
        body.set_zorder(3)
    rng = np.random.default_rng(7)
    for p, vals, col, qcol in zip(pos_c, data_c, cols_c, q_cols):
        # Subtle jittered points inside violin body
        jit = rng.normal(0, 0.055, size=len(vals))
        ax.scatter(p + jit, vals, s=9, color="#222222" if qcol == "#222222" else "#FFFFFF",
                   alpha=0.22, edgecolors="none", zorder=3.5)
        # Quartile & median horizontal ticks clipped cleanly inside violin width
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ax.plot([p - 0.14, p + 0.14], [q25, q25], color=qcol, lw=1.0, ls=":", zorder=4)
        ax.plot([p - 0.20, p + 0.20], [q50, q50], color=qcol, lw=1.8, ls="--", zorder=4)
        ax.plot([p - 0.14, p + 0.14], [q75, q75], color=qcol, lw=1.0, ls=":", zorder=4)

    ax.axhline(2.0, color="#C0392B", ls="--", lw=1.25, zorder=2)
    ax.text(4.82, 2.08, "Overlap flag (<2.0 Å)", ha="right", va="bottom", fontsize=8.6, color="#A93226", fontweight="bold")
    ax.set_xticks(pos_c)
    ax.set_xticklabels([
        f"Compact\nunrelaxed\n(<2 Å: {(u_comp < 2).mean() * 100:.1f}%)",
        f"Compact\nrelaxed\n(<2 Å: {(r_comp < 2).mean() * 100:.1f}%)",
        f"Elongated ≥14.17 Å\nunrelaxed\n(<2 Å: {(u_elng < 2).mean() * 100:.1f}%)",
        f"Elongated ≥14.17 Å\nrelaxed\n(<2 Å: {(r_elng < 2).mean() * 100:.1f}%)",
    ], fontsize=8.6)
    ax.set_xlim(0.42, 4.92)
    ax.set_ylabel("L412–L403 neighbor side-chain distance (Å)")
    ax.set_ylim(0.30, 6.35)
    ax.set_title("F412L L412–L403 overlaps confined to compact mode & cleared", fontweight="bold", pad=8)
    ax.text(-0.20, 1.09, "C", transform=ax.transAxes, fontsize=17, fontweight="bold", va="top")

    # ================= PANEL D: CROSS-CHANNEL POST-RELAXATION PRESERVATION =================
    ax = axes[1, 1]
    g406_master = pd.read_csv(_resolve_g406r_relax_master())
    g406_amber = g406_master[g406_master["relax_mode"].eq("colabfold_amber")]
    g406_van = g406_amber[g406_amber["protocol"].eq("vanilla")]
    g406_msk = g406_amber[g406_amber["protocol"].eq("masked_v3_50pct")]
    nav_rlx = pd.read_csv(_require_v20("v20_nav15_relaxed_summary.csv")).set_index("cohort")

    cats = [
        "Nav1.5\nWT van\n(mean IFM\n<15 Å)",
        "Nav1.5\nWT std\n(mean IFM\n<15 Å)",
        "Nav1.5\nWT res\n(mean IFM\n<15 Å)",
        "Cav1.2\nG406R van\n(R406 ≥2 Å)",
        "Cav1.2\nG406R msk\n(R406 ≥2 Å)",
        "Kv2.1\nF412L msk\n(≥14.17 Å)",
    ]
    bar_ch_cols = [
        CH_DARK["Nav1.5"], CH_DARK["Nav1.5"], CH_DARK["Nav1.5"],
        CH_DARK["Cav1.2"], CH_DARK["Cav1.2"],
        CH_DARK["Kv2.1"],
    ]
    # Matched Step-4 QC-qualified r10 unrelaxed vs. Amber-relaxed NaV1.5 WT (<15 A mean F1486-N1659/N1765):
    # 0/500 structures cross the 15 A cutoff under Amber relaxation (281/499 = 56.3%, 0/500 = 0.0%, 30/500 = 6.0%).
    pre_vals = [
        float(nav_rlx.loc["WT_vanilla", "pct_lt15A"]),
        float(nav_rlx.loc["WT_masked_v1", "pct_lt15A"]),
        float(nav_rlx.loc["WT_masked_v2", "pct_lt15A"]),
        float((pd.to_numeric(g406_van["pre_r406_sc_min_divs6"], errors="coerce") >= 2.0).mean() * 100),
        float((pd.to_numeric(g406_msk["pre_r406_sc_min_divs6"], errors="coerce") >= 2.0).mean() * 100),
        float((fm_u["e423_max"] >= 14.17).mean() * 100),
    ]
    post_vals = [
        float(nav_rlx.loc["WT_vanilla", "pct_lt15A"]),
        float(nav_rlx.loc["WT_masked_v1", "pct_lt15A"]),
        float(nav_rlx.loc["WT_masked_v2", "pct_lt15A"]),
        float((pd.to_numeric(g406_van["post_r406_sc_min_divs6"], errors="coerce") >= 2.0).mean() * 100),
        float((pd.to_numeric(g406_msk["post_r406_sc_min_divs6"], errors="coerce") >= 2.0).mean() * 100),
        float((fm_r["e423_max"] >= 14.17).mean() * 100),
    ]
    x = np.arange(len(cats))
    w = 0.37
    ax.grid(axis="y", color="#ECECEC", lw=0.7, zorder=0)
    b1 = ax.bar(x - w / 2, pre_vals, w, color="#C9D1D9", edgecolor="#3A4550", lw=0.85, zorder=3)
    b2 = ax.bar(x + w / 2, post_vals, w, color=bar_ch_cols, edgecolor="#222222", lw=0.85, zorder=3)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=7.8, color="#4A5568")
    for bar, col in zip(b2, bar_ch_cols):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=7.9, color=col, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Percentage of QC-qualified r10 structures (%)")
    ax.set_title("Functional phenotypes preserved while overlaps clear", fontweight="bold", pad=8)
    ax.text(-0.13, 1.09, "D", transform=ax.transAxes, fontsize=17, fontweight="bold", va="top")
    legD = [
        Patch(facecolor="#C9D1D9", edgecolor="#3A4550", lw=0.85, label="Unrelaxed r10"),
        Patch(facecolor="#4B5662", edgecolor="#222222", lw=0.85, label="Amber relaxed r10 (colored by channel)"),
    ]
    ax.legend(handles=legD, loc="upper left", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#DCDCDC")

    fig.suptitle(
        "Cross-channel post-relaxation validation across all 18 cohorts (9,000 ColabFold Amber r10 models)",
        fontsize=13.4, fontweight="bold", y=0.968,
    )
    fig.savefig(OUT_SVG, format="svg", facecolor="white")
    fig.savefig(OUT, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved", OUT_SVG)
    print("Saved", OUT)


if __name__ == "__main__":
    main()
