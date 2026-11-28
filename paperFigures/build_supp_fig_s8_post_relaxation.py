import os
#!/usr/bin/env python3
"""Build Supplementary Figure S8: Cross-channel post-relaxation validation across all 18 cohorts (9,000 r10 models)."""
import re
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import data_access
from shared.dataset_selection import filtered_masked_distance_path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
UNRLX = Path(os.environ.get("VGIC_UNRELAXED_DATA_ROOT", os.environ.get("VGIC_DATA_ROOT", ".")))
RLX = Path(os.environ.get("VGIC_RELAXED_DATA_ROOT", os.environ.get("VGIC_DATA_ROOT", ".")))
V20 = Path(os.environ.get("VGIC_POST_RELAX_AUDIT_DIR", str(REPO_ROOT / "analysis" / "post_relaxation" / "outputs")))
OUT = Path(os.environ.get("VGIC_FIGS8_OUT", str(V20 / "FigS8_AllChannels_PostRelaxation_Validation.png")))
OUT.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.5,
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

def load_kv_r10(root, bg, masked):
    b = bg.lower()
    if masked:
        if root == UNRLX:
            prev_roots = list(data_access.EXTRA_ROOTS)
            prev_pset = os.environ.get("VGIC_PROTOCOL_SET")
            try:
                data_access.EXTRA_ROOTS = [UNRLX]
                os.environ["VGIC_PROTOCOL_SET"] = "unrelaxed"
                dp = data_access.resolve(filtered_masked_distance_path(REPO_ROOT, "kv21", bg))
            finally:
                data_access.EXTRA_ROOTS = prev_roots
                if prev_pset is None:
                    os.environ.pop("VGIC_PROTOCOL_SET", None)
                else:
                    os.environ["VGIC_PROTOCOL_SET"] = prev_pset
        else:
            dp = list((root / "kv21/dataDistances").glob(f"*{b}*common99*structural_interface_qc.csv"))[0]
        tp = list((root / "kv21/dataDistances").glob(f"*{b}*common99*topology_verdicts.csv"))[0]
        sp = root / f"kv21/dataDistances/side_chain_20261122/Kv2.1_{b}_masked_common99_50pct_nexus_side_chain_main.csv"
    else:
        dp = root / f"kv21/dataDistances/26-02-11_Kv2.1_{b}_vanillaAF2_distances_all_ok_rmsd_3A_structural_interface_qc.csv"
        tp = root / f"kv21/dataDistances/26-02-11_Kv2.1_{b}_vanilla_topology_verdicts.csv"
        sp = root / f"kv21/dataDistances/side_chain_20261122/Kv2.1_{b}_vanilla_nexus_side_chain_main.csv"
    df = pd.read_csv(dp, low_memory=False)
    mcol = [c for c in df.columns if "pdb" in c.lower() or "file" in c.lower()][0]
    parsed = parse_traj(df[mcol])
    df["traj"] = [x[0] for x in parsed]
    df["rec"] = [x[1] for x in parsed]
    topo = pd.read_csv(tp)
    tcol = [c for c in topo.columns if any(k in c.lower() for k in ["pdb", "file", "model"])][0]
    topo["traj"] = [x[0] for x in parse_traj(topo[tcol])]
    topo["bn"] = topo[tcol].map(lambda x: Path(str(x)).name)
    df["bn"] = df[mcol].map(lambda x: Path(str(x)).name)
    if (root == UNRLX):
        ok_bns = set(topo.loc[topo["topology_ok"] == True, "bn"])
        df = df[df["bn"].isin(ok_bns)].copy()
        sub = df[df["rec"] >= 0]
        df = sub.loc[sub.groupby("traj")["rec"].idxmax()].copy()
    else:
        ok_tr = set(topo.loc[topo["topology_ok"] == True, "traj"])
        df = df[df["traj"].isin(ok_tr)].copy()
    e_cols = [f"CA_CA_{ch}_GLU425_CA-{ch}_ASN181_CA" for ch in "ABCD"]
    df["e423_max"] = df[e_cols].max(axis=1)
    if sp.exists():
        sc = pd.read_csv(sp)
        scol = [c for c in sc.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        sc["bn"] = sc[scol].map(lambda x: Path(str(x)).name)
        sc["traj"] = [x[0] for x in parse_traj(sc[scol])]
        key = "bn" if root == UNRLX else "traj"
        new_c = [c for c in sc.columns if c not in df.columns]
        df = df.merge(sc[[key] + new_c].drop_duplicates(key), on=key, how="left")
    return df

fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.4), dpi=260)
fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.08, wspace=0.25, hspace=0.32)

# ================= PANEL A: ALL 18 COHORTS MOLPROBITY CLASHSCORE =================
ax = axes[0, 0]
mp18 = pd.read_csv(V20 / "v20_molprobity_18cohorts_pre_vs_post.csv")
labels = [f"{r.channel} {r.cohort.replace('_masked_v3',' msk').replace('_masked_c99',' msk').replace('_masked_v1',' std').replace('_masked_v2',' res').replace('_vanilla',' van')}" for r in mp18.itertuples()]
y = np.arange(len(mp18))[::-1]
ch_colors = {"Cav1.2": "#2A6F97", "Kv2.1": "#1B8A5A", "Nav1.5": "#8C3B6C"}
cols = [ch_colors[c] for c in mp18["channel"]]

ax.hlines(y, mp18["rlx_med"], mp18["unrlx_med"], color="#BDC3C7", lw=2.0, zorder=1)
ax.scatter(mp18["unrlx_med"], y, s=42, facecolors="white", edgecolors=cols, lw=1.6, zorder=3, label="Unrelaxed r10")
ax.scatter(mp18["rlx_med"], y, s=46, color=cols, zorder=4, label="ColabFold Amber relaxed r10")
for yi, r in zip(y, mp18.itertuples()):
    ax.text(r.unrlx_med + 1.35, yi, f"{r.unrlx_med:.1f} → {r.rlx_med:.2f} (−{r.pct_reduction:.0f}%)", va="center", ha="left", fontsize=7.2, color="#2C3E50")
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=7.6)
ax.set_xlim(0, 68)
ax.set_ylim(-1.1, 17.9)
ax.set_xlabel("Median MolProbity clashscore (clashes per 1,000 atoms)")
ax.set_title("A  Global steric clashscore collapse across all 18 cohorts (9,000 r10 models)", fontweight="bold", loc="left", pad=8)
ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)
ax.axvline(5.0, color="#7F8C8D", ls=":", lw=0.9)
ax.text(5.5, -0.85, "High-res ref (<5)", fontsize=7.3, color="#5D6D7E", va="bottom", fontweight="bold")

# ================= PANEL B: KV2.1 E423-N179 SURVIVAL (PRE vs POST RELAX) =================
ax = axes[0, 1]
kv_sets = [
    ("WT masked", "WT", True, "#4A5568"),
    ("L403A masked", "L403A", True, "#2B6CB0"),
    ("F412L vanilla", "F412L", False, "#D69E2E"),
    ("F412L masked", "F412L", True, "#006B57"),
]
grid = np.linspace(9.5, 16.5, 400)
for lbl, bg, msk, col in kv_sets:
    du = load_kv_r10(UNRLX, bg, msk)["e423_max"].to_numpy()
    dr = load_kv_r10(RLX, bg, msk)["e423_max"].to_numpy()
    su = np.array([(du >= x).mean() * 100 for x in grid])
    sr = np.array([(dr >= x).mean() * 100 for x in grid])
    ax.plot(grid, su, color=col, ls="--", lw=1.7, alpha=0.65, label=f"{lbl} unrelaxed r10")
    ax.plot(grid, sr, color=col, ls="-", lw=2.4, label=f"{lbl} relaxed r10 (N={len(dr)})")

ax.axvline(13.36, color="#C0392B", ls="-.", lw=1.15)
ax.axvline(14.17, color="#B7791F", ls="--", lw=1.15)
ax.text(13.30, 96, "Valley\n13.36 Å", ha="right", va="top", fontsize=7.8, color="#A93226", fontweight="bold")
ax.text(14.23, 96, "8SDA\n14.17 Å", ha="left", va="top", fontsize=7.8, color="#9A6700", fontweight="bold")
ax.text(14.30, 56, "F412L masked r10:\nUnrlx: 44.3% / 35.0%\nRlx:   44.6% / 34.7%\nCliff's δ = +0.985",
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.35", fc="#F0FDF4", ec="#006B57", lw=0.9))
ax.set_xlim(9.5, 16.5)
ax.set_ylim(-2, 103)
ax.set_xlabel("Max subunit E423–N179 Cα distance (Å)")
ax.set_ylabel("Tetramers ≥ distance (%)")
ax.set_title("B  Kv2.1 F412L elongation survives Amber relaxation intact (Step-4 r10)", fontweight="bold", loc="left", pad=8)
ax.legend(loc="lower left", fontsize=7.1, ncol=1, frameon=True, framealpha=0.92)

# ================= PANEL C: KV2.1 F412L NEXUS CLASH CLEARANCE & COMPACT vs ELONG =================
ax = axes[1, 0]
fm_u = load_kv_r10(UNRLX, "F412L", True)
fm_r = load_kv_r10(RLX, "F412L", True)

def get_l403(df):
    c405 = [c for c in df.columns if "LEU414A-" in c and "LEU405" in c and not c.endswith("A")]
    return df[c405].min(axis=1).to_numpy()

u_comp = get_l403(fm_u[fm_u["e423_max"] < 13.36])
u_elng = get_l403(fm_u[fm_u["e423_max"] >= 14.17])
r_comp = get_l403(fm_r[fm_r["e423_max"] < 13.36])
r_elng = get_l403(fm_r[fm_r["e423_max"] >= 14.17])

data_c = [u_comp, r_comp, u_elng, r_elng]
pos_c = [1, 2, 3.4, 4.4]
cols_c = ["#E07A5F", "#3D405B", "#81B29A", "#006B57"]
bp = ax.boxplot(data_c, positions=pos_c, widths=0.55, patch_artist=True, showfliers=False,
                medianprops=dict(color="white", lw=2.0), whiskerprops=dict(lw=1.2), capprops=dict(lw=1.2))
for patch, col in zip(bp["boxes"], cols_c):
    patch.set_facecolor(col); patch.set_alpha(0.85)
rng = np.random.default_rng(7)
for p, vals, col in zip(pos_c, data_c, cols_c):
    jit = rng.normal(0, 0.08, size=len(vals))
    ax.scatter(p + jit, vals, s=9, color=col, alpha=0.35, edgecolors="none", zorder=2)

ax.axhline(2.0, color="#C0392B", ls="--", lw=1.2)
ax.text(4.85, 2.08, "Severe overlap (<2.0 Å)", ha="right", va="bottom", fontsize=7.8, color="#C0392B", fontweight="bold")
ax.set_xticks(pos_c)
ax.set_xticklabels([
    f"Compact\nunrlx\n(<2Å: {(u_comp<2).mean()*100:.1f}%)",
    f"Compact\nrelaxed\n(<2Å: {(r_comp<2).mean()*100:.1f}%)",
    f"Elongated ≥14.17\nunrlx\n(<2Å: {(u_elng<2).mean()*100:.1f}%)",
    f"Elongated ≥14.17\nrelaxed\n(<2Å: {(r_elng<2).mean()*100:.1f}%)",
], fontsize=7.8)
ax.set_ylabel("L412–L403 neighbor side-chain distance (Å)")
ax.set_ylim(0.5, 6.2)
ax.set_title("C  F412L L412–L403 clashes confined to compact mode & 100% cleared", fontweight="bold", loc="left", pad=8)

# ================= PANEL D: NAV1.5 & CAV1.2 POST-RELAXATION PRESERVATION =================
ax = axes[1, 1]
# Compare key functional percentages pre- vs post-relaxation across Nav1.5, Cav1.2, and Kv2.1
g406_master = pd.read_csv(REPO_ROOT / "cav12" / "dataExtra" / "g406r_relaxation" / "g406r_relaxation_master.csv")
g406_amber = g406_master[g406_master["relax_mode"].eq("colabfold_amber")]
g406_van = g406_amber[g406_amber["protocol"].eq("vanilla")]
g406_msk = g406_amber[g406_amber["protocol"].eq("masked_v3_50pct")]
nav_rlx = pd.read_csv(V20 / "v20_nav15_relaxed_summary.csv").set_index("cohort")

cats = [
    "Nav1.5\nWT van\n(IFM <15 Å)",
    "Nav1.5\nWT std\n(IFM <15 Å)",
    "Nav1.5\nWT res\n(IFM <15 Å)",
    "Cav1.2\nG406R van\n(R406 ≥2 Å)",
    "Cav1.2\nG406R msk\n(R406 ≥2 Å)",
    "Kv2.1\nF412L msk\n(≥14.17 Å)",
]
pre_vals = [
    57.4,
    0.7,
    9.1,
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
w = 0.36
b1 = ax.bar(x - w/2, pre_vals, w, color="#95A5A6", edgecolor="#2C3E50", lw=0.8, label="Unrelaxed r10")
b2 = ax.bar(x + w/2, post_vals, w, color="#2A6F97", edgecolor="#1B4965", lw=0.8, label="ColabFold Amber relaxed r10")
for bar in b1:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#4A5568")
for bar in b2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#1B4965", fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(cats, fontsize=7.6)
ax.set_ylim(0, 114)
ax.set_ylabel("Percentage of QC-qualified r10 structures (%)")
ax.set_title("D  Functional phenotypes preserved while steric overlaps clear (all 3 channels)", fontweight="bold", loc="left", pad=8)
ax.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.92)

fig.suptitle("Cross-Channel Post-Relaxation Validation: All 18 Cohorts (9,000 ColabFold Amber r10 Models)", fontsize=12.8, fontweight="bold", y=0.965)
fig.savefig(OUT, dpi=260)
print("Saved", OUT)
