#!/usr/bin/env python3
"""Build unified 6-panel (A-F) Supplementary Figure S5 (combining former S6 A-D + former S4 E-F):
Cross-channel structural breadth, sampling-depth convergence, trajectory retention,
split-half W1 replication, and WT-mutant effect sizes across all primary VGIC cohorts.

Layout (compact 3-row full-page grid, 100% pure Arial, strict channel colors):
  Row 1 (A, B):
    A: Coordinate-level normalized IQR breadth (Vanilla top light vs. Masked bottom dark), all 8 cohorts.
    B: Sampling-depth convergence (20 seeds top hatched vs. 50 seeds bottom solid + 100-seed diamond), all 8 cohorts.
  Row 2 (C, D):
    C: Retained trajectories per recycle (r1-r10, 500 nominal) across all 8 cohorts (Vanilla & Masked), shaded by %.
    D: Split-half seed replication (seeds 1-50 vs. 51-100) of coordinate-level raw W1 & normalized W1 rankings.
  Row 3 (E, F) [former S4]:
    E: Median seed-balanced WT-mutant W1 (A) across all 5 WT-mutant contrasts (Vanilla vs. Masked).
    F: Median WT-mutant W1 / pooled IQR (dimensionless) across all 5 WT-mutant contrasts.

Outputs:
  - Supplementary_Figure_S5.svg
  - Supplementary_Figure_S5.png (300 dpi)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import gaussian_kde, spearmanr, wasserstein_distance

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("VGIC_UNRELAXED_DATA_ROOT", os.environ.get("VGIC_DATA_ROOT", str(REPO))))
D_KV = ROOT / "kv21" / "dataDistances"
OUT_DIR = Path(os.environ.get("VGIC_SUPP_OUT_DIR", str(REPO / "docs" / "figures" / "supplementary")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["VGIC_DATA_ROOT"] = str(ROOT)
os.environ.setdefault("VGIC_PROTOCOL_SET", "unrelaxed")
sys.path.insert(0, str(REPO))

from shared import data_access
from shared.dataset_selection import filtered_masked_distance_path
from shared.plotting import KV21_PALETTE, NAV15_PALETTE, CAV12_PALETTE

COHORTS = [
    ("Kv2.1", "WT", "kv21"),
    ("Kv2.1", "L403A", "kv21"),
    ("Kv2.1", "F412L", "kv21"),
    ("Nav1.5", "WT", "nav15"),
    ("Nav1.5", "QQQ", "nav15"),
    ("Cav1.2", "WT", "cav12"),
    ("Cav1.2", "G402S", "cav12"),
    ("Cav1.2", "G406R", "cav12"),
]

CH_COLORS = {
    "Kv2.1": (KV21_PALETTE["WT_VAN"], KV21_PALETTE["WT_HM"]),
    "Nav1.5": (NAV15_PALETTE["WT_VAN"], NAV15_PALETTE["WT_HM"]),
    "Cav1.2": (CAV12_PALETTE["WT_VAN"], CAV12_PALETTE["WT_HM"]),
}


def parse_meta(df: pd.DataFrame, mcol: str):
    bn = df[mcol].map(lambda x: Path(str(x)).name)
    m = bn.str.extract(r"model_(\d+)")[0].astype(int)
    s = bn.str.extract(r"seed_(\d+)")[0].astype(int)
    r = bn.str.extract(r"\.r(\d+)\.")[0].astype(int)
    return bn, m, s, r


def load_pair(channel: str, bg: str):
    if channel == "kv21":
        b = bg.lower()
        p_van = D_KV / f"26-02-11_Kv2.1_{b}_vanillaAF2_distances_all_ok_rmsd_3A_structural_interface_qc.csv"
        tf_van = D_KV / f"26-02-11_Kv2.1_{b}_vanilla_topology_verdicts.csv"
        p_msk = data_access.resolve(filtered_masked_distance_path(REPO, "kv21", bg))
        tf_msk = list(D_KV.glob(f"*{b}*common99*topology_verdicts.csv"))[0]
        dv = pd.read_csv(p_van, low_memory=False)
        dm = pd.read_csv(p_msk, low_memory=False)
        mv = [c for c in dv.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        mm = [c for c in dm.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        dv_bn, dv_m, dv_s, dv_r = parse_meta(dv, mv)
        dm_bn, dm_m, dm_s, dm_r = parse_meta(dm, mm)
        dv = pd.concat([dv, pd.DataFrame({"bn": dv_bn, "model": dv_m, "seed": dv_s, "recycle": dv_r})], axis=1)
        dm = pd.concat([dm, pd.DataFrame({"bn": dm_bn, "model": dm_m, "seed": dm_s, "recycle": dm_r})], axis=1)
        tv = pd.read_csv(tf_van, usecols=["pdb_file", "topology_ok"])
        tm = pd.read_csv(tf_msk, usecols=["pdb_file", "topology_ok"])
        dv = dv[dv["bn"].isin(set(tv.loc[tv["topology_ok"] == True, "pdb_file"].map(lambda x: Path(str(x)).name)))].copy()
        dm = dm[dm["bn"].isin(set(tm.loc[tm["topology_ok"] == True, "pdb_file"].map(lambda x: Path(str(x)).name)))].copy()
        dist_cols = [c for c in dv.columns if c in dm.columns and (c.startswith("shortest_") or c.startswith("CA_"))]
        if bg == "WT":
            for is_m, dcur in [(False, dv), (True, dm)]:
                sup = D_KV / "vsd_ca_20261122" / (
                    "Kv2.1_wt_masked_common99_50pct_F238_R310_CA_chains.csv" if is_m
                    else "Kv2.1_wt_vanilla_F238_R310_CA_chains.csv"
                )
                if sup.exists():
                    s = pd.read_csv(sup)
                    s["bn"] = s["pdb_file"].map(lambda x: Path(str(x)).name)
                    nc = [c for c in s.columns if c not in dcur.columns] + ["bn"]
                    if is_m:
                        dm = dm.merge(s[nc], on="bn", how="left")
                    else:
                        dv = dv.merge(s[nc], on="bn", how="left")
    elif channel == "nav15":
        b = bg.lower()
        p_van = ROOT / f"nav15/dataDistances/26-07-27_Nav15_{b}_vanilla{'AF2_' if bg == 'WT' else '_AF2_'}distances_all_ok_rmsd_3A.csv"
        p_msk = data_access.resolve(filtered_masked_distance_path(REPO, "nav15", bg, variant="v1"))
        dv = pd.read_csv(p_van, low_memory=False)
        dm = pd.read_csv(p_msk, low_memory=False)
        mv = [c for c in dv.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        mm = [c for c in dm.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        dv_bn, dv_m, dv_s, dv_r = parse_meta(dv, mv)
        dm_bn, dm_m, dm_s, dm_r = parse_meta(dm, mm)
        dv = pd.concat([dv, pd.DataFrame({"bn": dv_bn, "model": dv_m, "seed": dv_s, "recycle": dv_r})], axis=1)
        dm = pd.concat([dm, pd.DataFrame({"bn": dm_bn, "model": dm_m, "seed": dm_s, "recycle": dm_r})], axis=1)
        dist_cols = [c for c in dv.columns if c in dm.columns and (c.startswith("shortest_") or c.startswith("CA_"))]
    else:
        b = bg.lower()
        if bg == "G406R":
            p_van = ROOT / "cav12/dataDistances/26-07-25_Cav1.2_g406r_vanillaAF2_distances_all_ok_rmsd_3A.csv"
        else:
            p_van = ROOT / f"cav12/dataDistances/26-02-10_Cav12_{b}_vanillaAF2_distances_all_ok_rmsd_3A.csv"
        p_msk = data_access.resolve(filtered_masked_distance_path(REPO, "cav12", bg))
        dv = pd.read_csv(p_van, low_memory=False)
        dm = pd.read_csv(p_msk, low_memory=False)
        mv = [c for c in dv.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        mm = [c for c in dm.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        dv_bn, dv_m, dv_s, dv_r = parse_meta(dv, mv)
        dm_bn, dm_m, dm_s, dm_r = parse_meta(dm, mm)
        dv = pd.concat([dv, pd.DataFrame({"bn": dv_bn, "model": dv_m, "seed": dv_s, "recycle": dv_r})], axis=1)
        dm = pd.concat([dm, pd.DataFrame({"bn": dm_bn, "model": dm_m, "seed": dm_s, "recycle": dm_r})], axis=1)
        dist_cols = [c for c in dv.columns if c in dm.columns and (c.startswith("shortest_") or c.startswith("CA_"))]

    gv = dv.groupby(["model", "seed"], as_index=False)[dist_cols].median()
    gm = dm.groupby(["model", "seed"], as_index=False)[dist_cols].median()
    return dv, dm, gv, gm, dist_cols


def seed_reduced(df: pd.DataFrame, col: str) -> np.ndarray:
    sub = df[["seed", "model", col]].dropna()
    traj = sub.groupby(["seed", "model"], as_index=False)[col].median()
    by_s = traj.groupby("seed", as_index=False)[col].mean()
    return by_s[col].to_numpy(float)


def contrast_w1(wt_df: pd.DataFrame, mut_df: pd.DataFrame) -> tuple[float, float]:
    cand = [c for c in wt_df.columns if c in mut_df.columns and c.startswith("CA_")]
    w1s, norms = [], []
    for c in cand:
        a = seed_reduced(wt_df, c)
        b = seed_reduced(mut_df, c)
        if len(a) < 10 or len(b) < 10:
            continue
        w1 = float(wasserstein_distance(a, b))
        pooled = np.concatenate([a, b])
        iqr = float(np.percentile(pooled, 75) - np.percentile(pooled, 25))
        w1s.append(w1)
        if iqr > 1e-6:
            norms.append(w1 / iqr)
    return float(np.median(w1s)), float(np.median(norms))


def draw_horizontal_split_violin(
    ax: plt.Axes,
    y_center: float,
    top_vals: np.ndarray,
    bot_vals: np.ndarray,
    top_style: dict,
    bot_style: dict,
    height: float = 0.38,
    min_bw_span: float = 0.025,
    clip_max: float | None = None,
) -> None:
    seam_lo, seam_hi = np.inf, -np.inf
    for vals, direction, st in [(top_vals, -1.0, top_style), (bot_vals, +1.0, bot_style)]:
        v_raw = vals[np.isfinite(vals)]
        v_plot = np.clip(v_raw, None, clip_max) if clip_max is not None else v_raw
        vmin, vmax = float(v_plot.min()), float(v_plot.max())
        seam_lo = min(seam_lo, vmin)
        seam_hi = max(seam_hi, vmax)
        span = vmax - vmin
        if span < 1e-6:
            x_grid = np.linspace(vmin - min_bw_span, vmax + min_bw_span, 120)
            dens = np.exp(-0.5 * ((x_grid - vmin) / (min_bw_span * 0.30)) ** 2)
        else:
            pad = max(span * 0.015, min_bw_span * 0.12)
            x_grid = np.linspace(max(0.0, vmin - pad), vmax + pad, 240)
            kde = gaussian_kde(v_plot, bw_method="scott")
            dens = kde(x_grid)
            dens[0] = 0.0
            dens[-1] = 0.0
        if dens.max() > 0:
            dens = dens / dens.max() * height
        y_edge = y_center + direction * dens
        poly = ax.fill_between(
            x_grid, y_center, y_edge,
            facecolor=st["facecolor"], edgecolor=st["edgecolor"],
            linewidth=st.get("linewidth", 0.85), alpha=st.get("alpha", 0.96),
            hatch=st.get("hatch", None), zorder=3,
        )
        if st.get("hatch_color") is not None:
            poly.set_edgecolor(st["hatch_color"])
            ax.plot(x_grid, y_edge, color=st["edgecolor"], lw=st.get("linewidth", 0.95), zorder=3.5)

        qcol = st.get("qcolor", "#222222")
        for q, ls, lw in [(25, ":", 0.85), (50, "--", 1.20), (75, ":", 0.85)]:
            qv = float(np.percentile(v_raw, q))
            if clip_max is not None and qv > clip_max:
                continue
            local_h = float(np.interp(qv, x_grid, dens))
            ax.plot([qv, qv], [y_center, y_center + direction * local_h],
                    color=qcol, lw=lw, ls=ls, alpha=0.92, zorder=4)
    ax.plot([seam_lo, seam_hi], [y_center, y_center], color="#333333", lw=0.75, zorder=4)


def main() -> None:
    rng20 = np.random.default_rng(20261125)
    rng50 = np.random.default_rng(20261126)
    N_DRAWS = 200
    IQR_FLOOR = 0.1

    summary_rows, ret_cnt_rows, ret_pct_rows = [], [], []
    coord_van, coord_msk = {}, {}
    d20_ratio, d50_ratio = {}, {}
    raw_cache = {}

    for ch_lbl, bg, ch_key in COHORTS:
        dv, dm, gv, gm, cols = load_pair(ch_key, bg)
        raw_cache[(ch_lbl, bg, False)] = dv
        raw_cache[(ch_lbl, bg, True)] = dm

        sv = sorted(gv["seed"].unique())
        sm = sorted(gm["seed"].unique())
        Xv_full = gv[cols].to_numpy(dtype=float)
        Xm_full = gm[cols].to_numpy(dtype=float)

        iqr_v_full = np.percentile(Xv_full, 75, axis=0) - np.percentile(Xv_full, 25, axis=0)
        iqr_m_full = np.percentile(Xm_full, 75, axis=0) - np.percentile(Xm_full, 25, axis=0)
        iqr_p_full = np.percentile(np.vstack([Xv_full, Xm_full]), 75, axis=0) - np.percentile(np.vstack([Xv_full, Xm_full]), 25, axis=0)

        ok_p = iqr_p_full >= IQR_FLOOR
        nv_full = iqr_v_full[ok_p] / iqr_p_full[ok_p]
        nm_full = iqr_m_full[ok_p] / iqr_p_full[ok_p]
        valid_r = iqr_v_full >= 0.05
        full_ratio = float(np.median(iqr_m_full[valid_r] / iqr_v_full[valid_r]))

        v_by_seed = {s: gv.index[gv["seed"] == s].to_numpy() for s in sv}
        m_by_seed = {s: gm.index[gm["seed"] == s].to_numpy() for s in sm}

        def run_draws(k_seeds: int, rng_obj: np.random.Generator):
            ratios = []
            for _ in range(N_DRAWS):
                ds_v = rng_obj.choice(sv, size=min(k_seeds, len(sv)), replace=False)
                ds_m = rng_obj.choice(sm, size=min(k_seeds, len(sm)), replace=False)
                iv = np.concatenate([v_by_seed[s] for s in ds_v])
                im = np.concatenate([m_by_seed[s] for s in ds_m])
                Xv_d, Xm_d = Xv_full[iv], Xm_full[im]
                iqv = np.percentile(Xv_d, 75, axis=0) - np.percentile(Xv_d, 25, axis=0)
                iqm = np.percentile(Xm_d, 75, axis=0) - np.percentile(Xm_d, 25, axis=0)
                ok = iqv >= IQR_FLOOR
                ratios.append(float(np.median(iqm[ok] / iqv[ok])) if ok.any() else np.nan)
            return np.array(ratios)

        r20 = run_draws(20, rng20)
        r50 = run_draws(50, rng50)

        hv1, hv2 = sv[: len(sv) // 2], sv[len(sv) // 2 :]
        hm1, hm2 = sm[: len(sm) // 2], sm[len(sm) // 2 :]
        iv1 = np.concatenate([v_by_seed[s] for s in hv1])
        iv2 = np.concatenate([v_by_seed[s] for s in hv2])
        im1 = np.concatenate([m_by_seed[s] for s in hm1])
        im2 = np.concatenate([m_by_seed[s] for s in hm2])

        def calc_w1(Xv, Xm):
            w1 = np.array([wasserstein_distance(Xv[:, j], Xm[:, j]) for j in range(Xv.shape[1])])
            iqp = np.percentile(np.vstack([Xv, Xm]), 75, axis=0) - np.percentile(np.vstack([Xv, Xm]), 25, axis=0)
            return w1, w1 / np.maximum(iqp, IQR_FLOOR)

        w1_1, wn_1 = calc_w1(Xv_full[iv1], Xm_full[im1])
        w1_2, wn_2 = calc_w1(Xv_full[iv2], Xm_full[im2])
        rho_w1 = float(spearmanr(w1_1, w1_2).statistic)
        rho_wn = float(spearmanr(wn_1, wn_2).statistic)
        top20_w1 = len(set(np.argsort(w1_1)[-20:]) & set(np.argsort(w1_2)[-20:]))

        cname = f"{ch_lbl} {bg}"
        coord_van[cname], coord_msk[cname] = nv_full, nm_full
        d20_ratio[cname], d50_ratio[cname] = r20, r50

        summary_rows.append({
            "Cohort": cname, "Channel": ch_lbl, "Bg": bg, "n_coords": len(cols),
            "van_med": float(np.median(nv_full)), "msk_med": float(np.median(nm_full)),
            "full_ratio": full_ratio, "r20_med": float(np.nanmedian(r20)), "r50_med": float(np.nanmedian(r50)),
            "rho_w1": rho_w1, "rho_wn": rho_wn, "top20_w1": top20_w1,
        })
        for prot, dcur in [("Vanilla", dv), ("Masked", dm)]:
            rlbl = f"{cname} · {prot}"
            rc = {"Row": rlbl, "Channel": ch_lbl}
            rp = {"Row": rlbl, "Channel": ch_lbl}
            for r in range(1, 11):
                cnt = int(dcur[dcur["recycle"] == r][["seed", "model"]].drop_duplicates().shape[0])
                rc[str(r)] = cnt
                rp[str(r)] = 100.0 * cnt / 500.0
            ret_cnt_rows.append(rc)
            ret_pct_rows.append(rp)

    # Row 3 (Panels E-F): WT-mutant W1 and W1/IQR across 5 contrasts
    contrasts = [
        ("Kv2.1 L403A", "Kv2.1", "L403A"),
        ("Kv2.1 F412L", "Kv2.1", "F412L"),
        ("Nav1.5 QQQ", "Nav1.5", "QQQ"),
        ("Cav1.2 G402S", "Cav1.2", "G402S"),
        ("Cav1.2 G406R", "Cav1.2", "G406R"),
    ]
    w1_mat = np.zeros((len(contrasts), 2))
    iqr_mat = np.zeros((len(contrasts), 2))
    c_labels = [c[0] for c in contrasts]
    print("=== COMBINED SUPP FIG S5 PANELS E-F (WT-MUTANT W1 & W1/IQR) ===")
    for i, (lbl, ch, mut) in enumerate(contrasts):
        for j, is_m in enumerate((False, True)):
            w1, wn = contrast_w1(raw_cache[(ch, "WT", is_m)], raw_cache[(ch, mut, is_m)])
            w1_mat[i, j] = w1
            iqr_mat[i, j] = wn
        print(f"  {lbl:14s}: W1 {w1_mat[i,0]:.2f} -> {w1_mat[i,1]:.2f} A | W1/IQR {iqr_mat[i,0]:.2f} -> {iqr_mat[i,1]:.2f}")

    sdf = pd.DataFrame(summary_rows)
    ret_cnt = pd.DataFrame(ret_cnt_rows)
    ret_pct = pd.DataFrame(ret_pct_rows)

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
        "grid.color": "#EBEBEB",
        "grid.linewidth": 0.7,
        "axes.edgecolor": "#555555",
        "font.family": "Arial",
        "font.sans-serif": ["Arial"],
    })

    fig = plt.figure(figsize=(13.8, 14.8), dpi=300, facecolor="white")
    ys = np.arange(len(sdf))

    # ==================================================================
    # ROW 1: Panels A & B (y: 0.668 -> 0.916)
    # ==================================================================
    top1, bot1 = 0.914, 0.668
    axA = fig.add_axes([0.132, bot1, 0.402, top1 - bot1])
    axB = fig.add_axes([0.576, bot1, 0.402, top1 - bot1])
    for ax in (axA, axB):
        ax.axhline(2.5, color="#CCCCCC", lw=0.9, zorder=0)
        ax.axhline(4.5, color="#CCCCCC", lw=0.9, zorder=0)
        ax.invert_yaxis()
        ax.yaxis.grid(False)

    axA.axvline(1.0, color="#666666", lw=1.0, ls=":", zorder=1)
    for i, r in sdf.iterrows():
        c_light, c_dark = CH_COLORS[r["Channel"]]
        draw_horizontal_split_violin(
            axA, i, coord_van[r["Cohort"]], coord_msk[r["Cohort"]],
            top_style={"facecolor": c_light, "edgecolor": "#444444", "linewidth": 0.85, "qcolor": "#222222"},
            bot_style={"facecolor": c_dark, "edgecolor": "#2A2A2A", "linewidth": 0.85, "qcolor": "#FFFFFF"},
            height=0.39, min_bw_span=0.04, clip_max=2.35,
        )
        axA.text(2.44, i, f"{r['van_med']:.2f} → {r['msk_med']:.2f}",
                 ha="left", va="center", fontsize=8.9, color="#222222", fontweight="medium")
    axA.set_yticks(ys)
    axA.set_yticklabels([f"{r['Cohort']}  (n={r['n_coords']:,})" for _, r in sdf.iterrows()],
                        fontsize=10.2, fontweight="medium")
    for y0, y1, ch in [(0, 2, "Kv2.1"), (3, 4, "Nav1.5"), (5, 7, "Cav1.2")]:
        axA.plot([-0.012, -0.012], [y0 - 0.36, y1 + 0.36], color=CH_COLORS[ch][1], lw=4.0,
                 solid_capstyle="butt", transform=axA.get_yaxis_transform(), clip_on=False)
    axA.tick_params(axis="y", pad=10, length=0)
    axA.set_xlim(-0.04, 3.16)
    axA.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    axA.set_xticklabels(["0.0", "0.5", "1.0", "1.5", "2.0"], fontsize=10.2)
    axA.set_xlabel("Normalized coordinate breadth (IQR / pooled IQR)", fontsize=10.6, fontweight="medium", labelpad=4)
    axA.text(2.44, -0.58, "Van → Msk", ha="left", va="bottom", fontsize=8.6, color="#444444", fontweight="bold")
    axA.set_ylim(7.68, -0.76)
    axA.set_title("Protocol breadth across all coordinates (Vanilla vs. Masked)", fontsize=11.8, fontweight="bold", pad=27)
    legA = [
        Patch(facecolor="#D8E0D8", edgecolor="#444444", linewidth=0.9, label="Top half (light): Vanilla"),
        Patch(facecolor="#5B6E5B", edgecolor="#2A2A2A", linewidth=0.9, label="Bottom half (dark): Masked"),
    ]
    axA.legend(handles=legA, loc="lower center", bbox_to_anchor=(0.48, 1.008), ncol=2,
               frameon=True, facecolor="white", edgecolor="#DCDCDC", fontsize=9.1,
               handlelength=1.4, columnspacing=1.2)
    sns.despine(ax=axA)

    axB.axvline(1.0, color="#444444", lw=1.15, ls="--", zorder=1)
    for i, r in sdf.iterrows():
        c_light, c_dark = CH_COLORS[r["Channel"]]
        draw_horizontal_split_violin(
            axB, i, d20_ratio[r["Cohort"]], d50_ratio[r["Cohort"]],
            top_style={
                "facecolor": "#FFFFFF", "edgecolor": c_dark, "hatch_color": c_light,
                "hatch": "////", "linewidth": 1.05, "alpha": 1.0, "qcolor": "#222222",
            },
            bot_style={
                "facecolor": c_dark, "edgecolor": "#222222",
                "linewidth": 0.85, "alpha": 0.82, "qcolor": "#FFFFFF",
            },
            height=0.39, min_bw_span=0.025,
        )
        axB.scatter([r["full_ratio"]], [i], marker="D", s=24, facecolor="white",
                    edgecolor="#111111", linewidth=1.15, zorder=6)
        axB.text(2.44, i, f"{r['r20_med']:.2f} / {r['r50_med']:.2f} ({r['full_ratio']:.2f}×)",
                 ha="left", va="center", fontsize=8.7, color="#222222", fontweight="medium")
    axB.set_yticks(ys)
    axB.set_yticklabels([])
    axB.tick_params(axis="y", length=0)
    axB.set_xlim(0.24, 3.44)
    axB.set_xticks([0.5, 1.0, 1.5, 2.0])
    axB.set_xticklabels(["0.5×", "1.0×", "1.5×", "2.0×"], fontsize=10.2)
    axB.set_xlabel("Masked / vanilla IQR ratio (200 random draws)", fontsize=10.6, fontweight="medium", labelpad=4)
    axB.text(0.95, -0.58, "← Tighter", ha="right", va="bottom", fontsize=8.6, color="#555555", style="italic")
    axB.text(1.05, -0.58, "Broader →", ha="left", va="bottom", fontsize=8.6, color="#555555", style="italic")
    axB.text(2.44, -0.58, "20s / 50s (Full)", ha="left", va="bottom", fontsize=8.5, color="#444444", fontweight="bold")
    axB.set_ylim(7.68, -0.76)
    axB.set_title("Sampling-depth convergence (20 vs. 50 vs. 100 seeds)", fontsize=11.8, fontweight="bold", pad=27)
    legB = [
        Patch(facecolor="#FFFFFF", edgecolor="#555555", hatch="////", linewidth=0.95, label="Top (hatched): 20 seeds"),
        Patch(facecolor="#5B6773", edgecolor="#222222", linewidth=0.85, alpha=0.82, label="Bottom (filled): 50 seeds"),
        Line2D([0], [0], color="none", marker="D", markersize=5.2,
               markerfacecolor="white", markeredgecolor="#111111", markeredgewidth=1.15, label="100 seeds"),
    ]
    axB.legend(handles=legB, loc="lower center", bbox_to_anchor=(0.48, 1.008), ncol=3,
               frameon=True, facecolor="white", edgecolor="#DCDCDC", fontsize=8.7,
               handlelength=1.35, handletextpad=0.45, columnspacing=0.9)
    sns.despine(ax=axB)

    # ==================================================================
    # ROW 2: Panels C (Retention) & D (Split-half W1 replication)
    # ==================================================================
    top2, bot2 = 0.585, 0.312
    axC = fig.add_axes([0.168, bot2, 0.435, top2 - bot2])
    caxC = fig.add_axes([0.613, bot2 + 0.012, 0.011, (top2 - bot2) - 0.024])

    cols_r = [str(r) for r in range(1, 11)]
    mat_cnt = ret_cnt.set_index("Row")[cols_r]
    mat_pct = ret_pct.set_index("Row")[cols_r]
    annot_str = mat_cnt.map(lambda v: f"{int(v)}")

    slate_cmap = LinearSegmentedColormap.from_list(
        "neutral_slate", ["#F6F8FA", "#D8E1EA", "#94ABC0", "#4A6782", "#22364A"]
    )
    sns.heatmap(
        mat_pct, annot=annot_str, fmt="", cmap=slate_cmap, vmin=0.0, vmax=100.0,
        cbar=True, cbar_ax=caxC, cbar_kws={"label": "Retained (%)"},
        annot_kws={"fontsize": 8.6, "fontweight": "semibold"},
        linewidths=0.45, linecolor="white", ax=axC,
    )
    for txt, pct in zip(axC.texts, mat_pct.to_numpy().ravel()):
        txt.set_color("#FFFFFF" if pct >= 55.0 else "#141414")
    axC.axhline(6, color="#1A1A1A", lw=1.8)
    axC.axhline(10, color="#1A1A1A", lw=1.8)
    for ysep in (2, 4, 8, 12, 14):
        axC.axhline(ysep, color="#FFFFFF", lw=1.4)
    axC.set_xlabel("Recycle (nominal = 500 trajectories)", fontsize=10.4, fontweight="medium", labelpad=4)
    axC.set_ylabel("")
    axC.tick_params(axis="y", rotation=0, labelsize=9.0, length=0, pad=11)
    axC.tick_params(axis="x", rotation=0, labelsize=9.8, length=0, pad=4)
    for y0, y1, ch in [(0.15, 5.85, "Kv2.1"), (6.15, 9.85, "Nav1.5"), (10.15, 15.85, "Cav1.2")]:
        axC.plot([-0.012, -0.012], [y0, y1], color=CH_COLORS[ch][1], lw=4.0,
                 solid_capstyle="butt", transform=axC.get_yaxis_transform(), clip_on=False)
    caxC.set_ylabel("Retained (%)", fontsize=9.8, labelpad=5)
    caxC.set_yticks([0, 25, 50, 75, 100])
    caxC.tick_params(labelsize=9.0)
    axC.set_title("Retained trajectories per recycle (all 8 cohorts)", fontsize=11.8, fontweight="bold", pad=10)

    axD = fig.add_axes([0.745, bot2, 0.233, (top2 - bot2) - 0.020])
    axD.axhline(2.5, color="#CCCCCC", lw=0.9, zorder=0)
    axD.axhline(4.5, color="#CCCCCC", lw=0.9, zorder=0)
    axD.invert_yaxis()
    axD.yaxis.grid(False)
    for i, r in sdf.iterrows():
        c_light, c_dark = CH_COLORS[r["Channel"]]
        axD.plot([0.90, r["rho_w1"]], [i - 0.14, i - 0.14], color=c_dark, lw=2.4, zorder=3)
        axD.scatter([r["rho_w1"]], [i - 0.14], s=56, facecolor=c_dark, edgecolor="white", lw=0.8, zorder=5)
        axD.plot([0.90, r["rho_wn"]], [i + 0.14, i + 0.14], color=c_light, lw=2.4, zorder=3)
        axD.scatter([r["rho_wn"]], [i + 0.14], s=52, facecolor=c_light, edgecolor=c_dark, lw=1.0, zorder=5)
        axD.text(1.005, i, f"{r['top20_w1']}/20", ha="left", va="center", fontsize=8.8, color="#333333")
    axD.set_yticks(ys)
    axD.set_yticklabels([r["Cohort"] for _, r in sdf.iterrows()], fontsize=9.4, fontweight="medium")
    for y0, y1, ch in [(0, 2, "Kv2.1"), (3, 4, "Nav1.5"), (5, 7, "Cav1.2")]:
        axD.plot([-0.018, -0.018], [y0 - 0.34, y1 + 0.34], color=CH_COLORS[ch][1], lw=3.8,
                 solid_capstyle="butt", transform=axD.get_yaxis_transform(), clip_on=False)
    axD.tick_params(axis="y", pad=9, length=0)
    axD.set_xlim(0.90, 1.034)
    axD.set_xticks([0.90, 0.94, 0.98, 1.00])
    axD.set_xticklabels(["0.90", "0.94", "0.98", "1.00"], fontsize=9.6)
    axD.set_ylim(7.65, -0.78)
    axD.text(1.004, -0.58, "Top-20", ha="left", va="bottom", fontsize=8.4, color="#444444", fontweight="bold")
    axD.set_xlabel("Split-half Spearman ρ (seeds 1–50 vs. 51–100)", fontsize=10.2, fontweight="medium", labelpad=4)
    axD.set_title("Split-half W1 rank replication", fontsize=11.8, fontweight="bold", pad=25)
    legD = [
        Line2D([0], [0], color="#444444", lw=2.2, marker="o", markersize=6.0,
               markerfacecolor="#444444", markeredgecolor="white", label="Raw W1"),
        Line2D([0], [0], color="#B8C2CC", lw=2.2, marker="o", markersize=5.8,
               markerfacecolor="#D8E0E8", markeredgecolor="#444444", label="Normalized W1"),
    ]
    axD.legend(handles=legD, loc="lower center", bbox_to_anchor=(0.45, 1.005), ncol=2,
               frameon=False, fontsize=8.8, handlelength=1.4, columnspacing=1.1)
    sns.despine(ax=axD)

    # ==================================================================
    # ROW 3: Panels E & F (WT-mutant W1 & W1/IQR effect sizes, former S4!)
    # Same channel order as Rows 1-2: Kv2.1 -> Nav1.5 -> Cav1.2!
    # ==================================================================
    top3, bot3 = 0.228, 0.044
    axE = fig.add_axes([0.168, bot3, 0.300, top3 - bot3])
    caxE = fig.add_axes([0.480, bot3 + 0.008, 0.011, (top3 - bot3) - 0.016])
    axF = fig.add_axes([0.608, bot3, 0.300, top3 - bot3])
    caxF = fig.add_axes([0.920, bot3 + 0.008, 0.011, (top3 - bot3) - 0.016])

    hm_cols = ["Vanilla", "Masked"]
    sns.heatmap(
        pd.DataFrame(w1_mat, index=c_labels, columns=hm_cols),
        annot=True, fmt=".2f", cmap=slate_cmap, vmin=0.0, vmax=0.85,
        cbar=True, cbar_ax=caxE, cbar_kws={"label": "W1 (Å)"},
        linewidths=1.2, linecolor="white",
        annot_kws={"fontsize": 10.8, "fontweight": "semibold"}, ax=axE,
    )
    for txt, val in zip(axE.texts, w1_mat.ravel()):
        txt.set_color("#FFFFFF" if val >= 0.45 else "#141414")
    axE.axhline(2, color="#1A1A1A", lw=1.6)
    axE.axhline(3, color="#1A1A1A", lw=1.6)
    axE.set_title("WT–mutant median seed-balanced W1 (Å)", fontsize=11.8, fontweight="bold", pad=10)
    axE.tick_params(axis="y", rotation=0, labelsize=10.2, length=0, pad=11)
    axE.tick_params(axis="x", rotation=0, labelsize=10.4, length=0, pad=6)
    for y0, y1, ch in [(0.10, 1.90, "Kv2.1"), (2.10, 2.90, "Nav1.5"), (3.10, 4.90, "Cav1.2")]:
        axE.plot([-0.020, -0.020], [y0, y1], color=CH_COLORS[ch][1], lw=4.2,
                 solid_capstyle="butt", transform=axE.get_yaxis_transform(), clip_on=False)
    caxE.set_ylabel("W1 (Å)", fontsize=9.8, labelpad=5)
    caxE.tick_params(labelsize=9.0)

    sns.heatmap(
        pd.DataFrame(iqr_mat, index=c_labels, columns=hm_cols),
        annot=True, fmt=".2f", cmap=slate_cmap, vmin=0.0, vmax=0.90,
        cbar=True, cbar_ax=caxF, cbar_kws={"label": "W1 / pooled IQR"},
        linewidths=1.2, linecolor="white",
        annot_kws={"fontsize": 10.8, "fontweight": "semibold"}, ax=axF,
    )
    for txt, val in zip(axF.texts, iqr_mat.ravel()):
        txt.set_color("#FFFFFF" if val >= 0.55 else "#141414")
    axF.axhline(2, color="#1A1A1A", lw=1.6)
    axF.axhline(3, color="#1A1A1A", lw=1.6)
    axF.set_title("WT–mutant median W1 / pooled IQR (dimensionless)", fontsize=11.8, fontweight="bold", pad=10)
    axF.set_yticklabels([])
    axF.tick_params(axis="y", length=0)
    axF.tick_params(axis="x", rotation=0, labelsize=10.4, length=0, pad=6)
    caxF.set_ylabel("W1 / pooled IQR", fontsize=9.8, labelpad=5)
    caxF.tick_params(labelsize=9.0)

    # Perfectly aligned panel letters A-F!
    fig.text(0.015, 0.976, "A", fontsize=17, fontweight="bold", va="top", ha="left")
    fig.text(0.550, 0.976, "B", fontsize=17, fontweight="bold", va="top", ha="left")
    fig.text(0.015, 0.614, "C", fontsize=17, fontweight="bold", va="top", ha="left")
    fig.text(0.672, 0.614, "D", fontsize=17, fontweight="bold", va="top", ha="left")
    fig.text(0.015, 0.256, "E", fontsize=17, fontweight="bold", va="top", ha="left")
    fig.text(0.568, 0.256, "F", fontsize=17, fontweight="bold", va="top", ha="left")

    svg_p = OUT_DIR / "Supplementary_Figure_S5.svg"
    png_p = OUT_DIR / "Supplementary_Figure_S5.png"
    fig.savefig(svg_p, format="svg", facecolor="white")
    fig.savefig(png_p, dpi=300, facecolor="white")
    plt.close(fig)
    print("Wrote", svg_p)
    print("Wrote", png_p)


if __name__ == "__main__":
    main()
