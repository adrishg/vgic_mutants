import os
import sys, re, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, spearmanr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from shared import data_access
from shared.dataset_selection import filtered_masked_distance_path

ROOT = Path(os.environ.get("VGIC_UNRELAXED_DATA_ROOT", os.environ.get("VGIC_DATA_ROOT", ".")))
D_KV = ROOT / "kv21/dataDistances"
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(20261125)

def parse_meta(df, mcol):
    bn = df[mcol].map(lambda x: Path(str(x)).name)
    m = bn.str.extract(r"model_(\d+)")[0].astype(int)
    s = bn.str.extract(r"seed_(\d+)")[0].astype(int)
    return bn, m, s

def load_all_dist_pair(channel, bg):
    """Load vanilla & masked all-distance matrices (numeric distance columns common to both), collapsed to per-trajectory medians."""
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
        dv["bn"], dv["model"], dv["seed"] = parse_meta(dv, mv)
        dm["bn"], dm["model"], dm["seed"] = parse_meta(dm, mm)
        tv = pd.read_csv(tf_van, usecols=["pdb_file", "topology_ok"])
        tv["bn"] = tv["pdb_file"].map(lambda x: Path(str(x)).name)
        tm = pd.read_csv(tf_msk, usecols=["pdb_file", "topology_ok"])
        tm["bn"] = tm["pdb_file"].map(lambda x: Path(str(x)).name)
        dv = dv[dv["bn"].isin(set(tv.loc[tv["topology_ok"]==True, "bn"]))].copy()
        dm = dm[dm["bn"].isin(set(tm.loc[tm["topology_ok"]==True, "bn"]))].copy()
    elif channel == "nav15":
        b = bg.lower()
        p_van = ROOT / f"nav15/dataDistances/26-07-27_Nav15_{b}_vanilla{'AF2_' if bg=='WT' else '_AF2_'}distances_all_ok_rmsd_3A.csv"
        p_msk = data_access.resolve(filtered_masked_distance_path(REPO, "nav15", bg, variant="v1"))
        dv = pd.read_csv(p_van, low_memory=False); dm = pd.read_csv(p_msk, low_memory=False)
        mv = [c for c in dv.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        mm = [c for c in dm.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        dv["bn"], dv["model"], dv["seed"] = parse_meta(dv, mv)
        dm["bn"], dm["model"], dm["seed"] = parse_meta(dm, mm)
    else:
        b = bg.lower()
        if bg == "G406R":
            p_van = ROOT / "cav12/dataDistances/26-07-25_Cav1.2_g406r_vanillaAF2_distances_all_ok_rmsd_3A.csv"
        else:
            p_van = ROOT / f"cav12/dataDistances/26-02-10_Cav12_{b}_vanillaAF2_distances_all_ok_rmsd_3A.csv"
        p_msk = data_access.resolve(filtered_masked_distance_path(REPO, "cav12", bg))
        dv = pd.read_csv(p_van, low_memory=False); dm = pd.read_csv(p_msk, low_memory=False)
        mv = [c for c in dv.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        mm = [c for c in dm.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        dv["bn"], dv["model"], dv["seed"] = parse_meta(dv, mv)
        dm["bn"], dm["model"], dm["seed"] = parse_meta(dm, mm)

    dist_cols = [c for c in dv.columns if c in dm.columns and (c.startswith("shortest_") or c.startswith("CA_"))]
    # Collapse to per-trajectory medians (each traj = model x seed) so every trajectory has equal weight
    gv = dv.groupby(["model", "seed"], as_index=False)[dist_cols].median()
    gm = dm.groupby(["model", "seed"], as_index=False)[dist_cols].median()
    return gv, gm, dist_cols

# 1. Repeated Random 20-Seed Draws (200 draws) with WITHIN-DRAW pooled IQR normalization!
# Across representative cohorts in all 3 channels (WT + mutant)
pairs = [
    ("Kv2.1", "WT", "kv21"),
    ("Kv2.1", "L403A", "kv21"),
    ("Kv2.1", "F412L", "kv21"),
    ("Nav1.5", "WT", "nav15"),
    ("Nav1.5", "QQQ", "nav15"),
    ("Cav1.2", "WT", "cav12"),
    ("Cav1.2", "G402S", "cav12"),
    ("Cav1.2", "G406R", "cav12"),
]

N_DRAWS = 200
IQR_FLOOR = 0.1  # Angstroms (Reviewer 2.5 denominator floor!)

f100_rows = []
splithalf_rows = []

for ch_label, bg, ch_key in pairs:
    gv, gm, cols = load_all_dist_pair(ch_key, bg)
    sv = sorted(gv["seed"].unique())
    sm = sorted(gm["seed"].unique())
    Xv_full = gv[cols].to_numpy(dtype=float)
    Xm_full = gm[cols].to_numpy(dtype=float)
    
    # Full-dataset IQR ratio & normalized W1 (with and without 0.1 A floor)
    iqr_v_full = np.percentile(Xv_full, 75, axis=0) - np.percentile(Xv_full, 25, axis=0)
    iqr_m_full = np.percentile(Xm_full, 75, axis=0) - np.percentile(Xm_full, 25, axis=0)
    pooled_iqr_full = np.percentile(np.vstack([Xv_full, Xm_full]), 75, axis=0) - np.percentile(np.vstack([Xv_full, Xm_full]), 25, axis=0)
    
    # Ratios where iqr_v >= 0.05 (avoid 0/0)
    valid_r = iqr_v_full >= 0.05
    full_iqr_ratio_med = float(np.median(iqr_m_full[valid_r] / iqr_v_full[valid_r]))
    full_frac_broader = float(np.mean(iqr_m_full > iqr_v_full))
    
    # Pre-index rows by seed for fast 20-seed sampling
    v_by_seed = {s: gv.index[gv["seed"] == s].to_numpy() for s in sv}
    m_by_seed = {s: gm.index[gm["seed"] == s].to_numpy() for s in sm}
    
    draw_iqr_ratios = []
    draw_frac_broader = []
    draw_w1_norm_med = []
    # For W1 in draws, compute on a deterministic subset of 200 cols if >400 cols, or all cols (fast vectorized!)
    # Actually let's compute exact median(IQR_m / IQR_v) across ALL cols for all 200 draws (vectorized numpy takes <0.5s!)
    # and exact W1/max(pooled_IQR, 0.1) across ALL cols for 50 draws + full split-half!
    for d in range(N_DRAWS):
        ds_v = RNG.choice(sv, size=min(20, len(sv)), replace=False)
        ds_m = RNG.choice(sm, size=min(20, len(sm)), replace=False)
        iv = np.concatenate([v_by_seed[s] for s in ds_v])
        im = np.concatenate([m_by_seed[s] for s in ds_m])
        Xv_d = Xv_full[iv]; Xm_d = Xm_full[im]
        iqv = np.percentile(Xv_d, 75, axis=0) - np.percentile(Xv_d, 25, axis=0)
        iqm = np.percentile(Xm_d, 75, axis=0) - np.percentile(Xm_d, 25, axis=0)
        # WITHIN-DRAW pooled IQR normalization (Reviewer 2.5!)
        iq_pool = np.maximum(np.percentile(np.vstack([Xv_d, Xm_d]), 75, axis=0) - np.percentile(np.vstack([Xv_d, Xm_d]), 25, axis=0), IQR_FLOOR)
        # Breadth ratio normalized by within-draw floor
        ok = iqv >= IQR_FLOOR
        draw_iqr_ratios.append(float(np.median(iqm[ok] / iqv[ok])) if ok.any() else np.nan)
        draw_frac_broader.append(float(np.mean(iqm > iqv)))
        # Median abs shift / within-draw pooled IQR (fast proxy) & exact W1 on first 50 draws
        if d < 50:
            w1s = np.array([wasserstein_distance(Xv_d[:, j], Xm_d[:, j]) for j in range(len(cols))])
            draw_w1_norm_med.append(float(np.median(w1s / iq_pool)))
    
    # 2. Split-half seed replication (first half vs second half of sorted seeds) on ALL distance coordinates!
    hv1, hv2 = sv[:len(sv)//2], sv[len(sv)//2:]
    hm1, hm2 = sm[:len(sm)//2], sm[len(sm)//2:]
    iv1 = np.concatenate([v_by_seed[s] for s in hv1]); iv2 = np.concatenate([v_by_seed[s] for s in hv2])
    im1 = np.concatenate([m_by_seed[s] for s in hm1]); im2 = np.concatenate([m_by_seed[s] for s in hm2])
    
    def calc_w1_vec(Xv, Xm):
        w1 = np.array([wasserstein_distance(Xv[:, j], Xm[:, j]) for j in range(Xv.shape[1])])
        iqp = np.percentile(np.vstack([Xv, Xm]), 75, axis=0) - np.percentile(np.vstack([Xv, Xm]), 25, axis=0)
        w1_raw_norm = np.where(iqp > 0, w1 / iqp, np.nan)
        w1_floor_norm = w1 / np.maximum(iqp, IQR_FLOOR)
        return w1, w1_raw_norm, w1_floor_norm, iqp

    w1_h1, wn_h1_raw, wn_h1_fl, iqp_h1 = calc_w1_vec(Xv_full[iv1], Xm_full[im1])
    w1_h2, wn_h2_raw, wn_h2_fl, iqp_h2 = calc_w1_vec(Xv_full[iv2], Xm_full[im2])
    w1_all, wn_all_raw, wn_all_fl, iqp_all = calc_w1_vec(Xv_full, Xm_full)
    
    rho_w1, _ = spearmanr(w1_h1, w1_h2)
    rho_wn_fl, _ = spearmanr(wn_h1_fl, wn_h2_fl)
    # Top-20 overlap between half 1 and half 2!
    k_top = min(20, len(cols))
    top1_w1 = set(np.argsort(w1_h1)[-k_top:])
    top2_w1 = set(np.argsort(w1_h2)[-k_top:])
    top1_fl = set(np.argsort(wn_h1_fl)[-k_top:])
    top2_fl = set(np.argsort(wn_h2_fl)[-k_top:])
    # How many coords had pooled IQR < 0.1 A?
    n_lt_floor = int((iqp_all < IQR_FLOOR).sum())
    
    f100_rows.append({
        "cohort": f"{ch_label}_{bg}",
        "n_coords": len(cols),
        "full_IQR_ratio_med": round(full_iqr_ratio_med, 3),
        "rand20_IQR_ratio_med": round(float(np.nanmedian(draw_iqr_ratios)), 3),
        "rand20_IQR_ratio_95pct": f"[{np.nanpercentile(draw_iqr_ratios, 2.5):.3f}, {np.nanpercentile(draw_iqr_ratios, 97.5):.3f}]",
        "full_frac_broader": round(full_frac_broader * 100, 1),
        "rand20_frac_broader_95pct": f"[{np.percentile(draw_frac_broader, 2.5)*100:.1f}%, {np.percentile(draw_frac_broader, 97.5)*100:.1f}%]",
        "full_normW1_floor_med": round(float(np.median(wn_all_fl)), 3),
        "rand20_normW1_floor_95pct": f"[{np.percentile(draw_w1_norm_med, 2.5):.3f}, {np.percentile(draw_w1_norm_med, 97.5):.3f}]",
    })
    splithalf_rows.append({
        "cohort": f"{ch_label}_{bg}",
        "n_coords": len(cols),
        "n_pooled_IQR_lt_0p1A": n_lt_floor,
        "split_half_Spearman_W1": round(float(rho_w1), 4),
        "split_half_Spearman_normW1_floor": round(float(rho_wn_fl), 4),
        "top20_overlap_W1": f"{len(top1_w1 & top2_w1)}/{k_top}",
        "top20_overlap_normW1_floor": f"{len(top1_fl & top2_fl)}/{k_top}",
        "top1_coord_W1": cols[int(np.argmax(w1_all))],
        "top1_W1_A": round(float(np.max(w1_all)), 2),
    })

df_f100 = pd.DataFrame(f100_rows)
df_sh = pd.DataFrame(splithalf_rows)
print("=== REPEATED RANDOM 20-SEED DRAWS (200 DRAWS, WITHIN-DRAW POOLED IQR) ===")
print(df_f100.to_string(index=False))
print("\n=== SPLIT-HALF SEED REPLICATION (SEEDS 1-50 vs 51-100) + 0.1 A IQR FLOOR ===")
print(df_sh.to_string(index=False))
df_f100.to_csv(OUT / "tier1_5_random20seed_within_draw_iqr.csv", index=False)
df_sh.to_csv(OUT / "tier1_5_splithalf_discovery_replication.csv", index=False)
