import os
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

UNRLX = Path(os.environ.get("VGIC_UNRELAXED_DATA_ROOT", os.environ.get("VGIC_DATA_ROOT", ".")))
RLX = Path(os.environ.get("VGIC_RELAXED_DATA_ROOT", os.environ.get("VGIC_DATA_ROOT", ".")))
OUT = Path(os.environ.get("VGIC_POST_RELAX_AUDIT_DIR", str(Path(__file__).resolve().parent / "outputs")))
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261127)
B = 10000

def parse_meta(series):
    rows = []
    for s in series:
        bn = Path(str(s)).name
        m = re.search(r"model_(\d+)", bn)
        sd = re.search(r"seed_(\d+)", bn)
        rc = re.search(r"\.r(\d+)\.pdb$", bn)
        rows.append((bn, int(m.group(1)) if m else -1, int(sd.group(1)) if sd else -1, int(rc.group(1)) if rc else -1))
    df = pd.DataFrame(rows, columns=["bn", "model", "seed", "recycle"])
    df["traj"] = df["model"].astype(str) + "_s" + df["seed"].astype(str)
    return df

def cliffs_delta(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    x = x[~np.isnan(x)]; y = y[~np.isnan(y)]
    d = x[:, None] - y[None, :]
    return float((np.sum(d > 0) - np.sum(d < 0)) / (len(x) * len(y)))

def boot_unpaired(ta, tb, val_col, stat="median", B=10000):
    sa = ta.groupby("seed")[val_col].apply(lambda s: s.values).to_dict()
    sb = tb.groupby("seed")[val_col].apply(lambda s: s.values).to_dict()
    aa = [sa[k] for k in sorted(sa)]; ab = [sb[k] for k in sorted(sb)]
    va, vb = np.concatenate(aa), np.concatenate(ab)
    fn = np.median if stat == "median" else np.mean
    pa, pb = float(fn(va)), float(fn(vb))
    na, nb = len(aa), len(ab)
    ia = RNG.integers(0, na, size=(B, na)); ib = RNG.integers(0, nb, size=(B, nb))
    diffs = np.empty(B)
    for i in range(B):
        diffs[i] = fn(np.concatenate([ab[j] for j in ib[i]])) - fn(np.concatenate([aa[j] for j in ia[i]]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return pa, pb, pb - pa, lo, hi, cliffs_delta(vb, va)

# =============================================================================
# 1. LOAD RELAXED QC TRAJECTORY SETS FOR ALL 18 COHORTS
# =============================================================================
def load_rlx_kv(bg, masked):
    b = bg.lower()
    if masked:
        dp = list((RLX / "kv21/dataDistances").glob(f"*{b}*common99*structural_interface_qc.csv"))[0]
        tp = list((RLX / "kv21/dataDistances").glob(f"*{b}*common99*topology_verdicts.csv"))[0]
        sp = RLX / f"kv21/dataDistances/side_chain_20261122/Kv2.1_{b}_masked_common99_50pct_nexus_side_chain_main.csv"
    else:
        dp = RLX / f"kv21/dataDistances/26-02-11_Kv2.1_{b}_vanillaAF2_distances_all_ok_rmsd_3A_structural_interface_qc.csv"
        tp = RLX / f"kv21/dataDistances/26-02-11_Kv2.1_{b}_vanilla_topology_verdicts.csv"
        sp = RLX / f"kv21/dataDistances/side_chain_20261122/Kv2.1_{b}_vanilla_nexus_side_chain_main.csv"
    df = pd.read_csv(dp, low_memory=False)
    mcol = [c for c in df.columns if "pdb" in c.lower() or "file" in c.lower()][0]
    meta = parse_meta(df[mcol])
    df = pd.concat([df, meta], axis=1)
    topo = pd.read_csv(tp)
    tcol = [c for c in topo.columns if any(k in c.lower() for k in ["pdb","file","model","path"])][0]
    tmeta = parse_meta(topo[tcol])
    topo["traj"] = tmeta["traj"]
    ok_trajs = set(topo.loc[topo["topology_ok"] == True, "traj"])
    df = df[df["traj"].isin(ok_trajs)].copy()
    if sp.exists():
        sc = pd.read_csv(sp)
        scol = [c for c in sc.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        sc["traj"] = parse_meta(sc[scol])["traj"]
        new_c = [c for c in sc.columns if c not in df.columns]
        df = df.merge(sc[["traj"] + new_c], on="traj", how="left")
    e_cols = [f"CA_CA_{ch}_GLU425_CA-{ch}_ASN181_CA" for ch in "ABCD"]
    df["e423_max"] = df[e_cols].max(axis=1)
    df["e423_min"] = df[e_cols].min(axis=1)
    df["e423_spread"] = df["e423_max"] - df["e423_min"]
    return df

def load_rlx_nav(bg, prot):
    b = bg.lower()
    if prot == "vanilla":
        dp = RLX / f"nav15/dataDistances/26-07-27_Nav15_{b}_vanilla{'AF2_' if bg=='WT' else '_AF2_'}distances_all_ok_rmsd_3A.csv"
        ip = RLX / f"nav15/dataDistances/26-07-27_Nav15_{b}_vanilla{'AF2_' if bg=='WT' else '_AF2_'}distances_extra_ifm_all_ok_rmsd_3A.csv"
        sp = RLX / f"nav15/dataDistances/side_chain_20261123/Nav15_{b}_vanilla_IFM_side_chain.csv"
    else:
        v = prot.replace("masked_", "")
        dp = RLX / f"nav15/dataDistances/26-11-10_Nav15_{b}_masked_{v}_50pct_AF2_distances_all_ok_rmsd_3A.csv"
        ip = RLX / f"nav15/dataDistances/26-11-10_Nav15_{b}_masked_{v}_50pct_AF2_distances_extra_ifm_all_ok_rmsd_3A.csv"
        sp = RLX / f"nav15/dataDistances/side_chain_20261123/Nav15_{b}_masked_{v}_50pct_IFM_side_chain.csv"
    df = pd.read_csv(dp, low_memory=False)
    mcol = [c for c in df.columns if "pdb" in c.lower() or "file" in c.lower()][0]
    df = pd.concat([df, parse_meta(df[mcol])], axis=1)
    di = pd.read_csv(ip, low_memory=False)
    icol = [c for c in di.columns if "pdb" in c.lower() or "file" in c.lower()][0]
    di["traj"] = parse_meta(di[icol])["traj"]
    c1343 = [c for c in di.columns if c.startswith("CA_") and "1343" in c][0]
    c1449 = [c for c in di.columns if c.startswith("CA_") and "1449" in c][0]
    di["ifm_ca_mean"] = di[[c1343, c1449]].mean(axis=1)
    di["ifm_ca_1343"] = di[c1343]
    df = df.merge(di[["traj", "ifm_ca_mean", "ifm_ca_1343"]], on="traj", how="left")
    if sp.exists():
        sc = pd.read_csv(sp)
        scol = [c for c in sc.columns if "pdb" in c.lower() or "file" in c.lower()][0]
        sc["traj"] = parse_meta(sc[scol])["traj"]
        sc1343 = [c for c in sc.columns if "1343" in c][0]
        sc1449 = [c for c in sc.columns if "1449" in c][0]
        sc = sc.rename(columns={sc1343: "ifm_sc_1343", sc1449: "ifm_sc_1449"})
        df = df.merge(sc[["traj", "ifm_sc_1343", "ifm_sc_1449"]], on="traj", how="left")
    return df

def load_rlx_cav(bg, masked):
    b = bg.lower()
    if masked:
        dp = RLX / f"cav12/dataDistances/26-11-10_Cav12_{b}_masked_v3_50pct_AF2_distances_all_ok_rmsd_3A.csv"
    elif bg == "G406R":
        dp = RLX / "cav12/dataDistances/26-07-25_Cav1.2_g406r_vanillaAF2_distances_all_ok_rmsd_3A.csv"
    else:
        dp = RLX / f"cav12/dataDistances/26-02-10_Cav12_{b}_vanillaAF2_distances_all_ok_rmsd_3A.csv"
    df = pd.read_csv(dp, low_memory=False)
    mcol = [c for c in df.columns if "pdb" in c.lower() or "file" in c.lower()][0]
    df = pd.concat([df, parse_meta(df[mcol])], axis=1)
    if bg == "G406R":
        sp = RLX / f"cav12/dataDistances/side_chain/Cav12_g406r_{'masked_v3_50pct' if masked else 'vanilla'}_R406_side_chain.csv"
        if sp.exists():
            sc = pd.read_csv(sp)
            scol = [c for c in sc.columns if "pdb" in c.lower() or "file" in c.lower()][0]
            sc["traj"] = parse_meta(sc[scol])["traj"]
            new_c = [c for c in sc.columns if c not in df.columns]
            df = df.merge(sc[["traj"] + new_c], on="traj", how="left")
    return df

kv = {f"{bg}_{'masked' if m else 'vanilla'}": load_rlx_kv(bg, m) for bg in ["WT", "L403A", "F412L"] for m in [False, True]}
nav = {f"{bg}_{p}": load_rlx_nav(bg, p) for bg in ["WT", "QQQ"] for p in ["vanilla", "masked_v1", "masked_v2"]}
cav = {f"{bg}_{'masked' if m else 'vanilla'}": load_rlx_cav(bg, m) for bg in ["WT", "G402S", "G406R"] for m in [False, True]}

# =============================================================================
# 2. COMPLETE 18-COHORT MOLPROBITY CLASHSCORE: UNRELAXED r10 vs RELAXED r10!
# =============================================================================
mp_spec = [
    ("Cav1.2", "WT", "vanilla", "Cav12_wt_vanilla_clashscores.csv", cav["WT_vanilla"]),
    ("Cav1.2", "WT", "masked_v3", "Cav12_wt_masked_v3_50pct_clashscores.csv", cav["WT_masked"]),
    ("Cav1.2", "G402S", "vanilla", "Cav12_g402s_vanilla_clashscores.csv", cav["G402S_vanilla"]),
    ("Cav1.2", "G402S", "masked_v3", "Cav12_g402s_masked_v3_50pct_clashscores.csv", cav["G402S_masked"]),
    ("Cav1.2", "G406R", "vanilla", "Cav12_g406r_vanilla_clashscores.csv", cav["G406R_vanilla"]),
    ("Cav1.2", "G406R", "masked_v3", "Cav12_g406r_masked_v3_50pct_clashscores.csv", cav["G406R_masked"]),
    ("Kv2.1", "WT", "vanilla", "Kv21_wt_vanilla_clashscores.csv", kv["WT_vanilla"]),
    ("Kv2.1", "WT", "masked_c99", "Kv21_wt_masked_common99_50pct_clashscores.csv", kv["WT_masked"]),
    ("Kv2.1", "L403A", "vanilla", "Kv21_l403a_vanilla_clashscores.csv", kv["L403A_vanilla"]),
    ("Kv2.1", "L403A", "masked_c99", "Kv21_l403a_masked_common99_50pct_clashscores.csv", kv["L403A_masked"]),
    ("Kv2.1", "F412L", "vanilla", "Kv21_f412l_vanilla_clashscores.csv", kv["F412L_vanilla"]),
    ("Kv2.1", "F412L", "masked_c99", "Kv21_f412l_masked_common99_50pct_clashscores.csv", kv["F412L_masked"]),
    ("Nav1.5", "WT", "vanilla", "Nav15_wt_vanilla_clashscores.csv", nav["WT_vanilla"]),
    ("Nav1.5", "WT", "masked_v1", "Nav15_wt_masked_v1_50pct_clashscores.csv", nav["WT_masked_v1"]),
    ("Nav1.5", "WT", "masked_v2", "Nav15_wt_masked_v2_50pct_clashscores.csv", nav["WT_masked_v2"]),
    ("Nav1.5", "QQQ", "vanilla", "Nav15_qqq_vanilla_clashscores.csv", nav["QQQ_vanilla"]),
    ("Nav1.5", "QQQ", "masked_v1", "Nav15_qqq_masked_v1_50pct_clashscores.csv", nav["QQQ_masked_v1"]),
    ("Nav1.5", "QQQ", "masked_v2", "Nav15_qqq_masked_v2_50pct_clashscores.csv", nav["QQQ_masked_v2"]),
]

def read_mp_r10(root_dir, fn, valid_trajs):
    df = pd.read_csv(root_dir / "molprobity" / fn)
    mcol = "source_path" if "source_path" in df.columns else [c for c in df.columns if any(k in c.lower() for k in ["pdb", "file", "model_name"])][0]
    ccol = [c for c in df.columns if "clash" in c.lower()][0]
    meta = parse_meta(df[mcol])
    out = pd.DataFrame({"traj": meta["traj"], "model": meta["model"], "seed": meta["seed"], "recycle": meta["recycle"], "clashscore": pd.to_numeric(df[ccol], errors="coerce")})
    out = out[out["traj"].isin(valid_trajs) & out["clashscore"].notna()].copy()
    # Keep r10/latest per traj (relaxed files have 1 row per traj; unrelaxed have r1..r10)
    if out["traj"].duplicated().any():
        sub = out[out["recycle"] >= 0]
        if len(sub):
            out = sub.loc[sub.groupby("traj")["recycle"].idxmax()]
        else:
            out = out.drop_duplicates("traj")
    return out

mp_rows = []
mp_rlx_map = {}
mp_unrlx_map = {}
for ch, bg, pr, fn, qcdf in mp_spec:
    vtrajs = set(qcdf["traj"])
    u = read_mp_r10(UNRLX, fn, vtrajs)
    r = read_mp_r10(RLX, fn, vtrajs)
    key = f"{ch}_{bg}_{pr}"
    mp_unrlx_map[key] = u
    mp_rlx_map[key] = r
    mp_rows.append({
        "channel": ch, "cohort": f"{bg}_{pr}", "n_qc": len(r),
        "unrlx_med": round(u["clashscore"].median(), 2),
        "unrlx_IQR": f"{u['clashscore'].quantile(0.25):.2f}–{u['clashscore'].quantile(0.75):.2f}",
        "rlx_med": round(r["clashscore"].median(), 2),
        "rlx_IQR": f"{r['clashscore'].quantile(0.25):.2f}–{r['clashscore'].quantile(0.75):.2f}",
        "rlx_pct_lt1": round((r["clashscore"] < 1.0).mean() * 100, 1),
        "rlx_pct_lt2": round((r["clashscore"] < 2.0).mean() * 100, 1),
        "delta_med": round(r["clashscore"].median() - u["clashscore"].median(), 2),
        "pct_reduction": round((1 - r["clashscore"].median() / u["clashscore"].median()) * 100, 1),
    })

df_mp18 = pd.DataFrame(mp_rows)
print("=== ALL 18 COHORTS MOLPROBITY CLASHSCORE: UNRELAXED r10 vs RELAXED r10 (COLABFOLD AMBER) ===")
print(df_mp18.to_string(index=False))
df_mp18.to_csv(OUT / "v20_molprobity_18cohorts_pre_vs_post.csv", index=False)

# All 15 MolProbity contrasts POST-RELAXATION (10k unpaired bootstrap)
mp_contrasts = [
    ("Cav1.2", "WT (masked vs vanilla)", "Cav1.2_WT_vanilla", "Cav1.2_WT_masked_v3"),
    ("Cav1.2", "G402S (masked vs vanilla)", "Cav1.2_G402S_vanilla", "Cav1.2_G402S_masked_v3"),
    ("Cav1.2", "G406R (masked vs vanilla)", "Cav1.2_G406R_vanilla", "Cav1.2_G406R_masked_v3"),
    ("Cav1.2", "G402S vs WT (vanilla)", "Cav1.2_WT_vanilla", "Cav1.2_G402S_vanilla"),
    ("Cav1.2", "G406R vs WT (vanilla)", "Cav1.2_WT_vanilla", "Cav1.2_G406R_vanilla"),
    ("Kv2.1 (Step-4)", "WT (masked vs vanilla)", "Kv2.1_WT_vanilla", "Kv2.1_WT_masked_c99"),
    ("Kv2.1 (Step-4)", "L403A (masked vs vanilla)", "Kv2.1_L403A_vanilla", "Kv2.1_L403A_masked_c99"),
    ("Kv2.1 (Step-4)", "F412L (masked vs vanilla)", "Kv2.1_F412L_vanilla", "Kv2.1_F412L_masked_c99"),
    ("Kv2.1 (Step-4)", "L403A vs WT (vanilla)", "Kv2.1_WT_vanilla", "Kv2.1_L403A_vanilla"),
    ("Kv2.1 (Step-4)", "F412L vs WT (vanilla)", "Kv2.1_WT_vanilla", "Kv2.1_F412L_vanilla"),
    ("Nav1.5", "WT Standard (v1 vs vanilla)", "Nav1.5_WT_vanilla", "Nav1.5_WT_masked_v1"),
    ("Nav1.5", "QQQ Standard (v1 vs vanilla)", "Nav1.5_QQQ_vanilla", "Nav1.5_QQQ_masked_v1"),
    ("Nav1.5", "WT Restricted (v2 vs vanilla)", "Nav1.5_WT_vanilla", "Nav1.5_WT_masked_v2"),
    ("Nav1.5", "QQQ Restricted (v2 vs vanilla)", "Nav1.5_QQQ_vanilla", "Nav1.5_QQQ_masked_v2"),
    ("Nav1.5", "QQQ vs WT (vanilla)", "Nav1.5_WT_vanilla", "Nav1.5_QQQ_vanilla"),
]
c_rows = []
for ch, desc, ka, kb in mp_contrasts:
    pa, pb, d, lo, hi, cd = boot_unpaired(mp_rlx_map[ka], mp_rlx_map[kb], "clashscore", "median", B)
    c_rows.append({"channel": ch, "contrast": desc, "rlx_A": round(pa, 2), "rlx_B": round(pb, 2),
                   "rlx_diff": round(d, 2), "rlx_CI95": f"[{lo:+.2f}, {hi:+.2f}]"})
df_mpc = pd.DataFrame(c_rows)
print("\n=== POST-RELAXATION MOLPROBITY CONTRASTS (10k UNPAIRED BOOTSTRAP) ===")
print(df_mpc.to_string(index=False))
df_mpc.to_csv(OUT / "v20_molprobity_15contrasts_relaxed.csv", index=False)

# =============================================================================
# 3. KV2.1 POST-RELAXATION COMPLETE AUDIT (E423-N179, 6 LANDMARKS, F412L NEXUS!)
# =============================================================================
print("\n=== KV2.1 POST-RELAXATION (STEP-4 TOPOLOGY-QUALIFIED r10) ===")
for k in ["WT_vanilla", "WT_masked", "L403A_vanilla", "L403A_masked", "F412L_vanilla", "F412L_masked"]:
    g = kv[k]
    print(f"  {k:15s}: N={len(g):3d} | E423-N179 med={g['e423_max'].median():.2f} A (IQR {g['e423_max'].quantile(0.25):.2f}–{g['e423_max'].quantile(0.75):.2f}) | "
          f">=13.36: {(g['e423_max']>=13.36).mean()*100:5.2f}% | >=14.17: {(g['e423_max']>=14.17).mean()*100:5.2f}% | spread={g['e423_spread'].median():.2f} A")

print("\n=== KV2.1 POST-RELAXATION CONTRASTS (10k UNPAIRED BOOTSTRAP + CLIFF'S DELTA) ===")
kv_c_rows = []
for name, ka, kb in [
    ("WT masked vs vanilla", "WT_vanilla", "WT_masked"),
    ("L403A masked vs vanilla", "L403A_vanilla", "L403A_masked"),
    ("L403A vs WT (vanilla)", "WT_vanilla", "L403A_vanilla"),
    ("L403A vs WT (masked)", "WT_masked", "L403A_masked"),
    ("F412L masked vs vanilla", "F412L_vanilla", "F412L_masked"),
    ("F412L vs WT (vanilla)", "WT_vanilla", "F412L_vanilla"),
    ("F412L vs WT (masked)", "WT_masked", "F412L_masked"),
]:
    pa, pb, d, lo, hi, cd = boot_unpaired(kv[ka], kv[kb], "e423_max", "median", B)
    kv_c_rows.append({"contrast": name, "A": round(pa, 3), "B": round(pb, 3), "diff": round(d, 3),
                      "CI95": f"[{lo:+.3f}, {hi:+.3f}]", "cliffs_delta": round(cd, 4)})
print(pd.DataFrame(kv_c_rows).to_string(index=False))
pd.DataFrame(kv_c_rows).to_csv(OUT / "v20_kv21_relaxed_contrasts.csv", index=False)

# F412L post-relaxation hydrophobic nexus & <2.0 A clash clearance!
fm = kv["F412L_masked"]; fv = kv["F412L_vanilla"]
def get_nexus_stats(df, res414, res405):
    c318 = [c for c in df.columns if f"{res414}A-" in c and "318A" in c]
    c331 = [c for c in df.columns if f"{res414}A-" in c and "331" in c and not c.endswith("A")]
    c405 = [c for c in df.columns if f"{res414}A-" in c and f"{res405}" in c and not c.endswith("A")]
    # Also all-4-chains min for 414-405
    per_ch = []
    for ch in "ABCD":
        cols = [c for c in df.columns if c.startswith("shortest_") and (
            (f"{res414}{ch}-" in c and f"{res405}" in c and not c.endswith(ch)) or
            (f"{res405}" in c and c.endswith(f"{res414}{ch}") and f"{res405}{ch}-" not in c)
        )]
        if cols: per_ch.append(df[cols].min(axis=1))
    d318 = df[c318[0]] if c318 else pd.Series(np.nan, index=df.index)
    d331 = df[c331].min(axis=1) if c331 else pd.Series(np.nan, index=df.index)
    d405 = df[c405].min(axis=1) if c405 else pd.Series(np.nan, index=df.index)
    d405_min4 = pd.concat(per_ch, axis=1).min(axis=1) if per_ch else d405
    return d318, d331, d405, d405_min4

print("\n=== KV2.1 F412L HYDROPHOBIC NEXUS POST-RELAXATION (r10 STEP-4) ===")
for tag, df in [("F412L_vanilla_rlx", fv), ("F412L_masked_rlx_ALL", fm),
                ("F412L_masked_rlx_compact (<13.36)", fm[fm["e423_max"] < 13.36]),
                ("F412L_masked_rlx_elong (>=13.36)", fm[fm["e423_max"] >= 13.36]),
                ("F412L_masked_rlx_shift (>=14.17)", fm[fm["e423_max"] >= 14.17])]:
    d318, d331, d405, d405m = get_nexus_stats(df, "LEU414", "LEU405")
    print(f"  {tag:36s} (N={len(df):3d}): L412-L403={d405.median():.2f} A (<2A chA={(d405<2.0).mean()*100:.1f}%, any4={(d405m<2.0).mean()*100:.1f}%) | "
          f"L412-L316={d318.median():.2f} A | L412-L329={d331.median():.2f} A")

# Kv2.1 6-landmark L403A-WT pore-VSD gradient post-relaxation!
lm_defs = [
    ("K427-N179", [f"CA_CA_{ch}_LYS429_CA-{ch}_ASN181_CA" for ch in "ABCD"], 3.04),  # 8SDA - 8SD3 experimental delta
    ("E423-N179", [f"CA_CA_{ch}_GLU425_CA-{ch}_ASN181_CA" for ch in "ABCD"], 2.28),
    ("E423-V182", [f"CA_CA_{ch}_GLU425_CA-{ch}_VAL184_CA" for ch in "ABCD"], 2.38),
    ("K420-N179", [f"CA_CA_{ch}_LYS422_CA-{ch}_ASN181_CA" for ch in "ABCD"], 1.38),
]
print("\n=== KV2.1 L403A-WT PORE-VSD LANDMARKS POST-RELAXATION ===")
for lname, cols, _ in lm_defs:
    if all(c in kv["WT_vanilla"].columns for c in cols):
        wv = kv["WT_vanilla"][cols].max(axis=1).median()
        lv = kv["L403A_vanilla"][cols].max(axis=1).median()
        wm = kv["WT_masked"][cols].max(axis=1).median()
        lm = kv["L403A_masked"][cols].max(axis=1).median()
        fm_v = kv["F412L_masked"][cols].max(axis=1).median()
        print(f"  {lname:10s}: van L403A-WT={lv-wv:+.2f} A ({lv:.2f} vs {wv:.2f}) | msk L403A-WT={lm-wm:+.2f} A ({lm:.2f} vs {wm:.2f}) | msk F412L-WT={fm_v-wm:+.2f} A ({fm_v:.2f})")

# =============================================================================
# 4. NAV1.5 POST-RELAXATION COMPLETE AUDIT (ALL 6 COHORTS)
# =============================================================================
print("\n=== NAV1.5 POST-RELAXATION (ALL 6 COHORTS, r10 QC) ===")
nav_rows = []
for k in ["WT_vanilla", "WT_masked_v1", "WT_masked_v2", "QQQ_vanilla", "QQQ_masked_v1", "QQQ_masked_v2"]:
    g = nav[k]
    p15 = (g["ifm_ca_mean"] < 15.0).mean() * 100
    p5 = g["ifm_ca_mean"].quantile(0.05)
    med = g["ifm_ca_mean"].median()
    sc1343 = g["ifm_sc_1343"].median() if "ifm_sc_1343" in g else np.nan
    sc1449 = g["ifm_sc_1449"].median() if "ifm_sc_1449" in g else np.nan
    sc_lt2 = (g["ifm_sc_1343"] < 2.0).mean() * 100 if "ifm_sc_1343" in g else np.nan
    nav_rows.append({"cohort": k, "N": len(g), "ifm_ca_mean_med": round(med, 2), "p05_ca": round(p5, 2),
                     "pct_lt15A": round(p15, 2), "sc_N1659_med": round(sc1343, 2), "sc_N1765_med": round(sc1449, 2), "sc_N1659_lt2A": round(sc_lt2, 2)})
df_nav_rlx = pd.DataFrame(nav_rows)
print(df_nav_rlx.to_string(index=False))
df_nav_rlx.to_csv(OUT / "v20_nav15_relaxed_summary.csv", index=False)

# =============================================================================
# 5. CAV1.2 POST-RELAXATION COMPLETE AUDIT (ALL 6 COHORTS)
# =============================================================================
print("\n=== CAV1.2 POST-RELAXATION (ALL 6 COHORTS, r10 QC) ===")
# Check G406R R406-T1531 & all-17 <2.0 A clash clearance + D1528/D1533 side-chain distances!
for k in ["G406R_vanilla", "G406R_masked"]:
    g = cav[k]
    sc_cols = [c for c in g.columns if c.startswith("shortest_ARG406-") and any(str(r) in c for r in range(1519, 1536))]
    any_lt2 = (g[sc_cols].min(axis=1) < 2.0).mean() * 100 if sc_cols else np.nan
    t1531_ge2 = (g["shortest_ARG406-THR1531"] >= 2.0).mean() * 100 if "shortest_ARG406-THR1531" in g else np.nan
    d1528_lt35 = (g["shortest_ARG406-ASP1528"] < 3.5).mean() * 100 if "shortest_ARG406-ASP1528" in g else np.nan
    d1533_lt35 = (g["shortest_ARG406-ASP1533"] < 3.5).mean() * 100 if "shortest_ARG406-ASP1533" in g else np.nan
    print(f"  {k:15s}: N={len(g)} | R406-T1531 >=2A={t1531_ge2:.1f}% | any17 <2A={any_lt2:.1f}% | D1528<3.5A={d1528_lt35:.1f}% | D1533<3.5A={d1533_lt35:.1f}%")

# G402S & WT DI-S6/DIV-S6 Cα distances
for col in ["CA_LEU401_CA-PHE1519_CA", "CA_LEU401_CA-ILE1523_CA"]:
    vals = {k: round(cav[k][col].median(), 2) for k in ["WT_vanilla", "G402S_vanilla", "G406R_vanilla", "WT_masked", "G402S_masked", "G406R_masked"] if col in cav[k].columns}
    print(f"  Cav1.2 {col}: {vals}")

print("\nSaved all v20 relaxed audit tables to", OUT)
