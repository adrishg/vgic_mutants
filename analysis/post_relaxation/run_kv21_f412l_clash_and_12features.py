import os
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from shared import data_access
from shared.dataset_selection import filtered_masked_distance_path

_DATA_ROOT = Path(os.environ.get("VGIC_DATA_ROOT", "."))
D_KV = _DATA_ROOT / "kv21" / "dataDistances"
D_EX = _DATA_ROOT / "kv21" / "dataExtra"
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

def load_kv21_topo(bg: str, is_masked: bool) -> pd.DataFrame:
    b = bg.lower()
    if is_masked:
        p = data_access.resolve(filtered_masked_distance_path(REPO, "kv21", bg))
        tf = list(D_KV.glob(f"*{b}*common99*topology_verdicts.csv"))[0]
        sf = D_KV / "side_chain_20261122" / f"Kv2.1_{b}_masked_common99_50pct_nexus_side_chain_main.csv"
    else:
        p = D_KV / f"26-02-11_Kv2.1_{b}_vanillaAF2_distances_all_ok_rmsd_3A_structural_interface_qc.csv"
        tf = D_KV / f"26-02-11_Kv2.1_{b}_vanilla_topology_verdicts.csv"
        sf = D_KV / "side_chain_20261122" / f"Kv2.1_{b}_vanilla_nexus_side_chain_main.csv"
    df = pd.read_csv(p, low_memory=False)
    mcol = [c for c in df.columns if "pdb" in c.lower() or "model_name" in c.lower() or "file" in c.lower()][0]
    df["bn"] = df[mcol].map(lambda x: Path(str(x)).name)
    topo = pd.read_csv(tf, usecols=["pdb_file", "topology_ok"])
    topo["bn"] = topo["pdb_file"].map(lambda x: Path(str(x)).name)
    m = df.merge(topo[["bn", "topology_ok"]], on="bn", how="inner")
    m = m[m["topology_ok"] == True].copy()
    if sf.exists():
        # Strictly replace legacy nexus distance columns with unified side_chain_20261122
        # (all non-hydrogen side-chain atoms) across both main and extra tables.
        sf_extra = sf.with_name(sf.name.replace("_main.csv", "_extra.csv"))
        sc_parts = []
        for sp in (sf, sf_extra):
            if not sp.exists():
                continue
            part = pd.read_csv(sp)
            scol = [c for c in part.columns if "pdb" in c.lower() or "model_name" in c.lower() or "file" in c.lower()][0]
            part["bn"] = part[scol].map(lambda x: Path(str(x)).name)
            sc_parts.append(part.drop(columns=[scol]).set_index("bn"))
        sc = sc_parts[0]
        for extra_p in sc_parts[1:]:
            sc = sc.join(extra_p[[c for c in extra_p.columns if c not in sc.columns]], how="outer")
        sc = sc.reset_index()
        replace_cols = [c for c in sc.columns if c != "bn"]
        m = m.drop(columns=[c for c in replace_cols if c in m.columns], errors="ignore")
        m = m.merge(sc, on="bn", how="left")
    m["seed"] = m["bn"].str.extract(r"seed_(\d+)")[0].astype(int)
    m["model"] = m["bn"].str.extract(r"model_(\d+)")[0].astype(int)
    rec = m["bn"].str.extract(r"\.r(\d+)\.pdb$")[0]
    m["recycle"] = rec.fillna(-1).astype(int)
    m["traj"] = m["model"].astype(str) + "_s" + m["seed"].astype(str)
    # E423-N179 = CA_CA_X_GLU425_CA-X_ASN181_CA (paper numbering = raw - 2)
    e_cols = [f"CA_CA_{ch}_GLU425_CA-{ch}_ASN181_CA" for ch in ["A", "B", "C", "D"]]
    m["e423_n179_max"] = m[e_cols].max(axis=1)
    m["e423_n179_mean"] = m[e_cols].mean(axis=1)
    m["e423_n179_min"] = m[e_cols].min(axis=1)
    # Check 6 pore-VSD landmarks too (max across 4 chains)
    return m

def latest_recycle(df: pd.DataFrame) -> pd.DataFrame:
    # Highest numeric recycle per trajectory (excluding -1 final if numeric exists)
    sub = df[df["recycle"] >= 0].copy()
    idx = sub.groupby("traj")["recycle"].idxmax()
    return sub.loc[idx].copy()

results = {}

# 1. Load F412L masked & vanilla
f_msk = load_kv21_topo("F412L", True)
f_van = load_kv21_topo("F412L", False)
w_msk = load_kv21_topo("WT", True)
w_van = load_kv21_topo("WT", False)
l_msk = load_kv21_topo("L403A", True)
l_van = load_kv21_topo("L403A", False)

# Side-chain 414-405 neighbor columns for F412L (LEU414 - LEU405 across distinct chains)
c405_A = [c for c in f_msk.columns if "LEU414A-" in c and "LEU405" in c and not c.endswith("A")]
c405_all_pairs = [c for c in f_msk.columns if ("414" in c and "405" in c) and c.startswith("shortest_")]
print("F412L 414-405 side-chain cols:", c405_all_pairs)

# For each chain X in A,B,C,D, find shortest distance between LEU414(X) and LEU405(neighbor != X)
def compute_414_405(df):
    per_ch = {}
    for ch in ["A", "B", "C", "D"]:
        cols = [c for c in df.columns if c.startswith("shortest_") and (
            (f"414{ch}-" in c and "405" in c and not c.endswith(ch)) or
            (f"405" in c and c.endswith(f"414{ch}") and not f"405{ch}-" in c)
        )]
        per_ch[ch] = df[cols].min(axis=1)
    out_df = pd.DataFrame(per_ch)
    df["l412_l403_min4"] = out_df.min(axis=1)
    df["l412_l403_mean4"] = out_df.mean(axis=1)
    df["l412_l403_chA"] = per_ch["A"]
    df["n_ch_clash_2A"] = (out_df < 2.0).sum(axis=1)
    return df, out_df

f_msk, f_msk_405 = compute_414_405(f_msk)
f_van, f_van_405 = compute_414_405(f_van)

# Also merge conformational metrics (which has chain-resolved F412_403_neighbor_shortest_heavy_A and all 12 features!)
cm = pd.read_csv(D_EX / "kv21_l403a_conformational_metrics_chain_resolved.csv", low_memory=False)
cm["bn"] = cm["source_path"].map(lambda x: Path(str(x)).name)

print("\n=== CHECK F412L MASKED CLASH RATES ===")
print(f"F412L masked Step-4 rows: {len(f_msk)}, unique traj: {f_msk['traj'].nunique()}")
print(f"  chA <2.0 A: {(f_msk['l412_l403_chA'] < 2.0).mean()*100:.2f}%")
print(f"  any of 4 chains <2.0 A (min4 <2.0): {(f_msk['l412_l403_min4'] < 2.0).mean()*100:.2f}%")
print(f"  all-4-chains pooled <2.0 A: {(f_msk_405.values.ravel() < 2.0).mean()*100:.2f}%")
print(f"  median chA: {f_msk['l412_l403_chA'].median():.2f} A, median min4: {f_msk['l412_l403_min4'].median():.2f} A")
print(f"  E423-N179 max >=13.36: {(f_msk['e423_n179_max'] >= 13.36).mean()*100:.2f}%, >=14.17: {(f_msk['e423_n179_max'] >= 14.17).mean()*100:.2f}%")

# 2x2 breakdown: ALL retained snapshots AND r10-only
def contingency_report(df, label, clash_col, clash_desc):
    rec = {}
    for thr in [13.36, 14.17]:
        cl = df[clash_col] < 2.0
        el = df["e423_n179_max"] >= thr
        a = int((cl & el).sum())        # clash & elongated
        b = int((cl & ~el).sum())       # clash & compact
        c = int((~cl & el).sum())       # non-clash & elongated
        d = int((~cl & ~el).sum())      # non-clash & compact
        odds, pval = stats.fisher_exact([[a, b], [c, d]])
        p_el_given_cl = a / (a + b) * 100 if (a + b) else np.nan
        p_el_given_nocl = c / (c + d) * 100 if (c + d) else np.nan
        p_cl_given_el = a / (a + c) * 100 if (a + c) else np.nan
        p_cl_given_comp = b / (b + d) * 100 if (b + d) else np.nan
        rec[f"thr_{thr}"] = {
            "clash_elongated": a, "clash_compact": b,
            "noclash_elongated": c, "noclash_compact": d,
            "pct_elongated_among_clash": round(p_el_given_cl, 2),
            "pct_elongated_among_noclash": round(p_el_given_nocl, 2),
            "pct_clash_among_elongated": round(p_cl_given_el, 2),
            "pct_clash_among_compact": round(p_cl_given_comp, 2),
            "fisher_OR": round(float(odds), 3),
            "fisher_p": float(pval),
        }
    v_cl = df.loc[df[clash_col] < 2.0, "e423_n179_max"]
    v_nc = df.loc[df[clash_col] >= 2.0, "e423_n179_max"]
    u, mwu_p = stats.mannwhitneyu(v_cl, v_nc, alternative="two-sided") if len(v_cl) and len(v_nc) else (np.nan, np.nan)
    rho, sp_p = stats.spearmanr(df[clash_col], df["e423_n179_max"])
    rec["summary"] = {
        "n_total": int(len(df)),
        "n_clash": int(len(v_cl)),
        "pct_clash": round(len(v_cl)/len(df)*100, 2),
        "median_e423_clash": round(float(v_cl.median()), 3) if len(v_cl) else None,
        "median_e423_noclash": round(float(v_nc.median()), 3) if len(v_nc) else None,
        "mwu_p": float(mwu_p),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(sp_p),
    }
    print(f"\n--- 2x2 [{label} | {clash_desc}] (N={len(df)}, clash={len(v_cl)} [{len(v_cl)/len(df)*100:.1f}%]) ---")
    print(f"  Median max E423-N179: clash={v_cl.median():.2f} Å vs non-clash={v_nc.median():.2f} Å (MWU p={mwu_p:.2e}; Spearman rho={rho:+.3f}, p={sp_p:.2e})")
    for thr in [13.36, 14.17]:
        r = rec[f"thr_{thr}"]
        print(f"  >= {thr:.2f} Å: clash+el={r['clash_elongated']}, clash+comp={r['clash_compact']}, noclash+el={r['noclash_elongated']}, noclash+comp={r['noclash_compact']}")
        print(f"     P(elongated | clash)={r['pct_elongated_among_clash']:.1f}% vs P(elongated | non-clash)={r['pct_elongated_among_noclash']:.1f}% | P(clash | elongated)={r['pct_clash_among_elongated']:.1f}% vs P(clash | compact)={r['pct_clash_among_compact']:.1f}% | OR={r['fisher_OR']:.2f}, p={r['fisher_p']:.2e}")
    return rec

f_msk_r10 = latest_recycle(f_msk)
results["f412l_clash_vs_elongation"] = {
    "all_recycles_chA": contingency_report(f_msk, "F412L masked ALL Step-4", "l412_l403_chA", "chain-A L412-L403 <2.0 A"),
    "all_recycles_min4": contingency_report(f_msk, "F412L masked ALL Step-4", "l412_l403_min4", "any-chain min L412-L403 <2.0 A"),
    "r10_chA": contingency_report(f_msk_r10, "F412L masked r10-only", "l412_l403_chA", "chain-A L412-L403 <2.0 A"),
    "r10_min4": contingency_report(f_msk_r10, "F412L masked r10-only", "l412_l403_min4", "any-chain min L412-L403 <2.0 A"),
}

# Also check matched-chain clash vs SAME-CHAIN E423-N179 (4 chains x N structures)
chain_rows = []
for ch in ["A", "B", "C", "D"]:
    c_e = f"CA_CA_{ch}_GLU425_CA-{ch}_ASN181_CA"
    chain_rows.append(pd.DataFrame({
        "bn": f_msk["bn"], "chain": ch,
        "l412_l403": f_msk_405[ch],
        "e423_n179_same_chain": f_msk[c_e],
        "e423_n179_max": f_msk["e423_n179_max"],
    }))
ch_df = pd.concat(chain_rows, ignore_index=True)
rho_ch, p_ch = stats.spearmanr(ch_df["l412_l403"], ch_df["e423_n179_same_chain"])
cl_ch = ch_df["l412_l403"] < 2.0
print(f"\n--- Same-chain pooled (4 chains x {len(f_msk)} = {len(ch_df)} subunit instances) ---")
print(f"  Clash (<2.0 A): {cl_ch.sum()}/{len(ch_df)} ({cl_ch.mean()*100:.2f}%)")
print(f"  Median same-chain E423-N179: clash={ch_df.loc[cl_ch, 'e423_n179_same_chain'].median():.2f} A vs non-clash={ch_df.loc[~cl_ch, 'e423_n179_same_chain'].median():.2f} A (Spearman rho={rho_ch:+.3f}, p={p_ch:.2e})")
print(f"  Same-chain E423-N179 >=14.17 A: clash={((ch_df.loc[cl_ch, 'e423_n179_same_chain']>=14.17).mean()*100):.1f}% vs non-clash={((ch_df.loc[~cl_ch, 'e423_n179_same_chain']>=14.17).mean()*100):.1f}%")

# 2. Complete 12-feature conformational pipeline across ALL 6 Step-4 cohorts + F412L compact vs elongated!
print("\n=== 12-FEATURE CONFORMATIONAL METRICS (STEP-4 TOPOLOGY-QUALIFIED) ===")
# Build lookup of Step-4 valid bn sets + max E423-N179
cohorts = {
    "wt_vanilla": w_van, "wt_masked": w_msk,
    "l403a_vanilla": l_van, "l403a_masked": l_msk,
    "f412l_vanilla": f_van, "f412l_masked": f_msk,
}

metrics_12 = [
    ("kink_angle_deg", "PIP/S6 kink angle (°)"),
    ("whole_s6_rotation_vs_8SD3_deg", "Whole-S6 rotation vs 8SD3 (°)"),
    ("pi_geometric_like_fraction", "S6 π-bulge fraction (geom)"),
    ("pi_bulge_binary", "S6 π-bulge present (binary)"),
    ("I401_pore_facing_score", "I401 pore-facing score"),
    ("I405_pore_facing_score", "I405 pore-facing score"),
    ("linker_radial_distance_A", "S4-S5 linker radial dist (Å)"),
    ("linker_residue_ca_displacement_median_A", "S4-S5 linker Cα disp vs 8SD3 (Å)"),
    ("linker_axial_z_A", "S4-S5 linker axial z (Å)"),
    ("F412_ca_displacement_vs_8SD3_A", "Pos-412 Cα disp vs 8SD3 (Å)"),
    ("F412_sidechain_centroid_displacement_vs_8SD3_A", "Pos-412 SC centroid disp (Å)"),
    ("F412_403_neighbor_shortest_heavy_A", "412–403 neighbor heavy (Å)"),
    ("F412_L316_same_shortest_heavy_A", "412–L316 same-chain heavy (Å)"),
    ("F412_L329_neighbor_shortest_heavy_A", "412–L329 neighbor heavy (Å)"),
    ("F412_403_neighbor_severe_overlap", "412–403 overlap <2.0 Å (%)"),
    ("nexus_any_severe_overlap", "Any nexus overlap <2.0 Å (%)"),
]

# Experimental benchmarks
exp_8sd3 = cm[cm["dataset"] == "8SD3"]
exp_8sda = cm[cm["dataset"] == "8SDA"]

summary_rows = []
for col, label in metrics_12:
    row = {"metric": col, "label": label}
    for exp_name, edf in [("8SD3_WT", exp_8sd3), ("8SDA_L403A_med", exp_8sda)]:
        vals = pd.to_numeric(edf[col], errors="coerce").dropna()
        if col in ("pi_bulge_binary", "F412_403_neighbor_severe_overlap", "nexus_any_severe_overlap"):
            row[exp_name] = f"{vals.mean()*100:.1f}%"
        else:
            row[exp_name] = f"{vals.median():.2f} [{vals.min():.2f}, {vals.max():.2f}]" if exp_name=="8SDA_L403A_med" else f"{vals.median():.2f}"
    for cname, cdf in cohorts.items():
        sub = cm[(cm["dataset"] == cname) & (cm["bn"].isin(set(cdf["bn"])))]
        vals = pd.to_numeric(sub[col], errors="coerce").dropna()
        if col in ("pi_bulge_binary", "F412_403_neighbor_severe_overlap", "nexus_any_severe_overlap"):
            row[cname] = f"{vals.mean()*100:.1f}%"
        else:
            row[cname] = f"{vals.median():.2f}"
    # F412L masked split: compact (<13.36) vs elongated (>=13.36) vs shifted (>=14.17)
    fm_sub = cm[(cm["dataset"] == "f412l_masked") & (cm["bn"].isin(set(f_msk["bn"])))].merge(
        f_msk[["bn", "e423_n179_max"]], on="bn", how="inner"
    )
    for tag, mask in [
        ("f412l_msk_compact", fm_sub["e423_n179_max"] < 13.36),
        ("f412l_msk_elong1336", fm_sub["e423_n179_max"] >= 13.36),
        ("f412l_msk_shift1417", fm_sub["e423_n179_max"] >= 14.17),
    ]:
        vals = pd.to_numeric(fm_sub.loc[mask, col], errors="coerce").dropna()
        if col in ("pi_bulge_binary", "F412_403_neighbor_severe_overlap", "nexus_any_severe_overlap"):
            row[tag] = f"{vals.mean()*100:.1f}%"
        else:
            row[tag] = f"{vals.median():.2f}"
    # Also compute subunit-level asymmetry (max - min across 4 chains) for key metrics later
    summary_rows.append(row)

tab_12 = pd.DataFrame(summary_rows)
print(tab_12.to_string(index=False))
tab_12.to_csv(OUT / "tier1_1_kv21_12features_all6cohorts.csv", index=False)

# Also check C4 symmetry vs C2 asymmetry in F412L masked elongated models!
# How many subunits per tetramer have E423-N179 >= 13.36 or >= 14.17?
e_cols = [f"CA_CA_{ch}_GLU425_CA-{ch}_ASN181_CA" for ch in ["A", "B", "C", "D"]]
n_sub_1336 = (f_msk[e_cols] >= 13.36).sum(axis=1)
n_sub_1417 = (f_msk[e_cols] >= 14.17).sum(axis=1)
e_spread = f_msk[e_cols].max(axis=1) - f_msk[e_cols].min(axis=1)
print("\n=== F412L MASKED SUBUNIT SYMMETRY (HOW MANY CHAINS ELONGATE PER TETRAMER?) ===")
print("Chains >=13.36 A counts:\n", n_sub_1336.value_counts().sort_index())
print("Chains >=14.17 A counts:\n", n_sub_1417.value_counts().sort_index())
print(f"Within-tetramer (max-min) E423-N179 spread in elongated (>=14.17): median={e_spread[f_msk['e423_n179_max']>=14.17].median():.2f} A, IQR=({e_spread[f_msk['e423_n179_max']>=14.17].quantile(0.25):.2f}–{e_spread[f_msk['e423_n179_max']>=14.17].quantile(0.75):.2f}) A (8SDA experimental spread = 16.24-11.28 = 4.96 A)")

# Check S6 C-tail flaring vs upstream S6/S4-S5 in F412L masked elongated vs compact using 6 pore-VSD landmarks!
landmarks = [
    ("K427-N179", [f"CA_CA_{ch}_LYS429_CA-{ch}_ASN181_CA" for ch in "ABCD"]),
    ("E423-N179", [f"CA_CA_{ch}_GLU425_CA-{ch}_ASN181_CA" for ch in "ABCD"]),
    ("E423-V182", [f"CA_CA_{ch}_GLU425_CA-{ch}_VAL184_CA" for ch in "ABCD"]),
    ("K420-N179", [f"CA_CA_{ch}_LYS422_CA-{ch}_ASN181_CA" for ch in "ABCD"]),
]
print("\n=== F412L MASKED COMPACT vs ELONGATED ACROSS PORE-VSD LANDMARKS (max of 4 chains) ===")
for lname, cols in landmarks:
    if all(c in f_msk.columns for c in cols):
        vals = f_msk[cols].max(axis=1)
        c_med = vals[f_msk["e423_n179_max"] < 13.36].median()
        e_med = vals[f_msk["e423_n179_max"] >= 14.17].median()
        w_med = w_msk[cols].max(axis=1).median()
        print(f"  {lname}: WT_msk={w_med:.2f} A | F412L_comp={c_med:.2f} A | F412L_shift1417={e_med:.2f} A (delta={e_med-c_med:+.2f} A)")

results["subunit_counts_1336"] = {int(k): int(v) for k, v in n_sub_1336.value_counts().sort_index().items()}
results["subunit_counts_1417"] = {int(k): int(v) for k, v in n_sub_1417.value_counts().sort_index().items()}
results["within_tetramer_spread_shift1417_median"] = round(float(e_spread[f_msk['e423_n179_max']>=14.17].median()), 2)

(OUT / "tier1_1_f412l.json").write_text(json.dumps(results, indent=2))
print("\nSaved tier1_1_f412l.json and tier1_1_kv21_12features_all6cohorts.csv")
