import os
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from shared import data_access
from shared.dataset_selection import filtered_masked_distance_path

_DATA_ROOT = Path(os.environ.get("VGIC_DATA_ROOT", "."))
D_KV = _DATA_ROOT / "kv21" / "dataDistances"
D_RMSF = _DATA_ROOT / "kv21" / "dataRMSF" / "qc"
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

def parse_meta(df, col="bn"):
    out = pd.DataFrame(index=df.index)
    out["model"] = df[col].str.extract(r"model_(\d+)")[0].astype(int)
    out["seed"] = df[col].str.extract(r"seed_(\d+)")[0].astype(int)
    rec = df[col].str.extract(r"\.r(\d+)\.pdb$")[0]
    out["recycle"] = rec.fillna(-1).astype(int)
    out["traj"] = out["model"].astype(str) + "_s" + out["seed"].astype(str)
    return out

def load_all_stages(bg: str, is_masked: bool):
    b = bg.lower()
    if is_masked:
        raw_p = list(D_KV.glob(f"*{b}*common99*AF2_distances.csv"))[0]
        filt_p = data_access.resolve(filtered_masked_distance_path(REPO, "kv21", bg))
        topo_p = list(D_KV.glob(f"*{b}*common99*topology_verdicts.csv"))[0]
        chain_qc_p = list(D_KV.glob(f"*{b}*common99*chain_qc.csv"))[0]
    else:
        raw_p = D_KV / f"26-02-11_Kv2.1_{b}_vanillaAF2_distances_all.csv"
        filt_p = D_KV / f"26-02-11_Kv2.1_{b}_vanillaAF2_distances_all_ok_rmsd_3A_structural_interface_qc.csv"
        topo_p = D_KV / f"26-02-11_Kv2.1_{b}_vanilla_topology_verdicts.csv"
        chain_qc_p = D_KV / f"26-02-11_Kv2.1_{b}_vanillaAF2_distances_all_ok_rmsd_3A_structural_qc.csv"
    
    # Inspect all_ok3_selection_manifest too!
    e_cols = [f"CA_CA_{ch}_GLU425_CA-{ch}_ASN181_CA" for ch in "ABCD"]
    def read_min(path, need_e=False):
        head = pd.read_csv(path, nrows=1)
        mcol = [c for c in head.columns if "pdb" in c.lower() or "model_name" in c.lower() or "file" in c.lower()][0]
        use = [mcol] + ([c for c in e_cols if c in head.columns] if need_e else [])
        df = pd.read_csv(path, usecols=use, low_memory=False)
        df["bn"] = df[mcol].map(lambda x: Path(str(x)).name)
        meta = parse_meta(df, "bn")
        df = pd.concat([df, meta], axis=1)
        if need_e and all(c in df.columns for c in e_cols):
            df["e423_max"] = df[e_cols].max(axis=1)
        return df

    raw = read_min(raw_p, need_e=True)
    # Exclude r0 and final (-1) to get r1..r10
    raw_r1_10 = raw[raw["recycle"] >= 1].copy()
    
    topo = pd.read_csv(topo_p)
    topo["bn"] = topo["pdb_file"].map(lambda x: Path(str(x)).name)
    tmeta = parse_meta(topo, "bn")
    topo = pd.concat([topo.drop(columns=["model", "seed", "recycle"], errors="ignore"), tmeta], axis=1)
    
    # Check what is in filt_p and chain_qc_p!
    filt = read_min(filt_p, need_e=True)
    cqc = read_min(chain_qc_p, need_e=True)
    return raw, raw_r1_10, cqc, filt, topo

# Also check kv21_all_ok3_selection_manifest.csv to see pure <=3A convergence counts!
man = pd.read_csv(D_RMSF / "kv21_all_ok3_selection_manifest.csv", low_memory=False)
print("=== kv21_all_ok3_selection_manifest.csv columns ===")
print(man.columns.tolist())
print(man.groupby(["condition", "protocol"]).size() if "condition" in man.columns and "protocol" in man.columns else man.iloc[:, :4].head())

funnel_rows = []
model_strat_rows = []
lomo_rows = []
topo_fail_rows = []

for bg in ["WT", "L403A", "F412L"]:
    for is_masked in [False, True]:
        prot = "masked" if is_masked else "vanilla"
        raw, raw_r1_10, cqc, filt, topo = load_all_stages(bg, is_masked)
        
        # Merge topo onto raw_r1_10, cqc, and filt!
        raw_t = raw_r1_10.merge(topo[["bn", "wiring", "box_corners", "s6_on_own_s5", "wiring_ok", "box_corners_ok", "s6_on_own_s5_ok", "topology_ok"]], on="bn", how="left")
        cqc_t = cqc.merge(topo[["bn", "wiring_ok", "box_corners_ok", "s6_on_own_s5_ok", "topology_ok"]], on="bn", how="left")
        filt_t = filt.merge(topo[["bn", "wiring_ok", "box_corners_ok", "s6_on_own_s5_ok", "topology_ok"]], on="bn", how="left")
        
        # Check >27A among cqc vs filt
        cqc_gt27 = (cqc_t["e423_max"] > 27.0)
        filt_gt27 = (filt_t["e423_max"] > 27.0)
        cqc_topo_ok = cqc_t[cqc_t["topology_ok"] == True]
        filt_topo_ok = filt_t[filt_t["topology_ok"] == True]
        
        # Did >27A filter remove ANY topology-valid snapshots?
        topo_ok_removed_by_27 = cqc_topo_ok[~cqc_topo_ok["bn"].isin(set(filt_topo_ok["bn"]))]
        
        funnel_rows.append({
            "cohort": f"{bg}_{prot}",
            "raw_all_snaps": len(raw),
            "raw_r1_10_snaps": len(raw_r1_10),
            "raw_traj": raw_r1_10["traj"].nunique(),
            "raw_topo_ok_snaps": int((raw_t["topology_ok"] == True).sum()),
            "raw_topo_ok_traj": int(raw_t.loc[raw_t["topology_ok"] == True, "traj"].nunique()),
            "stage_cqc_snaps": len(cqc_t),
            "stage_cqc_traj": cqc_t["traj"].nunique(),
            "stage_cqc_gt27_snaps": int(cqc_gt27.sum()),
            "stage_filt_snaps": len(filt_t),
            "stage_filt_traj": filt_t["traj"].nunique(),
            "stage_filt_gt27_snaps": int(filt_gt27.sum()),
            "step4_on_cqc_snaps": len(cqc_topo_ok),
            "step4_on_cqc_traj": cqc_topo_ok["traj"].nunique(),
            "step4_on_filt_snaps": len(filt_topo_ok),
            "step4_on_filt_traj": filt_topo_ok["traj"].nunique(),
            "topo_ok_removed_by_interface_qc": len(topo_ok_removed_by_27),
        })
        
        # Failure mode breakdown among filt_t (and raw_t)
        f_sub = filt_t
        topo_fail_rows.append({
            "cohort": f"{bg}_{prot}",
            "n_filt_snaps": len(f_sub),
            "pass_all": int((f_sub["topology_ok"] == True).sum()),
            "fail_any": int((f_sub["topology_ok"] == False).sum()),
            "fail_wiring_only": int(((f_sub["wiring_ok"] == False) & (f_sub["box_corners_ok"] == True) & (f_sub["s6_on_own_s5_ok"] == True)).sum()),
            "fail_wiring_any": int((f_sub["wiring_ok"] == False).sum()),
            "fail_box_any": int((f_sub["box_corners_ok"] == False).sum()),
            "fail_s6s5_any": int((f_sub["s6_on_own_s5_ok"] == False).sum()),
        })
        
        # Model 1-5 stratification (both filt_t and step4 filt_topo_ok)
        for m_id in range(1, 6):
            sub_pre = filt_t[filt_t["model"] == m_id]
            sub_ok = filt_topo_ok[filt_topo_ok["model"] == m_id]
            # Per-trajectory medians for E423-N179
            tmed = sub_ok.groupby("traj")["e423_max"].median()
            model_strat_rows.append({
                "cohort": f"{bg}_{prot}",
                "model": f"model_{m_id}",
                "pre_step4_traj": sub_pre["traj"].nunique(),
                "pre_step4_snaps": len(sub_pre),
                "step4_traj": sub_ok["traj"].nunique(),
                "step4_snaps": len(sub_ok),
                "traj_retention_pct": round(sub_ok["traj"].nunique() / 100.0 * 100, 1),
                "e423_median_snaps": round(float(sub_ok["e423_max"].median()), 3) if len(sub_ok) else np.nan,
                "e423_median_traj": round(float(tmed.median()), 3) if len(tmed) else np.nan,
                "pct_ge_1336_snaps": round(float((sub_ok["e423_max"] >= 13.36).mean()*100), 2) if len(sub_ok) else np.nan,
                "pct_ge_1417_snaps": round(float((sub_ok["e423_max"] >= 14.17).mean()*100), 2) if len(sub_ok) else np.nan,
            })
        
        # Leave-one-AF2-model-out sensitivity
        lomo_meds = []
        lomo_1336 = []
        lomo_1417 = []
        for drop_m in range(1, 6):
            sub_l = filt_topo_ok[filt_topo_ok["model"] != drop_m]
            tmed = sub_l.groupby("traj")["e423_max"].median()
            lomo_meds.append(float(tmed.median()))
            lomo_1336.append(float((sub_l["e423_max"] >= 13.36).mean()*100))
            lomo_1417.append(float((sub_l["e423_max"] >= 14.17).mean()*100))
        lomo_rows.append({
            "cohort": f"{bg}_{prot}",
            "full_traj_median": round(float(filt_topo_ok.groupby("traj")["e423_max"].median().median()), 3),
            "lomo_traj_median_min": round(min(lomo_meds), 3),
            "lomo_traj_median_max": round(max(lomo_meds), 3),
            "lomo_pct1336_range": f"{min(lomo_1336):.1f}%–{max(lomo_1336):.1f}%",
            "lomo_pct1417_range": f"{min(lomo_1417):.1f}%–{max(lomo_1417):.1f}%",
        })

f_df = pd.DataFrame(funnel_rows)
m_df = pd.DataFrame(model_strat_rows)
l_df = pd.DataFrame(lomo_rows)
tf_df = pd.DataFrame(topo_fail_rows)

print("\n=== 3-STAGE QC FUNNEL (KV2.1) ===")
print(f_df.to_string(index=False))
print("\n=== TOPOLOGY FAILURE MODE BREAKDOWN (ON POST-CONVERGENCE/INTERFACE-QC SNAPSHOTS) ===")
print(tf_df.to_string(index=False))
print("\n=== MODEL_1..5 SURVIVAL STRATIFICATION ===")
print(m_df.to_string(index=False))
print("\n=== LEAVE-ONE-AF2-MODEL-OUT SENSITIVITY ===")
print(l_df.to_string(index=False))

# Balanced model-matched sensitivity check (equal weight per surviving model_1..5, and exact model-by-model contrasts!)
print("\n=== MODEL-BY-MODEL PAIRED CONTRASTS (L403A - WT, F412L - WT, MASKED - VANILLA) ===")
piv = m_df.pivot(index="model", columns="cohort", values="e423_median_traj")
print(piv.to_string())
print("\nEqual-model-weighted means across model_1..5 (only models with data):")
for c in piv.columns:
    print(f"  {c:15s}: mean_of_5_models={piv[c].mean():.3f} A, median_of_5_models={piv[c].median():.3f} A")
print(f"\nModel-matched deltas (mean across model_1..5):")
print(f"  WT masked - WT vanilla:       {(piv['WT_masked'] - piv['WT_vanilla']).mean():+.3f} A (per model: {dict(round(piv['WT_masked'] - piv['WT_vanilla'], 3))})")
print(f"  L403A masked - WT masked:     {(piv['L403A_masked'] - piv['WT_masked']).mean():+.3f} A (per model: {dict(round(piv['L403A_masked'] - piv['WT_masked'], 3))})")
print(f"  F412L masked - WT masked:     {(piv['F412L_masked'] - piv['WT_masked']).mean():+.3f} A (per model: {dict(round(piv['F412L_masked'] - piv['WT_masked'], 3))})")

f_df.to_csv(OUT / "tier1_2_3_kv21_qc_funnel.csv", index=False)
m_df.to_csv(OUT / "tier1_2_3_kv21_model_stratification.csv", index=False)
l_df.to_csv(OUT / "tier1_2_3_kv21_lomo.csv", index=False)
tf_df.to_csv(OUT / "tier1_2_3_kv21_topo_failures.csv", index=False)
