#!/usr/bin/env python3
"""Compare colabfold_amber vs sc_free_gb across all completed Cav1.2 G406R models (vanilla + masked)."""

from __future__ import annotations

import os

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

D = Path(os.path.expandvars("${VGIC_CLUSTER_ROOT}/analysis/g406r_relaxation_1000"))

rows = []
for mode in ("colabfold_amber", "sc_free_gb"):
    for p in sorted((D / mode / "metrics").glob("*.json")):
        try:
            rows.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass

df = pd.DataFrame(rows)
out_csv = D / "g406r_relaxation_interim_snapshot.csv"
df.to_csv(out_csv, index=False)

n_cf = int((df["relax_mode"] == "colabfold_amber").sum())
n_gb = int((df["relax_mode"] == "sc_free_gb").sum())
print(f"Loaded {len(df)} total JSON records ({n_cf} colabfold_amber, {n_gb} sc_free_gb)")

print("\n=== 1. OVERALL COMPARISON: VANILLA VS MASKED x PROTOCOL (PRE vs POST) ===")
for prot in ("vanilla", "masked_v3_50pct"):
    for mode in ("colabfold_amber", "sc_free_gb"):
        s = df[(df["protocol"] == prot) & (df["relax_mode"] == mode)]
        pre_cl = 100 * (s["pre_r406_sc_t1531"] < 2.0).mean()
        post_cl = 100 * (s["post_r406_sc_t1531"] < 2.0).mean()
        post_any_cl = 100 * (s["post_r406_sc_min_div"] < 2.0).mean()
        pre_sb28 = 100 * (s["pre_r406_sb_d1528"] < 3.5).mean()
        post_sb28 = 100 * (s["post_r406_sb_d1528"] < 3.5).mean()
        pre_sb33 = 100 * (s["pre_r406_sb_d1533"] < 3.5).mean()
        post_sb33 = 100 * (s["post_r406_sb_d1533"] < 3.5).mean()
        post_sb_any = 100 * ((s["post_r406_sb_d1528"] < 3.5) | (s["post_r406_sb_d1533"] < 3.5)).mean()
        dca = (s["post_ca_406_1531"] - s["pre_ca_406_1531"]).median()
        print(
            f"  {prot:16s} | {mode:15s} (n={len(s):3d}) | "
            f"T1531: {s.pre_r406_sc_t1531.median():.2f}->{s.post_r406_sc_t1531.median():.2f}A "
            f"(cl {pre_cl:4.1f}%->{post_cl:4.1f}%, any_div {post_any_cl:4.1f}%) | "
            f"SB28(<3.5): {pre_sb28:4.1f}%->{post_sb28:4.1f}% ({s.post_r406_sb_d1528.median():.2f}A) | "
            f"SB33(<3.5): {pre_sb33:4.1f}%->{post_sb33:4.1f}% ({s.post_r406_sb_d1533.median():.2f}A) | "
            f"either: {post_sb_any:4.1f}% | "
            f"dCA={dca:+.2f}A | globRMSD={s.global_ca_rmsd_A.median():.2f}A | R406_scRMSD={s.r406_sc_rmsd_in_local_frame_A.median():.2f}A"
        )

print("\n=== 2. HEAD-TO-HEAD PAIRED AGREEMENT (colabfold_amber vs sc_free_gb ON SAME MODELS) ===")
cf = df[df["relax_mode"] == "colabfold_amber"].set_index("task_index")
gb = df[df["relax_mode"] == "sc_free_gb"].set_index("task_index")
common = cf.index.intersection(gb.index)
cf, gb = cf.loc[common], gb.loc[common]
n_v = int((cf["protocol"] == "vanilla").sum())
n_m = int((cf["protocol"] == "masked_v3_50pct").sum())
print(f"Matched models with BOTH protocols: n={len(common)} (vanilla={n_v}, masked={n_m})")
for col in (
    "post_r406_sc_t1531",
    "post_r406_sb_d1528",
    "post_r406_sb_d1533",
    "post_ca_406_1531",
    "r406_sc_rmsd_in_local_frame_A",
):
    r, _ = spearmanr(cf[col], gb[col], nan_policy="omit")
    diff = (gb[col] - cf[col]).median()
    iqr = (gb[col] - cf[col]).quantile(0.75) - (gb[col] - cf[col]).quantile(0.25)
    print(f"  {col:30s} | rho={r:+.3f} | med(sc_free_gb - colabfold)={diff:+.2f} A (IQR={iqr:.2f})")

for prot_lbl, mask_sel in [
    ("ALL", np.ones(len(common), dtype=bool)),
    ("VANILLA", (cf["protocol"] == "vanilla").to_numpy()),
    ("MASKED", (cf["protocol"] == "masked_v3_50pct").to_numpy()),
]:
    print(f"  -- Categorical Salt-Bridge Agreement ({prot_lbl}, n={int(mask_sel.sum())}) --")
    for label, col in [("SB D1528 <3.5A", "post_r406_sb_d1528"), ("SB D1533 <3.5A", "post_r406_sb_d1533")]:
        a = cf.loc[mask_sel, col] < 3.5
        b = gb.loc[mask_sel, col] < 3.5
        agree = 100 * (a == b).mean()
        both_yes = int((a & b).sum())
        cf_only = int((a & ~b).sum())
        gb_only = int((~a & b).sum())
        both_no = int((~a & ~b).sum())
        print(
            f"    {label:16s} | agree={agree:5.1f}% | "
            f"both_yes={both_yes:3d}, cf_only={cf_only:3d}, gb_only={gb_only:3d}, both_no={both_no:3d}"
        )

print("\n=== 3. STRATIFIED BY PRE-RELAXATION SEVERITY ===")
for strat in sorted(df["stratum"].unique()):
    for mode in ("colabfold_amber", "sc_free_gb"):
        s = df[(df["stratum"] == strat) & (df["relax_mode"] == mode)]
        print(
            f"  {strat:22s} | {mode:15s} (n={len(s):3d}) | "
            f"T1531: {s.pre_r406_sc_t1531.median():.2f}->{s.post_r406_sc_t1531.median():.2f} "
            f"(cl {100*(s.post_r406_sc_t1531<2).mean():4.1f}%) | "
            f"SB28={100*(s.post_r406_sb_d1528<3.5).mean():4.1f}% ({s.post_r406_sb_d1528.median():.2f}A) | "
            f"SB33={100*(s.post_r406_sb_d1533<3.5).mean():4.1f}% ({s.post_r406_sb_d1533.median():.2f}A) | "
            f"dCA={(s.post_ca_406_1531-s.pre_ca_406_1531).median():+.2f}A | R406_scRMSD={s.r406_sc_rmsd_in_local_frame_A.median():.2f}A"
        )

print("\n=== 4. STRATIFIED BY AF2 MODEL_1..5 (MASKED vs VANILLA) ===")
for prot in ("vanilla", "masked_v3_50pct"):
    print(f"  -- {prot} --")
    for mnum in sorted(df["model_number"].unique()):
        s_cf = df[(df["protocol"] == prot) & (df["relax_mode"] == "colabfold_amber") & (df["model_number"] == mnum)]
        s_gb = df[(df["protocol"] == prot) & (df["relax_mode"] == "sc_free_gb") & (df["model_number"] == mnum)]
        print(
            f"    model_{mnum} (n={len(s_cf):2d}/{len(s_gb):2d}) | pre_T1531={s_cf.pre_r406_sc_t1531.median():.2f}A | "
            f"cf: SB28={100*(s_cf.post_r406_sb_d1528<3.5).mean():4.1f}%, SB33={100*(s_cf.post_r406_sb_d1533<3.5).mean():4.1f}% | "
            f"gb: SB28={100*(s_gb.post_r406_sb_d1528<3.5).mean():4.1f}%, SB33={100*(s_gb.post_r406_sb_d1533<3.5).mean():4.1f}%"
        )
