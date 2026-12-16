# Hugging Face Release Manifest — 50% ColabFold Amber Relaxed (`r10`) Suite

Published dataset repository: **[`adrishgz/vgic-mutant-structural-ensembles`](https://huggingface.co/datasets/adrishgz/vgic-mutant-structural-ensembles)**

All 18 production cohorts (6 CaV1.2, 6 Kv2.1, 6 NaV1.5; **9,000 ColabFold Amber `r10` models**) plus the **1,000-model CaV1.2 G406R `sc_free_gb`** sensitivity cohort are published in two clean namespaces:

1. **`coordinates_relaxed_50pct/`** — **20 per-cohort `.zip` archives** (500 PDBs each; 10,000 PDBs total, 5.32 GB) plus `MANIFEST.csv` with SHA-256 checksums.
2. **`data/<Channel>/relaxed_50pct/` & `data/molprobity/relaxed_50pct/`** — **194 individual derived tables** (783.7 MB) resolved automatically by `shared.data_access.hf_fetch_candidates()` while retaining the unrelaxed `r0–r10` tables under `data/<Channel>/<bucket>/...` for multi-recycle convergence analyses.

## Summary of published relaxed files

| Hugging Face prefix | Files | Size | Contents |
|---|---:|---:|---|
| `coordinates_relaxed_50pct/CaV1.2/` | 8 zips | 1.91 GB | 6 ColabFold Amber `r10` + 2 G406R `sc_free_gb` archives (4,000 PDBs) |
| `coordinates_relaxed_50pct/Kv2.1/` | 6 zips | 2.06 GB | 6 ColabFold Amber `r10` archives (3,000 PDBs) |
| `coordinates_relaxed_50pct/NaV1.5/` | 6 zips | 1.35 GB | 6 ColabFold Amber `r10` archives (3,000 PDBs) |
| `coordinates_relaxed_50pct/MANIFEST.csv` | 1 | 4 KB | Exact counts, byte sizes, and SHA-256 hashes for all 20 zips |
| `data/Cav1.2/relaxed_50pct/distances/` | 14 | 32.6 MB | All-model, 3 Å convergence-filtered, and side-chain distance tables (6 cohorts) |
| `data/Cav1.2/relaxed_50pct/rmsd/` | 1 | 12.4 MB | `Cav12_all_models_all_references_RMSD_contacts_OK3.csv.gz` |
| `data/Cav1.2/relaxed_50pct/rmsf/` | 20 | 106.2 MB | Aligned Cα coordinate arrays (`merged/`), per-residue profiles, references |
| `data/Cav1.2/relaxed_50pct/extra/` | 1 | 1.7 MB | `g406r_relaxation/g406r_relaxation_master.csv` (Amber vs. GBn2 salt-bridge comparison) |
| `data/Kv2.1/relaxed_50pct/distances/` | 57 | 90.7 MB | Distance tables, Step-1–4 QC & topology verdicts, and nexus side-chain tables |
| `data/Kv2.1/relaxed_50pct/rmsd/` | 1 | 33.8 MB | `Kv21_50pct_all_models_vs_8SD3_8SDA_RMSD.csv.gz` (v5 S1–S3-aligned & pocket RMSD) |
| `data/Kv2.1/relaxed_50pct/rmsf/` | 25 | 148.6 MB | Aligned Cα arrays (`merged/`), symmetry-averaged & chain-resolved profiles, references |
| `data/Kv2.1/relaxed_50pct/extra/` | 6 | 127.9 MB | Relaxed 12-feature conformational metrics (3,000 models, 12,008 chains) |
| `data/Nav1.5/relaxed_50pct/distances/` | 30 | 31.5 MB | Pore, gate, and `_extra_ifm` distance tables + IFM side-chain tables |
| `data/Nav1.5/relaxed_50pct/rmsd/` | 1 | 84.1 MB | `Nav15_all_models_all_references_RMSD_distances_OK3.csv.gz` |
| `data/Nav1.5/relaxed_50pct/rmsf/` | 20 | 110.1 MB | Aligned Cα arrays (`merged/`), per-residue profiles, references |
| `data/molprobity/relaxed_50pct/` | 18 | 4.1 MB | Per-cohort `phenix.clashscore` CSVs for all 18 relaxed `r10` cohorts (9,000 models) |
| **Total relaxed release** | **215** | **6.10 GB** | **20 PDB zips + MANIFEST + 194 derived data files (171 CSV/CSV.GZ + 23 array/JSON)** |

## Re-staging or re-uploading derived tables

```bash
# Dry run (verifies local directory structure and file counts without uploading)
VGIC_RELAXED_DATA_ROOT=/path/to/vgic_data_root_50pct_relaxed \
  python scripts/upload_relaxed_50pct_to_hf.py

# Publish to Hugging Face (requires `huggingface-cli login`)
VGIC_RELAXED_DATA_ROOT=/path/to/vgic_data_root_50pct_relaxed \
  python scripts/upload_relaxed_50pct_to_hf.py --upload
```
