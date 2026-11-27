# Hugging Face Release Manifest — 50% ColabFold Amber Relaxed (`r10`) Suite

Target dataset repository: **[`adrishgz/vgic-mutant-structural-ensembles`](https://huggingface.co/datasets/adrishgz/vgic-mutant-structural-ensembles)**

All 18 production cohorts (6 CaV1.2, 6 Kv2.1, 6 NaV1.5; **9,000 ColabFold Amber `r10` models**) plus the **1,000-model CaV1.2 G406R `sc_free_gb`** sensitivity cohort are staged under `data/<Channel>/relaxed_50pct/<bucket>/...` so `shared.data_access.hf_fetch_candidates()` resolves the relaxed tables by default while retaining the unrelaxed `r0–r10` tables under `data/<Channel>/<bucket>/...` for multi-recycle convergence analyses.

## Summary of files staged for upload

| Hugging Face target prefix | Files | Size (MB) | Contents |
|---|---:|---:|---|
| `data/Cav1.2/relaxed_50pct/distances/` | 14 | 32.6 | All-model, 3 Å convergence-filtered, and side-chain distance tables (6 cohorts) |
| `data/Cav1.2/relaxed_50pct/rmsd/` | 1 | 12.4 | `Cav12_all_models_all_references_RMSD_contacts.csv` (vs. 8HLP, 8WE6, 8FD7) |
| `data/Cav1.2/relaxed_50pct/rmsf/` | 20 | 106.2 | Aligned Cα coordinate arrays (`merged/`), per-residue profiles (`profiles/`), references |
| `data/Kv2.1/relaxed_50pct/distances/` | 57 | 90.7 | Distance tables, Step-1–4 QC & topology verdicts, and nexus side-chain tables (6 cohorts) |
| `data/Kv2.1/relaxed_50pct/rmsd/` | 1 | 33.8 | `Kv21_50pct_all_models_vs_8SD3_8SDA_RMSD.csv.gz` (v5 S1–S3-aligned & pocket RMSD) |
| `data/Kv2.1/relaxed_50pct/rmsf/` | 25 | 148.6 | Aligned Cα coordinate arrays (`merged/`), symmetry-averaged & chain-resolved profiles, references |
| `data/Nav1.5/relaxed_50pct/distances/` | 30 | 31.5 | Pore, gate, and `_extra_ifm` distance tables + IFM side-chain tables (6 cohorts) |
| `data/Nav1.5/relaxed_50pct/rmsd/` | 1 | 84.1 | `Nav15_all_models_all_references_RMSD.csv` (vs. 6UZ3, 7DTC, 7FBS, 8T6L, 8VYJ, 8VYK) |
| `data/Nav1.5/relaxed_50pct/rmsf/` | 20 | 110.1 | Aligned Cα coordinate arrays (`merged/`), per-residue profiles (`profiles/`), references |
| `data/molprobity/relaxed_50pct/` | 18 | 4.1 | Per-cohort `phenix.clashscore` CSVs for all 18 relaxed `r10` cohorts (9,000 models) |
| **Total** | **187** | **654.1** | **Complete 18-cohort post-relaxation derived-table release** |

## How to verify and publish

```bash
# Dry run (verifies local directory structure and file counts without uploading)
VGIC_RELAXED_DATA_ROOT=/path/to/vgic_data_root_50pct_relaxed \
  python scripts/upload_relaxed_50pct_to_hf.py

# Publish to Hugging Face (requires `huggingface-cli login`)
VGIC_RELAXED_DATA_ROOT=/path/to/vgic_data_root_50pct_relaxed \
  python scripts/upload_relaxed_50pct_to_hf.py --upload
```

> **Note on raw PDB coordinates:** The full 9,000 relaxed PDB coordinates (~18 GB uncompressed) remain archived on cluster storage and can be uploaded separately as compressed `.tar.zst`/`.tar.gz` bundles under `structures/relaxed_50pct/`. All 50 notebooks in this repository reproduce every figure and statistical table directly from the 654.1 MB derived tables listed above.
