# Targeted MSA Masking Reshapes Structural Sampling in Mutant Voltage-Gated Ion Channels

Analysis, quality-control, relaxation, and figure-panel repository for the manuscript *"Targeted MSA Masking Reshapes Structural Sampling in Mutant Voltage-Gated Ion Channels."*

- **Structural ensembles, MSAs, and derived tables (Hugging Face):** [`adrishgz/vgic-mutant-structural-ensembles`](https://huggingface.co/datasets/adrishgz/vgic-mutant-structural-ensembles) (20 relaxed PDB `.zip` archives, 18 gzipped vanilla and 50%-masked MSAs under `msas/`, and 193 derived tables)
- **MSA masking and ColabFold generation code:** [`adrishg/targetedMasking`](https://github.com/adrishg/targetedMasking)
- **Manuscript figure and notebook map:** [`docs/FIGURE_INDEX.md`](docs/FIGURE_INDEX.md)

<p align="center">
  <img src="docs/assets/Figure_1.png" alt="Overview and conceptual rationale of targeted MSA masking for structural ensemble sampling (Figure 1)" width="100%">
</p>

*Figure 1. Overview and conceptual rationale of targeted 50% MSA masking for AlphaFold2 structural ensemble sampling, recycle-convergence and quality filtering, and hypothesis generation.*

---

## Scope and datasets

This repository tracks analysis scripts, tests, and executed notebooks with inline plots so results can be inspected directly on GitHub. Large PDB ensembles and derived CSV/NPY tables live in the Hugging Face dataset linked above rather than in Git.

- **Default dataset (`VGIC_PROTOCOL_SET=relaxed_50pct`):** All 18 primary cohorts (6 Ca<sub>V</sub>1.2, 6 K<sub>V</sub>2.1, 6 Na<sub>V</sub>1.5; 9,000 terminal `r10` models) minimized with ColabFold Amber (`openmm`, restrained heavy atoms), plus the 1,000-model Ca<sub>V</sub>1.2 G406R `sc_free_gb` sensitivity cohort. Relaxation reduces median MolProbity clashscores by 88% to 97% (from 27.9–47.8 to 1.40–3.71) with minimal backbone displacement (`Cα` RMSD 0.11–0.26 Å).
- **Multi-recycle unrelaxed trajectories (`VGIC_PROTOCOL_SET=unrelaxed`):** Used by [`RecycleRetention_AllProtocols.ipynb`](RecycleRetention_AllProtocols.ipynb) and [`SamplingDepth_AllOK3_vs_First100.ipynb`](SamplingDepth_AllOK3_vs_First100.ipynb) to evaluate `r0–r10` convergence and sampling-depth stability.

---

## Running locally

To inspect plots and summary tables without installing anything, open any notebook directly on GitHub. To re-run notebooks or scripts locally:

```bash
git clone git@github.com:adrishg/vgic_mutants.git
cd vgic_mutants
pip install -r requirements.txt
```

`shared/data_access.py` downloads required derived tables on demand into `~/.cache/vgic-mutants/`. If you have a local copy of the data root, set `VGIC_DATA_ROOT`:

```bash
export VGIC_DATA_ROOT=/path/to/vgic_data_root_50pct_relaxed
export VGIC_OFFLINE=1   # optional: disable network downloads
jupyter lab
```

Run the test suite to verify the setup:

```bash
pytest
```

---

## Analysis guide

| Step | Topic / Manuscript section | Primary notebooks |
|---|---|---|
| **1. MSA evolutionary anatomy** | Entropy and coevolution changes under targeted 50% column masking | [`analysis/msa_evolutionary_anatomy/MSA_evolutionary_signal_and_masking_response.ipynb`](analysis/msa_evolutionary_anatomy/MSA_evolutionary_signal_and_masking_response.ipynb) |
| **2. Convergence and sampling depth** | `≤3 Å` recycle-to-recycle convergence (`r0–r10`) and seed-depth stability | [`RecycleRetention_AllProtocols.ipynb`](RecycleRetention_AllProtocols.ipynb), [`SamplingDepth_AllOK3_vs_First100.ipynb`](SamplingDepth_AllOK3_vs_First100.ipynb) |
| **3. Cross-channel WT baseline** | Ensemble RMSF and gate, filter, and VSD sampling across WT channels (Figs. 1–3) | [`paperFigures/CrossChannel_WT_RMSF.ipynb`](paperFigures/CrossChannel_WT_RMSF.ipynb), [`paperFigures/Figure2B_CrossChannel_DistanceSampling.ipynb`](paperFigures/Figure2B_CrossChannel_DistanceSampling.ipynb) |
| **4. K<sub>V</sub>2.1 L403A and F412L** | Pore-VSD separation (`E423–N179`), hydrophobic-nexus packing, and four-step topology QC (Figs. 4–5) | [`paperFigures/Kv21_50pct_S6_shift_comparison.ipynb`](paperFigures/Kv21_50pct_S6_shift_comparison.ipynb), [`kv21/Kv21_distanceDistribution_vsExperimental.ipynb`](kv21/Kv21_distanceDistribution_vsExperimental.ipynb), [`kv21/Kv21_L403A_conformational_validation.ipynb`](kv21/Kv21_L403A_conformational_validation.ipynb), [`kv21/Kv21_F412L_mutationSite_analysis.ipynb`](kv21/Kv21_F412L_mutationSite_analysis.ipynb) |
| **5. Na<sub>V</sub>1.5 WT and IFM→QQQ** | Standard vs. restricted mask designs, IFM-receptor proximity, and activation-gate geometry (Fig. 6) | [`nav15/Nav15_IFM_latching_analysis.ipynb`](nav15/Nav15_IFM_latching_analysis.ipynb), [`paperFigures/Nav15_figure5_pore_panels.ipynb`](paperFigures/Nav15_figure5_pore_panels.ipynb), [`nav15/Nav15_pore_shape_analysis.ipynb`](nav15/Nav15_pore_shape_analysis.ipynb), [`nav15/Nav15_QQQ_mutationSite_analysis.ipynb`](nav15/Nav15_QQQ_mutationSite_analysis.ipynb) |
| **6. Ca<sub>V</sub>1.2 G402S and G406R** | DI-S6/DIV-S6 register packing, G402S pivoting, and G406R relaxation sensitivity (Fig. 7, Fig. S2–S3) | [`paperFigures/CaV12_50pct_mutant_comparison.ipynb`](paperFigures/CaV12_50pct_mutant_comparison.ipynb), [`cav12/Cav12_G402S_mutationSite_analysis.ipynb`](cav12/Cav12_G402S_mutationSite_analysis.ipynb), [`cav12/Cav12_G406R_mutationSite_analysis.ipynb`](cav12/Cav12_G406R_mutationSite_analysis.ipynb), [`cav12/Cav12_G406R_relaxation_analysis.ipynb`](cav12/Cav12_G406R_relaxation_analysis.ipynb), [`cav12/Cav12_Timothy_S6_register_analysis.ipynb`](cav12/Cav12_Timothy_S6_register_analysis.ipynb) |
| **7. Post-relaxation and steric checks** | MolProbity clashscore reduction and phenotype retention across all 18 cohorts (Fig. S7, Table S5C) | [`paperFigures/AllChannels_PostRelaxation_Validation.ipynb`](paperFigures/AllChannels_PostRelaxation_Validation.ipynb), [`cav12/Cav12_MolProbity_clashscore_analysis.ipynb`](cav12/Cav12_MolProbity_clashscore_analysis.ipynb), [`kv21/Kv21_MolProbity_clashscore_analysis.ipynb`](kv21/Kv21_MolProbity_clashscore_analysis.ipynb), [`nav15/Nav15_MolProbity_clashscore_analysis.ipynb`](nav15/Nav15_MolProbity_clashscore_analysis.ipynb) |
| **8. Supplementary gallery and statistics** | Seed-clustered bootstraps, split-half replication, and Supplementary Figures S1–S7 | [`paperFigures/Supplementary_Figures_S1_to_S7.ipynb`](paperFigures/Supplementary_Figures_S1_to_S7.ipynb), [`analysis/statistics_revision/All_channels_reproducible_statistics.ipynb`](analysis/statistics_revision/All_channels_reproducible_statistics.ipynb), [`analysis/statistics_revision/Kv21_sampling_breadth_statistics.ipynb`](analysis/statistics_revision/Kv21_sampling_breadth_statistics.ipynb), [`notebooks/statistics/01_distance_distribution_statistics.ipynb`](notebooks/statistics/01_distance_distribution_statistics.ipynb) |

---

## Channels, constructs, and experimental references

| Channel | Constructs (500 `r10` models/cohort) | Active 50% mask protocol(s) | Experimental references |
|---|---|---|---|
| **Ca<sub>V</sub>1.2** | WT, G402S, G406R (6 cohorts; 3,000 models + 1,000 G406R `sc_free_gb`) | `vanilla`, `masked_v3_50pct` | 8FD7, 8HLP, 8WE6 |
| **K<sub>V</sub>2.1** | WT, L403A, F412L (6 cohorts; 3,000 models; Step-4 QC: WT 487/145, L403A 480/389, F412L 477/251) | `vanilla`, `masked_common99_50pct` | 8SD3 (WT), 8SDA (L403A); 9O10–9O13 |
| **Na<sub>V</sub>1.5** | WT, IFM→QQQ (6 cohorts; 3,000 models; QC: WT 499/500/500, QQQ 472/499/500) | `vanilla`, `masked_v1_50pct` (Standard), `masked_v2_50pct` (Restricted) | 6UZ3, 7DTC, 7FBS, 8T6L, 8VYJ, 8VYK |

---

## Repository structure

```text
.
├── README.md
├── RecycleRetention_AllProtocols.ipynb          # Multi-recycle (r0–r10) convergence retention
├── SamplingDepth_AllOK3_vs_First100.ipynb       # Sampling-depth sensitivity (r0–r10)
├── paperFigures/                                # Figure panel notebooks & builders (Figs. 1–7, S1–S7)
│   ├── Supplementary_Figures_S1_to_S7.ipynb     # Executed gallery & runner for Figs. S1–S7
│   ├── AllChannels_PostRelaxation_Validation.ipynb
│   ├── CrossChannel_WT_RMSF.ipynb
│   ├── Figure2B_CrossChannel_DistanceSampling.ipynb
│   ├── Kv21_50pct_S6_shift_comparison.ipynb
│   ├── Nav15_figure5_pore_panels.ipynb
│   ├── CaV12_50pct_mutant_comparison.ipynb
│   └── build_supp_fig_s1..s7_*.py
├── cav12/                                       # CaV1.2 notebooks (distances, RMSD, RMSF, MolProbity, G406R relax) + experimental PDBs
├── kv21/                                        # KV2.1 notebooks (distances, RMSD, RMSF, MolProbity, conformational validation) + PDBs
├── nav15/                                       # NaV1.5 notebooks (distances, RMSD, RMSF, MolProbity, IFM latching, pore shape) + PDBs
├── analysis/
│   ├── active_masked_cohorts.tsv                # Active 50% cohort manifest (CaV1.2, KV2.1, NaV1.5)
│   ├── kv21_active_masked_cohort.tsv            # Active KV2.1 99-position mask manifest
│   ├── msa_evolutionary_anatomy/                # MSA entropy/coevolution notebook & scripts
│   ├── post_relaxation/                         # 18-cohort post-relaxation audit & validation scripts
│   ├── statistics_revision/                     # Seed-clustered statistics notebooks & scripts
│   └── filter_chain/                            # Topology-filter chain validation
├── scripts/
│   ├── relaxation/                              # ColabFold Amber & OpenMM relaxation runners
│   ├── filtering/                               # 3 Å convergence + KV2.1 structural/interface/topology QC scripts
│   ├── cav12_distance_generation/               # Distance table builders
│   ├── kv21_distance_generation/
│   ├── nav15_distance_generation/
│   ├── ensemble_rmsf_analysis/                  # Per-residue RMSF & coordinate alignment pipelines
│   └── upload_relaxed_50pct_to_hf.py            # Staging/upload script for the Hugging Face release
├── shared/                                      # Core Python library (data_access, dataset_selection, plotting, stats, molprobity)
├── filter_stats/                                # Topology screen & LMM statistics module
├── docs/                                        # Figure index, workflow docs, known issues, HF release manifest
└── tests/                                       # Unit & regression test suite (`pytest`)
```

---

## Residue numbering conventions

All manuscript figures and plot labels use **experimental structure numbering**:

- **K<sub>V</sub>2.1 (rat):** AlphaFold2 construct and CSV columns are offset by `+2` residues relative to experimental cryo-EM structures 8SD3 and 8SDA (for example, CSV `G377` = paper `G375`, `L405A` = `L403A`, `F414L` = `F412L`, `E425–N181` = `E423–N179`). `shared/plotting.py` and `shared/kv21_experimental.py` apply this mapping automatically.
- **Ca<sub>V</sub>1.2 and Na<sub>V</sub>1.5:** Construct numbering is mapped to experimental reference numbering in `shared/experimental_overlays.py` and `shared/nav15_latching.py` (for example, Na<sub>V</sub>1.5 IFM construct `I1169/F1170/M1171` corresponds to canonical `I1485/F1486/M1487`).

## Documentation

- [`docs/FIGURE_INDEX.md`](docs/FIGURE_INDEX.md): Mapping from manuscript Figures 1–7, Supplementary Figures S1–S7, and Tables S0–S6 to notebooks and scripts.
- [`docs/dataset_state/RELAXED_50PCT_HF_MANIFEST.md`](docs/dataset_state/RELAXED_50PCT_HF_MANIFEST.md): File manifest for the Hugging Face `relaxed_50pct` release.
- [`docs/workflows/RMSD_WORKFLOW.md`](docs/workflows/RMSD_WORKFLOW.md): Experimental-comparison RMSD pipeline.
- [`docs/workflows/A3M_PROVENANCE.md`](docs/workflows/A3M_PROVENANCE.md): Provenance of the 50%-masked A3M alignments.
- [`docs/workflows/MOLPROBITY_ANALYSIS.md`](docs/workflows/MOLPROBITY_ANALYSIS.md): Local `phenix.clashscore` MolProbity audit workflow.
- [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md): Documented methodological caveats and analysis boundaries.
