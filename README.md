# Targeted multiple sequence alignment masking reshapes structural sampling in mutant voltage-gated ion channels

Analysis, quality-control, relaxation, nonparametric statistics, and figure-panel repository for the manuscript *"Targeted multiple sequence alignment masking reshapes structural sampling in mutant voltage-gated ion channels."*

- **Structural ensembles, MSAs, and derived tables (Hugging Face):** [`adrishgz/vgic-mutant-structural-ensembles`](https://huggingface.co/datasets/adrishgz/vgic-mutant-structural-ensembles) (20 relaxed PDB `.zip` archives, 18 gzipped vanilla and 50%-masked MSAs under `msas/`, and 194 relaxed derived data files [171 CSV/CSV.GZ tables and 23 array/metadata files] plus matched unrelaxed files)
- **MSA masking and ColabFold generation code:** [`adrishg/targetedMasking`](https://github.com/adrishg/targetedMasking)
- **Manuscript figure, table, and notebook map:** [`docs/FIGURE_INDEX.md`](docs/FIGURE_INDEX.md)

<p align="center">
  <img src="docs/assets/Figure_1.png" alt="Overview and conceptual rationale of targeted MSA masking for structural ensemble sampling (Figure 1)" width="100%">
</p>

*Figure 1. Overview and conceptual rationale of targeted 50% MSA masking for AlphaFold2 structural ensemble sampling, recycle-convergence and quality filtering, and hypothesis generation.*

---

## Scope and datasets

This repository tracks analysis scripts, tests, and executed notebooks with inline plots so results can be inspected directly on GitHub. Large PDB ensembles and derived CSV/NPY tables live in the Hugging Face dataset linked above rather than in Git.

- **Default dataset (`VGIC_PROTOCOL_SET=relaxed_50pct`):** All 18 primary cohorts (6 Ca<sub>V</sub>1.2, 6 K<sub>V</sub>2.1, 6 Na<sub>V</sub>1.5; 9,000 terminal `r10` models) minimized with ColabFold Amber (`openmm`, restrained heavy atoms), plus the 1,000-model Ca<sub>V</sub>1.2 G406R `sc_free_gb` sensitivity cohort. Relaxation reduces median MolProbity clashscores by 88% to 97% (from 27.9–47.8 to 1.40–3.71) with minimal backbone displacement (`Cα` RMSD 0.11–0.26 Å).
- **Multi-recycle unrelaxed trajectories (`VGIC_PROTOCOL_SET=unrelaxed`):** Used by [`RecycleRetention_AllProtocols.ipynb`](RecycleRetention_AllProtocols.ipynb) and [`SamplingDepth_AllOK3_vs_First100.ipynb`](SamplingDepth_AllOK3_vs_First100.ipynb) to evaluate `r0–r10` convergence and sampling-depth stability.
- **Nonparametric statistical framework:** All primary uncertainty intervals and distributional comparisons use whole-seed cluster bootstrapping, empirical Q–Q plots, quantile shift functions (`ΔQ` across `Q5–Q95`), five-number summaries (`Supplementary Fig. S10`, `Supplementary Table S8`), threshold-free `1 − ECDF` survival curves, Cliff's δ, `r10`-only Fisher's exact tests, and seed-balanced 1D Wasserstein (`W1` / `W1/IQR`) rankings without parametric linear mixed-effects models.

---

## Running locally

To inspect plots and summary tables without installing anything, open any notebook directly on GitHub. To re-run notebooks or scripts locally:

```bash
git clone https://github.com/adrishg/vgic_mutants.git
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

| Step | Topic / Manuscript section | Primary notebooks & scripts |
|---|---|---|
| **1. MSA evolutionary anatomy** | Entropy and coevolution changes under targeted 50% column masking (MSA diagnostics) | [`analysis/msa_evolutionary_anatomy/MSA_evolutionary_signal_and_masking_response.ipynb`](analysis/msa_evolutionary_anatomy/MSA_evolutionary_signal_and_masking_response.ipynb) |
| **2. Convergence and sampling depth** | `≤3 Å` recycle-to-recycle convergence (`r0–r10`) and seed-depth stability (Fig. S5, Table S7) | [`RecycleRetention_AllProtocols.ipynb`](RecycleRetention_AllProtocols.ipynb), [`SamplingDepth_AllOK3_vs_First100.ipynb`](SamplingDepth_AllOK3_vs_First100.ipynb) |
| **3. Cross-channel WT baseline** | Ensemble RMSF and gate, filter, and VSD sampling across WT channels (Fig. 3) | [`paperFigures/CrossChannel_WT_RMSF.ipynb`](paperFigures/CrossChannel_WT_RMSF.ipynb), [`paperFigures/Figure2B_CrossChannel_DistanceSampling.ipynb`](paperFigures/Figure2B_CrossChannel_DistanceSampling.ipynb) |
| **4. K<sub>V</sub>2.1 L403A and F412L** | Pore–VSD separation (`E423–N179`), 6-landmark vector, hydrophobic-nexus packing, and four-step topology QC (Figs. 4–5, Figs. S1, S4, S6) | [`paperFigures/Kv21_50pct_S6_shift_comparison.ipynb`](paperFigures/Kv21_50pct_S6_shift_comparison.ipynb), [`analysis/statistics_revision/scripts/run_kv21_landmark_direction.py`](analysis/statistics_revision/scripts/run_kv21_landmark_direction.py), [`kv21/Kv21_L403A_conformational_validation.ipynb`](kv21/Kv21_L403A_conformational_validation.ipynb), [`kv21/Kv21_F412L_mutationSite_analysis.ipynb`](kv21/Kv21_F412L_mutationSite_analysis.ipynb) |
| **5. Na<sub>V</sub>1.5 WT and IFM→QQQ** | Joint IFM–CTD conformational basins (`F/Q1486–N1659` & `M1498–F1855`), pocket-inclusive (`v1`) vs. pocket-sparing (`v2`) masks, S6 gate coupling, and pLDDT profiles (Fig. 6, Fig. S8) | [`paperFigures/build_nav15_fig6_ifm_ctd_panels.py`](paperFigures/build_nav15_fig6_ifm_ctd_panels.py), [`paperFigures/build_supp_fig_s8_nav15_plddt.py`](paperFigures/build_supp_fig_s8_nav15_plddt.py), [`nav15/Nav15_IFM_latching_analysis.ipynb`](nav15/Nav15_IFM_latching_analysis.ipynb), [`nav15/Nav15_pore_shape_analysis.ipynb`](nav15/Nav15_pore_shape_analysis.ipynb) |
| **6. Ca<sub>V</sub>1.2 G402S and G406R** | DI-S6/DIV-S6 register packing, G402S rigid-body hinge pivot, and G406R Amber vs. GBn2 relaxation sensitivity (Fig. 7, Figs. S2, S3, S9) | [`paperFigures/CaV12_50pct_mutant_comparison.ipynb`](paperFigures/CaV12_50pct_mutant_comparison.ipynb), [`paperFigures/build_supp_fig_s3_cav12_g406r_relaxation.py`](paperFigures/build_supp_fig_s3_cav12_g406r_relaxation.py), [`paperFigures/build_supp_fig_s9_cav12_hinge.py`](paperFigures/build_supp_fig_s9_cav12_hinge.py), [`cav12/Cav12_G406R_relaxation_analysis.ipynb`](cav12/Cav12_G406R_relaxation_analysis.ipynb) |
| **7. Post-relaxation and steric checks** | MolProbity clashscore reduction and phenotype preservation across all 18 cohorts (Fig. S7, Tables S6A–C) | [`paperFigures/build_supp_fig_s7_post_relaxation.py`](paperFigures/build_supp_fig_s7_post_relaxation.py), [`paperFigures/AllChannels_PostRelaxation_Validation.ipynb`](paperFigures/AllChannels_PostRelaxation_Validation.ipynb), [`cav12/Cav12_MolProbity_clashscore_analysis.ipynb`](cav12/Cav12_MolProbity_clashscore_analysis.ipynb), [`kv21/Kv21_MolProbity_clashscore_analysis.ipynb`](kv21/Kv21_MolProbity_clashscore_analysis.ipynb), [`nav15/Nav15_MolProbity_clashscore_analysis.ipynb`](nav15/Nav15_MolProbity_clashscore_analysis.ipynb) |
| **8. Nonparametric Q–Q, quantiles & gallery** | Empirical Q–Q plots, whole-seed bootstrap quantile shift functions (`ΔQ`), 18-cohort five-number summaries, and Supplementary Figures S1–S10 (Fig. S10, Tables S7–S8) | [`paperFigures/build_supp_fig_s10_qq.py`](paperFigures/build_supp_fig_s10_qq.py), [`paperFigures/Supplementary_Figures_S1_to_S7.ipynb`](paperFigures/Supplementary_Figures_S1_to_S7.ipynb), [`analysis/statistics_revision/All_channels_reproducible_statistics.ipynb`](analysis/statistics_revision/All_channels_reproducible_statistics.ipynb), [`notebooks/statistics/01_distance_distribution_statistics.ipynb`](notebooks/statistics/01_distance_distribution_statistics.ipynb) |

---

## Channels, constructs, and experimental references

| Channel | Constructs (500 `r10` models/cohort) | Active 50% mask protocol(s) | Experimental references |
|---|---|---|---|
| **Ca<sub>V</sub>1.2** | WT, G402S, G406R (6 cohorts; 3,000 models + 1,000 G406R `sc_free_gb`) | `vanilla`, `masked_v3_50pct` (L401 at 50% across all three; G402S 397–400 & 402–406 [9 cols] and G406R 402–406 [5 cols] at 100%) | 8FD7, 8HLP, 8WE6 |
| **K<sub>V</sub>2.1** | WT, L403A, F412L (6 cohorts; 3,000 models; Step-4 QC: WT 487/145, L403A 480/389, F412L 477/251) | `vanilla`, `masked_common99_50pct` (mutated column at 100%) | 8SD3 (WT), 8SDA (L403A); 9O10–9O13 |
| **Na<sub>V</sub>1.5** | WT, IFM→QQQ (6 cohorts; 3,000 models; Step-4 QC: WT 499/500/500, QQQ 472/499/500) | `vanilla`, `masked_v1_50pct` (pocket-inclusive v1), `masked_v2_50pct` (pocket-sparing v2) | 6UZ3, 7DTC, 7FBS, 8T6L, 8VYJ, 8VYK |

---

## Repository structure

```text
.
├── README.md
├── LICENSE                                      # MIT license
├── requirements.txt                             # Python dependencies
├── RecycleRetention_AllProtocols.ipynb          # Multi-recycle (r0–r10) convergence retention
├── SamplingDepth_AllOK3_vs_First100.ipynb       # Sampling-depth sensitivity (r0–r10)
├── paperFigures/                                # Figure panel notebooks & builders (Figs. 1–7, S1–S10)
│   ├── build_nav15_fig6_ifm_ctd_panels.py       # Fig. 6B–D (IFM–CTD basins & opposing S6 gate)
│   ├── build_cav12_fig7_cd_panels.py            # Fig. 7C–D (CaV1.2 G406R/G402S packing)
│   ├── build_supp_fig_s1..s10_*.py              # Final Supplementary Figures S1–S10 & Table S8 builders
│   ├── Supplementary_Figures_S1_to_S7.ipynb     # Executed gallery & runner for Figs. S1–S7
│   └── AllChannels_PostRelaxation_Validation.ipynb
├── cav12/                                       # CaV1.2 notebooks & experimental PDBs
├── kv21/                                        # KV2.1 notebooks & experimental PDBs
├── nav15/                                       # NaV1.5 notebooks & experimental PDBs
├── analysis/
│   ├── active_masked_cohorts.tsv                # Active 50% cohort manifest (CaV1.2, KV2.1, NaV1.5)
│   ├── kv21_active_masked_cohort.tsv            # Active KV2.1 99-position mask manifest
│   ├── msa_evolutionary_anatomy/                # MSA entropy/coevolution notebook & scripts
│   ├── post_relaxation/                         # 18-cohort post-relaxation audit & validation scripts
│   ├── statistics_revision/                     # Whole-seed bootstrap & Step-4 landmark direction scripts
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
├── filter_stats/                                # Reference-free four-step topology QC screen (`filter_chain.py`)
├── docs/                                        # Figure index, construct/outcome/mask registries, workflow docs, HF manifest
└── tests/                                       # Unit & regression test suite (`pytest`)
```

---

## Residue numbering conventions

All manuscript figures and plot labels use **experimental structure numbering**:

- **K<sub>V</sub>2.1 (rat):** AlphaFold2 construct and CSV columns are offset by `+2` residues relative to experimental cryo-EM structures 8SD3 and 8SDA (for example, CSV `G377` = paper `G375`, `L405A` = `L403A`, `F414L` = `F412L`, `E425–N181` = `E423–N179`). `shared/plotting.py` and `shared/kv21_experimental.py` apply this mapping automatically.
- **Ca<sub>V</sub>1.2 and Na<sub>V</sub>1.5:** Construct numbering is mapped to experimental reference numbering in `shared/experimental_overlays.py` and `shared/nav15_latching.py` (for example, Na<sub>V</sub>1.5 IFM construct `I1169/F1170/M1171` corresponds to canonical `I1485/F1486/M1487`, `M1182` = `M1498`, `N1343` = `N1659`, `F1539` = `F1855`).

## Documentation

- [`docs/FIGURE_INDEX.md`](docs/FIGURE_INDEX.md): Mapping from manuscript Figures 1–7, Main Table 1, Supplementary Figures S1–S10, and Supplementary Tables S1–S8 to notebooks and scripts.
- [`docs/dataset_state/RELAXED_50PCT_HF_MANIFEST.md`](docs/dataset_state/RELAXED_50PCT_HF_MANIFEST.md): File manifest for the Hugging Face `relaxed_50pct` release.
- [`docs/workflows/RMSD_WORKFLOW.md`](docs/workflows/RMSD_WORKFLOW.md): Experimental-comparison RMSD pipeline.
- [`docs/workflows/A3M_PROVENANCE.md`](docs/workflows/A3M_PROVENANCE.md): Provenance of the 50%-masked A3M alignments distributed under `msas/` on Hugging Face.
- [`docs/workflows/MOLPROBITY_ANALYSIS.md`](docs/workflows/MOLPROBITY_ANALYSIS.md): Local `phenix.clashscore` MolProbity audit workflow.

## Funding

Supported by the National Institutes of Health (NIH) grant **R01HL174001** (Yarov-Yarovoy Laboratory, Department of Physiology and Membrane Biology, University of California, Davis).
