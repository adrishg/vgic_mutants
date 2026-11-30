# Targeted MSA Masking Reshapes Structural Sampling in Mutant Voltage-Gated Ion Channels

Analysis, quality-control, relaxation, and publication-figure repository for the manuscript **“Targeted MSA Masking Reshapes Structural Sampling in Mutant Voltage-Gated Ion Channels.”**

- **Ensembles, input MSAs & derived tables (Hugging Face):** [`adrishgz/vgic-mutant-structural-ensembles`](https://huggingface.co/datasets/adrishgz/vgic-mutant-structural-ensembles) *(20 relaxed PDB `.zip` archives, 18 gzipped vanilla/50%-masked MSAs under `msas/`, and 193 relaxed derived tables)*
- **Companion masking & ColabFold generation workflow:** [`adrishg/targetedMasking`](https://github.com/adrishg/targetedMasking) *(generates the 50%-masked A3M alignments and AlphaFold2 ensembles analyzed here)*
- **Complete manuscript figure & notebook map:** [`docs/FIGURE_INDEX.md`](docs/FIGURE_INDEX.md)

<p align="center">
  <img src="docs/assets/Figure_1.png" alt="Overview and conceptual rationale of targeted MSA masking for structural ensemble sampling (Figure 1)" width="100%">
</p>

*Figure 1. Overview and conceptual rationale of targeted 50% MSA masking for AlphaFold2 structural ensemble sampling, recycle-convergence and quality filtering, and downstream mechanistic hypothesis generation.*

---

## Repository scope

This repository contains **code and pre-executed analysis notebooks only** — no raw PDB ensembles, large derived CSV/NPY tables, or standalone high-resolution image archives are tracked in Git. All 50 notebooks are committed **executed** with compressed inline figures (≤1.8 MB per notebook) so you can inspect every plot and statistical summary directly on GitHub, or re-run any notebook locally against the companion Hugging Face dataset.

### Dataset default: 50% ColabFold Amber-relaxed (`r10`) ensembles

- **Primary dataset (`VGIC_PROTOCOL_SET=relaxed_50pct`, default):** All 18 production cohorts (**6 CaV1.2, 6 Kv2.1, 6 NaV1.5; 9,000 terminal `r10` models**) relaxed with ColabFold Amber (`openmm`, restrained heavy atoms), plus the **1,000-model CaV1.2 G406R `sc_free_gb`** side-chain-free sensitivity cohort.
  - Global MolProbity clashscores drop **88–97%** across all 18 cohorts (from `27.9–47.8` unrelaxed to `1.40–3.71` post-relaxation) while every functional conformational phenotype is preserved (`Cα` displacement `0.11–0.26 Å`).
- **Multi-recycle convergence subset (`VGIC_PROTOCOL_SET=unrelaxed`):** Two top-level notebooks — [`RecycleRetention_AllProtocols.ipynb`](RecycleRetention_AllProtocols.ipynb) and [`SamplingDepth_AllOK3_vs_First100.ipynb`](SamplingDepth_AllOK3_vs_First100.ipynb) — evaluate multi-recycle convergence (`r0–r10`) and trajectory-depth stability across the full unrelaxed trajectories.

---

## Quick start: walking through the analysis

### 1. Read directly on GitHub
Open any notebook below to view all tables, statistics, and plots immediately without installing anything.

### 2. Re-run locally
```bash
git clone git@github.com:adrishg/vgic_mutants.git
cd vgic_mutants
pip install -r requirements.txt   # numpy, pandas, scipy, matplotlib, seaborn, statsmodels, biopython, huggingface_hub, pytest
```

`shared/data_access.py` automatically fetches required derived tables on demand from [`adrishgz/vgic-mutant-structural-ensembles`](https://huggingface.co/datasets/adrishgz/vgic-mutant-structural-ensembles) into `~/.cache/vgic-mutants/`. If you have a local mirror, point `VGIC_DATA_ROOT` to it:

```bash
export VGIC_DATA_ROOT=/path/to/vgic_data_root_50pct_relaxed
export VGIC_OFFLINE=1   # optional: forbid network fetches
jupyter lab
```

Run the test suite to verify the environment:
```bash
pytest
```

---

## Step-by-step analysis walkthrough

| Step | Question / Manuscript section | Primary notebooks & scripts |
|---|---|---|
| **1. Evolutionary anatomy** | How does targeted 50% column masking reshape MSA entropy and residue coevolution? | [`analysis/msa_evolutionary_anatomy/MSA_evolutionary_signal_and_masking_response.ipynb`](analysis/msa_evolutionary_anatomy/MSA_evolutionary_signal_and_masking_response.ipynb) |
| **2. Multi-recycle QC & sampling depth** | Which trajectories converge (`≤3 Å` successive stable-core RMSD) and stabilize by `r10`? *(unrelaxed `r0–r10`)* | [`RecycleRetention_AllProtocols.ipynb`](RecycleRetention_AllProtocols.ipynb), [`SamplingDepth_AllOK3_vs_First100.ipynb`](SamplingDepth_AllOK3_vs_First100.ipynb) |
| **3. Cross-channel WT landscape** | Does 50% masking expand local dynamics (RMSF, pore/VSD/gate distances) without unfolding the channel? *(Figs. 1–3)* | [`paperFigures/CrossChannel_WT_RMSF.ipynb`](paperFigures/CrossChannel_WT_RMSF.ipynb), [`paperFigures/Figure2B_CrossChannel_DistanceSampling.ipynb`](paperFigures/Figure2B_CrossChannel_DistanceSampling.ipynb) |
| **4. Kv2.1 L403A & F412L** | Does masking unlock the 8SDA-like pore–VSD coupling shift (`E423–N179`) and hydrophobic-nexus geometry under 4-step structural/topology QC? *(Figs. 4–5)* | [`paperFigures/Kv21_50pct_S6_shift_comparison.ipynb`](paperFigures/Kv21_50pct_S6_shift_comparison.ipynb), [`kv21/Kv21_distanceDistribution_vsExperimental.ipynb`](kv21/Kv21_distanceDistribution_vsExperimental.ipynb), [`kv21/Kv21_L403A_conformational_validation.ipynb`](kv21/Kv21_L403A_conformational_validation.ipynb), [`kv21/Kv21_F412L_mutationSite_analysis.ipynb`](kv21/Kv21_F412L_mutationSite_analysis.ipynb) |
| **5. NaV1.5 WT & IFM→QQQ** | Does mask design (Standard v1 vs. Restricted v2) control IFM-latch disengagement (`F/Q1170–N1343/N1449`) and pore geometry? *(Fig. 6)* | [`nav15/Nav15_IFM_latching_analysis.ipynb`](nav15/Nav15_IFM_latching_analysis.ipynb), [`paperFigures/Nav15_figure5_pore_panels.ipynb`](paperFigures/Nav15_figure5_pore_panels.ipynb), [`nav15/Nav15_pore_shape_analysis.ipynb`](nav15/Nav15_pore_shape_analysis.ipynb), [`nav15/Nav15_QQQ_mutationSite_analysis.ipynb`](nav15/Nav15_QQQ_mutationSite_analysis.ipynb) |
| **6. CaV1.2 Timothy Syndrome (G402S, G406R)** | Does masking expose DI-S6/DIV-S6 register shifts, IS6 coupling, and steric accommodation at R406 (Amber vs. `sc_free_gb`)? *(Fig. 7)* | [`paperFigures/CaV12_50pct_mutant_comparison.ipynb`](paperFigures/CaV12_50pct_mutant_comparison.ipynb), [`cav12/Cav12_G402S_mutationSite_analysis.ipynb`](cav12/Cav12_G402S_mutationSite_analysis.ipynb), [`cav12/Cav12_G406R_mutationSite_analysis.ipynb`](cav12/Cav12_G406R_mutationSite_analysis.ipynb), [`cav12/Cav12_G406R_relaxation_analysis.ipynb`](cav12/Cav12_G406R_relaxation_analysis.ipynb), [`cav12/Cav12_Timothy_S6_register_analysis.ipynb`](cav12/Cav12_Timothy_S6_register_analysis.ipynb) |
| **7. Post-relaxation & MolProbity validation** | Do steric clashes clear (`−88%` to `−97%`) while all mechanistic signals survive across all 18 cohorts? *(Fig. S7, Table S5C)* | [`paperFigures/AllChannels_PostRelaxation_Validation.ipynb`](paperFigures/AllChannels_PostRelaxation_Validation.ipynb), [`cav12/Cav12_MolProbity_clashscore_analysis.ipynb`](cav12/Cav12_MolProbity_clashscore_analysis.ipynb), [`kv21/Kv21_MolProbity_clashscore_analysis.ipynb`](kv21/Kv21_MolProbity_clashscore_analysis.ipynb), [`nav15/Nav15_MolProbity_clashscore_analysis.ipynb`](nav15/Nav15_MolProbity_clashscore_analysis.ipynb) |
| **8. Cross-channel reproducible statistics** | Seed-clustered inference, paired/unpaired bootstraps, and AF2 model-stratified sensitivity checks. | [`analysis/statistics_revision/All_channels_reproducible_statistics.ipynb`](analysis/statistics_revision/All_channels_reproducible_statistics.ipynb), [`analysis/statistics_revision/Kv21_sampling_breadth_statistics.ipynb`](analysis/statistics_revision/Kv21_sampling_breadth_statistics.ipynb), [`notebooks/statistics/01_distance_distribution_statistics.ipynb`](notebooks/statistics/01_distance_distribution_statistics.ipynb) |

---

## Channels, constructs, and experimental references

| Channel | Constructs (500 `r10` models/cohort) | Active 50% Mask Protocol(s) | Experimental References |
|---|---|---|---|
| **CaV1.2** | WT, G402S, G406R *(6 cohorts; 3,000 models + 1,000 G406R `sc_free_gb`)* | `vanilla`, `masked_v3_50pct` | 8FD7, 8HLP, 8WE6 |
| **Kv2.1** | WT, L403A, F412L *(6 cohorts; 3,000 models; Step-4 QC: WT 487/145, L403A 480/389, F412L 477/251)* | `vanilla`, `masked_common99_50pct` | 8SD3 (WT), 8SDA (L403A); 9O10–9O13 |
| **NaV1.5** | WT, IFM→QQQ *(6 cohorts; 3,000 models; QC: WT 499/500/500, QQQ 472/499/500)* | `vanilla`, `masked_v1_50pct` (Standard), `masked_v2_50pct` (Restricted) | 6UZ3, 7DTC, 7FBS, 8T6L, 8VYJ, 8VYK |

---

## Repository structure

```text
.
├── README.md
├── RecycleRetention_AllProtocols.ipynb          # Multi-recycle (r0–r10) convergence retention
├── SamplingDepth_AllOK3_vs_First100.ipynb       # Sampling-depth sensitivity (r0–r10)
├── paperFigures/                                # Publication figure notebooks & builders (Figs. 1–7, S1–S7)
│   ├── Supplementary_Figures_S1_to_S7.ipynb     # Pre-executed gallery & runner for Figs. S1–S7
│   ├── AllChannels_PostRelaxation_Validation.ipynb
│   ├── CrossChannel_WT_RMSF.ipynb
│   ├── Figure2B_CrossChannel_DistanceSampling.ipynb
│   ├── Kv21_50pct_S6_shift_comparison.ipynb
│   ├── Nav15_figure5_pore_panels.ipynb
│   ├── CaV12_50pct_mutant_comparison.ipynb
│   └── build_supp_fig_s1..s7_*.py
├── cav12/                                       # CaV1.2 notebooks (distances, RMSD, RMSF, MolProbity, G406R relax) + experimental PDBs
├── kv21/                                        # Kv2.1 notebooks (distances, RMSD, RMSF, MolProbity, conformational validation) + PDBs
├── nav15/                                       # NaV1.5 notebooks (distances, RMSD, RMSF, MolProbity, IFM latching, pore shape) + PDBs
├── analysis/
│   ├── active_masked_cohorts.tsv                # Canonical 50% cohort manifest (Cav1.2, Kv2.1, Nav1.5)
│   ├── kv21_active_masked_cohort.tsv            # Canonical Kv2.1 99-position mask manifest
│   ├── msa_evolutionary_anatomy/                # MSA entropy/coevolution notebook & scripts
│   ├── post_relaxation/                         # 18-cohort post-relaxation audit & Tier-1 validation scripts
│   ├── statistics_revision/                     # Seed-clustered statistics notebooks & scripts
│   └── filter_chain/                            # Topology-filter chain validation
├── scripts/
│   ├── relaxation/                              # ColabFold Amber & OpenMM relaxation runners (all 3 channels)
│   ├── filtering/                               # 3 Å convergence + Kv2.1 structural/interface/topology QC scripts
│   ├── cav12_distance_generation/               # Distance table builders
│   ├── kv21_distance_generation/
│   ├── nav15_distance_generation/
│   ├── ensemble_rmsf_analysis/                  # Per-residue RMSF & coordinate alignment pipelines
│   └── upload_relaxed_50pct_to_hf.py            # Dry-run/upload staging script for Hugging Face relaxed_50pct release
├── shared/                                      # Core Python library (data_access, dataset_selection, plotting, stats, molprobity)
├── filter_stats/                                # Topology screen & LMM statistics module (PR #1)
├── docs/                                        # Figure index, workflow docs, known issues, HF release manifest
└── tests/                                       # Unit & regression test suite (`pytest`)
```

---

## Residue numbering conventions

All manuscript figures and visible plot labels use **experimental structure numbering**:

- **Kv2.1 (rat):** AlphaFold2 construct/CSV columns are offset by `+2` residues relative to experimental cryo-EM structures 8SD3/8SDA (e.g., CSV `G377` = paper `G375`, `L405A` = `L403A`, `F414L` = `F412L`, `E425–N181` = `E423–N179`). `shared/plotting.py` and `shared/kv21_experimental.py` handle this mapping automatically.
- **CaV1.2 & NaV1.5:** Model construct numbering is explicitly mapped to experimental reference numbering in `shared/experimental_overlays.py` and `shared/nav15_latching.py` (e.g., NaV1.5 IFM motif construct `I1169/F1170/M1171` ↔ canonical `I1485/F1486/M1487`).

## Documentation

- [`docs/FIGURE_INDEX.md`](docs/FIGURE_INDEX.md) — Exact mapping from manuscript Figures 1–7, Supplementary Figures S1–S7, and Tables S0–S6 to notebooks and scripts.
- [`docs/dataset_state/RELAXED_50PCT_HF_MANIFEST.md`](docs/dataset_state/RELAXED_50PCT_HF_MANIFEST.md) — File manifest for the Hugging Face `relaxed_50pct` release (193 derived tables, 20 relaxed PDB `.zip` archives, and 18 gzipped cohort MSAs).
- [`docs/workflows/RMSD_WORKFLOW.md`](docs/workflows/RMSD_WORKFLOW.md) — Experimental-comparison RMSD pipeline.
- [`docs/workflows/A3M_PROVENANCE.md`](docs/workflows/A3M_PROVENANCE.md) — Production 50% masked A3M provenance.
- [`docs/workflows/MOLPROBITY_ANALYSIS.md`](docs/workflows/MOLPROBITY_ANALYSIS.md) — Local `phenix.clashscore` MolProbity audit workflow.
- [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) — Documented methodological caveats and analysis boundaries.
