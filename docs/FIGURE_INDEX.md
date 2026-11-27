# Manuscript Figure, Table, and Notebook Index

This index maps every figure and table in the manuscript (**50% ColabFold Amber-relaxed `r10` release**) to the exact pre-executed notebook(s) and reproducible script(s) in this repository.

> **Where are the high-resolution standalone `.png`/`.pdf`/`.svg` files?**
> Standalone rendered figures are intentionally kept out of Git (`.gitignore`) to keep the repository lightweight. Every notebook below contains crisp, compressed embedded outputs viewable directly on GitHub and regenerates full-resolution figures locally when re-executed.

---

## Main Figures (Figures 1–7)

| Manuscript Figure | Description | Primary Notebook(s) & Scripts |
|---|---|---|
| **Figure 1** | Targeted 50% MSA masking workflow & evolutionary signal anatomy | [`analysis/msa_evolutionary_anatomy/MSA_evolutionary_signal_and_masking_response.ipynb`](../analysis/msa_evolutionary_anatomy/MSA_evolutionary_signal_and_masking_response.ipynb) |
| **Figure 2** | Cross-channel WT conformational sampling (RMSF localization & key pore/VSD/gate distances) | [`paperFigures/CrossChannel_WT_RMSF.ipynb`](../paperFigures/CrossChannel_WT_RMSF.ipynb), [`paperFigures/Figure2B_CrossChannel_DistanceSampling.ipynb`](../paperFigures/Figure2B_CrossChannel_DistanceSampling.ipynb), [`cav12/Cav12_ensemble_RMSF.ipynb`](../cav12/Cav12_ensemble_RMSF.ipynb), [`kv21/Kv21_ensemble_RMSF.ipynb`](../kv21/Kv21_ensemble_RMSF.ipynb), [`nav15/Nav15_ensemble_RMSF.ipynb`](../nav15/Nav15_ensemble_RMSF.ipynb) |
| **Figure 3** | Cross-channel experimental RMSD fidelity & structural preservation | [`cav12/Cav12_WT_experimental_RMSD.ipynb`](../cav12/Cav12_WT_experimental_RMSD.ipynb), [`kv21/Kv21_WT_experimental_RMSD.ipynb`](../kv21/Kv21_WT_experimental_RMSD.ipynb), [`nav15/Nav15_WT_experimental_RMSD.ipynb`](../nav15/Nav15_WT_experimental_RMSD.ipynb) |
| **Figure 4** | Kv2.1 L403A four-condition pore–VSD coupling (`E423–N179`) & S6 shift validation vs. 8SD3/8SDA | [`paperFigures/Kv21_50pct_S6_shift_comparison.ipynb`](../paperFigures/Kv21_50pct_S6_shift_comparison.ipynb), [`kv21/Kv21_L403A_conformational_validation.ipynb`](../kv21/Kv21_L403A_conformational_validation.ipynb), [`kv21/Kv21_L403A_mutationSite_analysis.ipynb`](../kv21/Kv21_L403A_mutationSite_analysis.ipynb), [`analysis/statistics_revision/scripts/run_kv21_landmark_direction.py`](../analysis/statistics_revision/scripts/run_kv21_landmark_direction.py) |
| **Figure 5** | Kv2.1 F412L hydrophobic coupling nexus, bimodal elongation (`44.6% ≥13.36 Å` / `34.7% ≥14.17 Å`), and experimental RMSD comparison | [`kv21/Kv21_F412L_mutationSite_analysis.ipynb`](../kv21/Kv21_F412L_mutationSite_analysis.ipynb), [`kv21/Kv21_WT_mutants_RMSD_comparison.ipynb`](../kv21/Kv21_WT_mutants_RMSD_comparison.ipynb), [`paperFigures/Supplementary_Figure_S10_Kv21_F412L_Masked_WT_vs_Mutant.ipynb`](../paperFigures/Supplementary_Figure_S10_Kv21_F412L_Masked_WT_vs_Mutant.ipynb), [`analysis/post_relaxation/run_kv21_f412l_clash_and_12features.py`](../analysis/post_relaxation/run_kv21_f412l_clash_and_12features.py) |
| **Figure 6** | NaV1.5 WT & IFM→QQQ mask-design control (Standard v1 vs. Restricted v2), IFM-latching (`F/Q1170–N1343/N1449`), and pore geometry | [`nav15/Nav15_IFM_latching_analysis.ipynb`](../nav15/Nav15_IFM_latching_analysis.ipynb), [`paperFigures/Nav15_figure5_pore_panels.ipynb`](../paperFigures/Nav15_figure5_pore_panels.ipynb), [`paperFigures/build_nav15_fig6_bd_panels.py`](../paperFigures/build_nav15_fig6_bd_panels.py), [`nav15/Nav15_pore_shape_analysis.ipynb`](../nav15/Nav15_pore_shape_analysis.ipynb), [`nav15/Nav15_main_and_supplemental_figures.ipynb`](../nav15/Nav15_main_and_supplemental_figures.ipynb) |
| **Figure 7** | CaV1.2 Timothy Syndrome (G402S & G406R) matched-coordinate screens, IS6 coupling, DI–DIV register shifts, and R406 relaxation validation | [`paperFigures/CaV12_50pct_mutant_comparison.ipynb`](../paperFigures/CaV12_50pct_mutant_comparison.ipynb), [`paperFigures/build_cav12_fig7_cd_panels.py`](../paperFigures/build_cav12_fig7_cd_panels.py), [`cav12/Cav12_G402S_mutationSite_analysis.ipynb`](../cav12/Cav12_G402S_mutationSite_analysis.ipynb), [`cav12/Cav12_G406R_mutationSite_analysis.ipynb`](../cav12/Cav12_G406R_mutationSite_analysis.ipynb), [`cav12/Cav12_G406R_relaxation_analysis.ipynb`](../cav12/Cav12_G406R_relaxation_analysis.ipynb), [`cav12/Cav12_Timothy_IS6_coupling_analysis.ipynb`](../cav12/Cav12_Timothy_IS6_coupling_analysis.ipynb), [`cav12/Cav12_Timothy_S6_register_analysis.ipynb`](../cav12/Cav12_Timothy_S6_register_analysis.ipynb) |

---

## Supplementary Figures (Figures S1–S8)

| Supplementary Figure | Description | Primary Notebook(s) & Scripts |
|---|---|---|
| **Fig. S1** | Multi-recycle convergence (`r0–r10`) & sampling-depth stability (`First 100` vs. full QC) *(unrelaxed `r0–r10`)* | [`RecycleRetention_AllProtocols.ipynb`](../RecycleRetention_AllProtocols.ipynb), [`SamplingDepth_AllOK3_vs_First100.ipynb`](../SamplingDepth_AllOK3_vs_First100.ipynb), [`paperFigures/Figure2B_First100_CrossChannel_DistanceSampling.ipynb`](../paperFigures/Figure2B_First100_CrossChannel_DistanceSampling.ipynb), [`paperFigures/Supplementary_Figure_S8_First100_Sampling.ipynb`](../paperFigures/Supplementary_Figure_S8_First100_Sampling.ipynb) |
| **Fig. S2** | Full experimental distance overlays across all three channels | [`cav12/Cav12_distanceDistribution_vsExperimental.ipynb`](../cav12/Cav12_distanceDistribution_vsExperimental.ipynb), [`kv21/Kv21_distanceDistribution_vsExperimental.ipynb`](../kv21/Kv21_distanceDistribution_vsExperimental.ipynb), [`nav15/Nav15_distanceDistribution_vsExperimental.ipynb`](../nav15/Nav15_distanceDistribution_vsExperimental.ipynb) |
| **Fig. S3** | Per-channel mutant experimental RMSD comparisons | [`cav12/Cav12_G402S_experimental_RMSD.ipynb`](../cav12/Cav12_G402S_experimental_RMSD.ipynb), [`cav12/Cav12_G406R_experimental_RMSD.ipynb`](../cav12/Cav12_G406R_experimental_RMSD.ipynb), [`kv21/Kv21_L403A_experimental_RMSD.ipynb`](../kv21/Kv21_L403A_experimental_RMSD.ipynb), [`kv21/Kv21_F412L_experimental_RMSD.ipynb`](../kv21/Kv21_F412L_experimental_RMSD.ipynb), [`nav15/Nav15_QQQ_experimental_RMSD.ipynb`](../nav15/Nav15_QQQ_experimental_RMSD.ipynb) |
| **Fig. S4** | Kv2.1 L403A experimental signatures, early sampling, and full distance sampling | [`paperFigures/Supplementary_Figure_S7_Kv21_L403A_Experimental_Signatures.ipynb`](../paperFigures/Supplementary_Figure_S7_Kv21_L403A_Experimental_Signatures.ipynb), [`paperFigures/Supplementary_Figure_S9_Kv21_L403A_Masked_WT_vs_Mutant.ipynb`](../paperFigures/Supplementary_Figure_S9_Kv21_L403A_Masked_WT_vs_Mutant.ipynb), [`kv21/Kv21_L403A_early_sampling_analysis.ipynb`](../kv21/Kv21_L403A_early_sampling_analysis.ipynb), [`kv21/Kv21_L403A_all_distance_sampling_analysis.ipynb`](../kv21/Kv21_L403A_all_distance_sampling_analysis.ipynb) |
| **Fig. S5** | NaV1.5 IFM→QQQ mutation-site contact analysis & alternative mask designs | [`nav15/Nav15_QQQ_mutationSite_analysis.ipynb`](../nav15/Nav15_QQQ_mutationSite_analysis.ipynb), [`nav15/Nav15_main_and_supplemental_figures.ipynb`](../nav15/Nav15_main_and_supplemental_figures.ipynb) |
| **Fig. S6** | CaV1.2 WT vanilla vs. 50% masked v3 & R406 coordinate screen | [`cav12/Cav12_WT_vanilla_vs_masked_v3new.ipynb`](../cav12/Cav12_WT_vanilla_vs_masked_v3new.ipynb), [`analysis/statistics_revision/scripts/run_g406r_coordinate_screen.py`](../analysis/statistics_revision/scripts/run_g406r_coordinate_screen.py) |
| **Fig. S7** | Per-channel MolProbity clashscore & sampling diagnostics | [`cav12/Cav12_MolProbity_clashscore_analysis.ipynb`](../cav12/Cav12_MolProbity_clashscore_analysis.ipynb), [`kv21/Kv21_MolProbity_clashscore_analysis.ipynb`](../kv21/Kv21_MolProbity_clashscore_analysis.ipynb), [`nav15/Nav15_MolProbity_clashscore_analysis.ipynb`](../nav15/Nav15_MolProbity_clashscore_analysis.ipynb) |
| **Fig. S8** | **Cross-channel post-relaxation validation across all 18 cohorts (9,000 ColabFold Amber `r10` models)** | [`paperFigures/AllChannels_PostRelaxation_Validation.ipynb`](../paperFigures/AllChannels_PostRelaxation_Validation.ipynb), [`paperFigures/build_supp_fig_s8_post_relaxation.py`](../paperFigures/build_supp_fig_s8_post_relaxation.py) |

---

## Supplementary Tables (Tables S0–S6)

| Table | Description | Reproducible Source |
|---|---|---|
| **Table S0–S2** | Cohort inventory, mask definitions, convergence/QC funnels, and experimental reference metadata | [`analysis/active_masked_cohorts.tsv`](../analysis/active_masked_cohorts.tsv), [`analysis/kv21_active_masked_cohort.tsv`](../analysis/kv21_active_masked_cohort.tsv), [`docs/workflows/A3M_PROVENANCE.md`](workflows/A3M_PROVENANCE.md), [`analysis/post_relaxation/run_kv21_model_stratification_and_qc_funnel.py`](../analysis/post_relaxation/run_kv21_model_stratification_and_qc_funnel.py) |
| **Table S3** | AF2 model-stratified QC survival & split-half / sampling-depth stability | [`analysis/post_relaxation/run_kv21_model_stratification_and_qc_funnel.py`](../analysis/post_relaxation/run_kv21_model_stratification_and_qc_funnel.py), [`analysis/post_relaxation/run_sampling_depth_and_splithalf_check.py`](../analysis/post_relaxation/run_sampling_depth_and_splithalf_check.py) |
| **Table S4–S5** | Cross-channel seed-clustered distance & RMSF statistics | [`analysis/statistics_revision/All_channels_reproducible_statistics.ipynb`](../analysis/statistics_revision/All_channels_reproducible_statistics.ipynb), [`analysis/statistics_revision/Kv21_sampling_breadth_statistics.ipynb`](../analysis/statistics_revision/Kv21_sampling_breadth_statistics.ipynb), [`notebooks/statistics/01_distance_distribution_statistics.ipynb`](../notebooks/statistics/01_distance_distribution_statistics.ipynb) |
| **Table S6** | Complete 18-cohort pre- vs. post-relaxation MolProbity clashscore & functional preservation audit (10,000 unpaired whole-seed bootstraps) | [`paperFigures/AllChannels_PostRelaxation_Validation.ipynb`](../paperFigures/AllChannels_PostRelaxation_Validation.ipynb), [`analysis/post_relaxation/run_post_relaxation_audit.py`](../analysis/post_relaxation/run_post_relaxation_audit.py) |

---

## Palette & visual styling

Shared sequence and protocol colors are defined in [`palette.txt`](../palette.txt) and implemented in [`shared/plotting.py`](../shared/plotting.py).
