# Nav1.5 filter-chain results: which predictions passed, and why the others did not

Three CSVs, one per model set. They are **not versioned in this repository** - its `.gitignore`
keeps data out by policy - so the authoritative copies are
`${VGIC_CLUSTER_ROOT}/analysis/filter_chain/nav15_*_filter_verdicts.csv` on Hive,
and the ones beside this file are a working copy.

Three CSVs, one per model set:

| file | protocol | conditions | predictions |
|------|----------|------------|-------------|
| `nav15_vanilla_filter_verdicts.csv` | unmasked control | WT, QQQ | 500 each |
| `nav15_masked_v1_filter_verdicts.csv` | 50% MSA masking, design v1 | WT, QQQ | 500 each |
| `nav15_masked_v2_filter_verdicts.csv` | 50% MSA masking, design v2 | WT, QQQ | 500 each |

QQQ is the inactivation-removed mutant: the IFM motif replaced by three glutamines.

One row per **prediction** — one (model, seed) ColabFold trajectory, its eleven recycles taken
together. Every check but the last judges the trajectory as a whole, so one bad recycle removes the
whole trajectory, including the recycles that look fine.

A note on numbering before anything else: **these models are rat Nav1.5 (UniProt P15389), not
human.** The model's own numbering maps onto P15389 in three blocks — +0 through model residue 461,
+197 from 462 to 871, +318 from 872 to 1572 — with no mismatches. Everything in these CSVs is in
the **model's own numbering**; nothing here has been converted.

## The checks, in the order they run

| # | Check | What it tests | Cutoff |
|---|-------|---------------|--------|
| 1 | **convergence** (all-OK-3) | From which recycle on does every successive-recycle transition, **including the one arriving at that recycle**, stay under 3 Å at ≥0.9 aligned coverage? That recycle is the trajectory's *representative*; it and everything after it are *retained*. A trajectory with no such recycle is removed. Recycle 0 has no arriving transition, so it is never a representative. | 3 Å |
| 2 | **selectivity-filter ring** | Do the four filter residues (Nav1.5 DEKA: D373, E704, K1103, A1395) stay close together in every retained recycle? Measured as the six pairwise distances. | 20 Å |
| 3 | **pore–VSD interface** | Does the lower S6 stay against its own S4–S5 linker in every retained recycle? Closest Cα–Cα approach per repeat. Calibrated on fourteen experimental structures, where this contact runs 4.8–9.2 Å and the subunit's own linker is always the nearest one. A model whose S6 has let go of that linker has come apart at the one place the pore is held. | 12 Å |
| 4 | **topology screen** | Three reference-free checks on the representative model: `wiring` (the helices connect in the right order), `box_corners` (the four repeats sit at the corners of a sensible box), `s6_on_own_s5` (each S6 packs against its own S5). | pass/fail |

Order matters in one direction only. Convergence must run first, because every later check is
defined on the recycles it retains, and because convergence itself is defined on a *contiguous*
recycle series — a check that deleted recycles out of the middle would silently redefine it. The
topology screen must run last, because it is the only per-model check: run earlier it would delete
exactly the bad recycles that checks 2 and 3 exist to catch, and those checks would then find
almost nothing. Checks 2 and 3 are absolute thresholds, so their order relative to each other
changes no result.

The dataset configs carry a fourth `[screen]` key, `domain_swapped = true`, which is a declaration about the channel rather than a check of its own: it tells `wiring` which pore domain each voltage sensor is supposed to contact (for Nav1.5, the next one clockwise seen from outside). There is no `domain_swapped` verdict column, and no model can fail it on its own — a model that contradicts it fails `wiring`. The configs also set `own_place = false` and
`filter_quarter = false`: those two compare against a reference structure, and the chain we
settled on judges topology reference-free.

Recycle 0 is judged like any other. The convergence step often picks it as the representative, and
a screen that skipped it would let exactly those models through unchecked.

## The columns

| column | meaning |
|--------|---------|
| `dataset`, `condition`, `channel` | which model set, which condition (WT / QQQ), which channel |
| `prediction` | the trajectory, named by the file without its `.rN` suffix |
| `model`, `seed` | AlphaFold network (1–5) and random seed |
| `recycles_in_distance_table` | recycles measured for this prediction |
| `recycles_retained_after_convergence` | recycles from the representative onward; 0 if it never converged |
| `representative_model_file`, `representative_recycle` | the single model checks 4 judges and the analysis reports |
| `convergence_result` | `pass` / `fail` |
| `selectivity_filter_ring_max_A`, `..._cutoff_A`, `..._result` | widest of the six DEKA distances over the retained recycles, the cutoff, and the verdict |
| `pore_vsd_s6_linker_max_A`, `..._cutoff_A`, `..._result` | widest S6-to-own-linker approach over the retained recycles, the cutoff, and the verdict |
| `pore_vsd_published_max_A`, `..._cutoff_A`, `..._result` | a second, Kv2.1-only form of check 3. **Always `not_applicable` for Nav1.5**: the pairing it measures is a contact in a domain-swapped homotetramer and nowhere else. |
| `topology_wiring_result`, `topology_box_corners_result`, `topology_s6_on_own_s5_result`, `topology_result` | the three reference-free checks on the representative, and their conjunction |
| `status` | `passed` or `removed` |
| `removed_by` | the first check that removed it, empty when it passed |
| `removed_because` | one sentence saying what that means |

`not_applicable` means the check did not run — because the channel has no such cutoff, or because
the prediction had already been removed before a measurement could be made. It never means "passed".

Every `*_result` column reports what was measured, independently of whether the prediction had
already been removed earlier. `removed_by` is the one column that says which check actually took
it: the first one it failed, in the order above.

## What this run found (2026-11-23)

| model set | condition | predictions | passed | removed | by what |
|---|---|---|---|---|---|
| vanilla | WT | 500 | 500 | 0 | — |
| vanilla | QQQ | 500 | 492 | 8 | topology (`box_corners`) |
| masked v1 | WT | 500 | 500 | 0 | — |
| masked v1 | QQQ | 500 | 500 | 0 | — |
| masked v2 | WT | 500 | 500 | 0 | — |
| masked v2 | QQQ | 500 | 500 | 0 | — |

Eight removals in 3,000 predictions, all in the vanilla arm. Nothing was removed by convergence, by
the selectivity-filter ring or by the pore–VSD interface. Read that as the chain having no
discrimination on these ensembles rather than as a certificate: the ring has never fired anywhere
(median widest DEKA distance 11.68 Å, maximum 12.08 Å, against 20 Å), and the widest
S6-to-own-linker approach across all six cohorts stays inside the range of the experimental
structures the cutoff was calibrated on (median 6.64 Å, maximum 7.43 Å, against a 12 Å cutoff and a
9.2 Å widest experimental contact).

**Treat the eight topology removals as weak.** All eight failed `box_corners` alone, with `wiring`
and `s6_on_own_s5` passing, and `box_corners` is the check that transfers least well to a
pseudo-tetramer: its 45–135° window was set on homotetramers, and on experimental Nav1.5 structures
it reads roughly 70/75/90/125° and already fails 2 of 19. A lone `box_corners` failure is close to
that calibration edge. All eight are QQQ; none is WT.

**Every representative is recycle 1, bar four at recycle 2** — 1000/1000 vanilla at r1, 997/1000
masked v1 at r1 and 3 at r2, 999/1000 masked v2 at r1 and 1 at r2. This replaces the earlier figure
of "nearly every representative is recycle 0" (1000/1000 vanilla, 997/1000 masked v1, 999/1000
masked v2), which came from reading the convergence manifest's own `earliest_converged_selected`
column. That column was written at 5 Å with the representative's own arriving transition exempt, so
recycle 0 could represent a trajectory the next pass abandons by 13 Å. Since 2026-11-24 the chain
recomputes the documented all-OK-3 selection instead, and recycle 0 can no longer be a
representative. Judging recycle 0 in the screen (the earlier `[screen] first_recycle` fix) remains
necessary for the other channels and is what made the problem visible here.

## What to expect in these numbers

The chain has little to do on Nav1.5. The DEKA ring has never rejected a single trajectory in any
cohort of any channel — it is a tripwire that has not fired, and should be read as one, not as a
filter that cleaned anything. The pore–VSD measure sits inside the experimental envelope across the
whole set. Say what the filters did not reject as plainly as what they did; a check that removes
nothing on this data is a check with no discrimination here, not evidence of a clean ensemble.

## What changed since the set sent in November

`WHAT_CHANGED_SINCE_NOVEMBER.md` beside this file, with per-model tables
(`nav15_masked_v1_old_vs_new.csv`, `nav15_masked_v2_old_vs_new.csv`,
`nav15_old_vs_new_summary.csv`). In one line: of the four masked cohorts sent in November, three are
identical model for model and the fourth lost exactly one model. That comparison was made before
the 2026-11-24 convergence fix: the model files are unchanged, but every representative has since
moved one recycle later, and the masked arm now loses nothing at all. The vanilla arm was never
sent.

## The folder to hand to the collaborator

`python scripts/filtering/build_nav15_collaborator_folder.py` splits the three CSVs into six -
one per protocol and condition, named `nav15_<protocol>_<condition>_filter_verdicts_<date>.csv` -
and copies `COLLABORATOR_README.md` in beside them as that folder's `README.md`. It builds
`nav15_filter_verdicts_for_collaborator_2026-11-24/` beside this file. The CSVs in it are not
versioned either; rebuild the folder rather than expecting it from a clean checkout.

`COLLABORATOR_README.md` is written for someone who knows the models and not our chain. It is
versioned; the built folder's `README.md` is a copy of it.

The collaborator copies drop `pore_vsd_published_max_A`, `..._cutoff_A` and `..._result`. That
check is Kv2.1-only by declaration (`interface_qc = False` for Nav1.5 in `filter_stats/channels.py`)
and the 24 distance columns it reads name Kv2.1 residues on four chains: the Kv2.1 distance tables
carry 48 columns matching them, the Nav1.5 tables carry none. So the two measurements are empty and
the verdict reads `not_applicable` in all 3,000 rows by construction - it is not a check that ran
and produced nothing. The chain's own CSVs keep the columns, since the same schema serves the Kv2.1
cohorts where the check does fire. The builder fails loudly if any other column is empty throughout.

Columns that are constant are kept on purpose. A verdict column reading `pass` in every row is the
outcome of a check that ran, and the `*_cutoff_A` columns record on each row which threshold was
applied to it.

## Where the models themselves are

See `MODEL_BUNDLES.md` beside this file.
