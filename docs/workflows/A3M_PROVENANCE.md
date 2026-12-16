# A3M provenance

All 18 production vanilla and 50%-masked `.a3m.gz` alignments (6 K<sub>V</sub>2.1, 6 Na<sub>V</sub>1.5, and 6 Ca<sub>V</sub>1.2 cohorts) are publicly distributed under `msas/` in the companion Hugging Face dataset [`adrishgz/vgic-mutant-structural-ensembles`](https://huggingface.co/datasets/adrishgz/vgic-mutant-structural-ensembles) together with `msas/MANIFEST.csv` (recording sequence counts, query lengths, masked-column totals, and raw/gzipped SHA-256 checksums).

Mask definitions and numbering conventions are recorded in [`docs/MASK_REGISTRY.tsv`](../MASK_REGISTRY.tsv) and [`scripts/ensemble_rmsf_analysis/config/authoritative_mask_definitions.yaml`](../../scripts/ensemble_rmsf_analysis/config/authoritative_mask_definitions.yaml) in 1-based raw AlphaFold query/model numbering. To programmatically verify extracted masked column sets against the published A3M alignments:

```bash
python -m scripts.ensemble_rmsf_analysis.extract_masks \
  --a3m-root /path/to/msas
```
