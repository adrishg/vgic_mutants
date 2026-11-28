#!/usr/bin/env python3
"""Stage and upload the 50% ColabFold Amber relaxed (r10) derived tables to Hugging Face.

Publishes the 18-cohort post-relaxation suite (9,000 r10 models across Cav1.2, Kv2.1,
and Nav1.5) under ``data/<Channel>/relaxed_50pct/<bucket>/...`` and
``data/molprobity/relaxed_50pct/...`` in ``adrishgz/vgic-mutant-structural-ensembles``,
matching ``shared.data_access.hf_fetch_candidates()``.

Defaults to ``--dry-run``. Pass ``--upload`` once authenticated via ``huggingface-cli login``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

HF_REPO = "adrishgz/vgic-mutant-structural-ensembles"

CHANNEL_MAP = {
    "cav12": "Cav1.2",
    "kv21": "Kv2.1",
    "nav15": "Nav1.5",
}

BUCKET_MAP = {
    "dataDistances": "distances",
    "dataRMSD": "rmsd",
    "dataRMSF": "rmsf",
    "dataExtra": "extra",
}


def collect_uploads(root: Path) -> list[tuple[Path, str]]:
    """Return ``(local_path, hf_rel_path)`` pairs for all real relaxed files."""
    items: list[tuple[Path, str]] = []
    for ch_dir, hf_channel in CHANNEL_MAP.items():
        for local_bucket, hf_bucket in BUCKET_MAP.items():
            base = root / ch_dir / local_bucket
            if not base.is_dir():
                continue
            for p in sorted(base.rglob("*")):
                if p.is_file() and not p.is_symlink():
                    rel = p.relative_to(base).as_posix()
                    hf_rel = f"data/{hf_channel}/relaxed_50pct/{hf_bucket}/{rel}"
                    items.append((p, hf_rel))
    mp_dir = root / "molprobity"
    if mp_dir.is_dir():
        for p in sorted(mp_dir.glob("*.csv")):
            if p.is_file() and not p.is_symlink():
                items.append((p, f"data/molprobity/relaxed_50pct/{p.name}"))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("VGIC_RELAXED_DATA_ROOT", os.environ.get("VGIC_DATA_ROOT", "."))),
        help="Path to local vgic_data_root_50pct_relaxed directory.",
    )
    parser.add_argument(
        "--repo-id",
        default=HF_REPO,
        help=f"Target Hugging Face dataset repository (default: {HF_REPO}).",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Actually upload to Hugging Face (without this flag, performs a dry run).",
    )
    parser.add_argument(
        "--commit-message",
        default="Add 50% ColabFold Amber relaxed (r10) derived tables for all 18 cohorts",
        help="Hugging Face commit message.",
    )
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Data root does not exist: {root}")

    uploads = collect_uploads(root)
    if not uploads:
        raise SystemExit(f"No real relaxed files found under {root}")

    total_bytes = sum(p.stat().st_size for p, _ in uploads)
    by_prefix: dict[str, list[int]] = {}
    for p, hf_rel in uploads:
        parts = hf_rel.split("/")
        key = "/".join(parts[:4])
        by_prefix.setdefault(key, []).append(p.stat().st_size)

    print(f"Target HF dataset : {args.repo_id}")
    print(f"Local relaxed root: {root}")
    print(f"Total files       : {len(uploads)} ({total_bytes / 1e6:.1f} MB)")
    for prefix, sizes in sorted(by_prefix.items()):
        print(f"  {prefix:<42s}  {len(sizes):4d} files  ({sum(sizes)/1e6:7.1f} MB)")

    if not args.upload:
        print("\n[DRY RUN] No files uploaded. Re-run with --upload to publish.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    with tempfile.TemporaryDirectory(prefix="vgic_hf_stage_", dir=str(root.parent)) as tmp:
        stage = Path(tmp)
        for src, hf_rel in uploads:
            dst = stage / hf_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        print(f"\nUploading {len(uploads)} files ({total_bytes / 1e6:.1f} MB) to {args.repo_id}...")
        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="dataset",
            folder_path=str(stage),
            commit_message=args.commit_message,
        )
    print("Upload complete.")


if __name__ == "__main__":
    main()
