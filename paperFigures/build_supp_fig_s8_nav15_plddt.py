#!/usr/bin/env python3
"""Reproduce Supplementary Figure S8 (NaV1.5 per-residue C-alpha pLDDT profiles).

Reads per-residue median C-alpha pLDDT profiles across WT and QQQ NaV1.5
ensembles (vanilla, 50% v1, and 50% v2) from either:
  1. The precomputed per-residue table (`VGIC_NAV15_PLDDT_CSV` or
     `analysis/msa_evolutionary_anatomy/data/per_residue_msa_plddt_rmsf_10pairs.csv.gz`), or
  2. Direct C-alpha B-factor extraction from NaV1.5 PDB archives
     (`--pdb-dir` or `VGIC_NAV15_PDB_DIR`, containing `*.zip` or `*.pdb` cohort dirs).
"""
from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from shared import data_access
from shared.plotting import NAV15_PALETTE

OUT_DIR = Path(os.environ.get("VGIC_SUPP_OUT_DIR", str(REPO / "docs" / "figures" / "supplementary")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "svg.fonttype": "none",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.95,
})


def _extract_ca_bfactors_from_pdb_text(text: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for line in text.splitlines():
        if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
            try:
                resnum = int(line[22:26])
                bfac = float(line[60:66])
                out[resnum] = bfac
            except ValueError:
                continue
    return out


def _compute_plddt_from_pdb_dir(pdb_dir: Path) -> pd.DataFrame:
    """Compute per-residue median C-alpha pLDDT directly from PDB B-factors in ZIPs."""
    cohort_patterns = [
        ("WT", "vanilla", "*wt*vanilla*.zip"),
        ("WT", "v1_50pct", "*wt*masked_v1*.zip"),
        ("WT", "v2_50pct", "*wt*masked_v2*.zip"),
        ("QQQ", "vanilla", "*qqq*vanilla*.zip"),
        ("QQQ", "v1_50pct", "*qqq*masked_v1*.zip"),
        ("QQQ", "v2_50pct", "*qqq*masked_v2*.zip"),
    ]
    records: list[dict[str, object]] = []
    for bg, proto, pat in cohort_patterns:
        zips = sorted(pdb_dir.rglob(pat))
        if not zips:
            continue
        by_res: dict[int, list[float]] = {}
        for zp in zips:
            with zipfile.ZipFile(zp) as zf:
                for member in zf.namelist():
                    if not member.endswith(".pdb"):
                        continue
                    ca_map = _extract_ca_bfactors_from_pdb_text(zf.read(member).decode("utf-8", errors="ignore"))
                    for r, b in ca_map.items():
                        by_res.setdefault(r, []).append(b)
        for r in sorted(by_res):
            records.append({
                "background": bg,
                "protocol": proto,
                "residue": r,
                "plddt_median": float(np.median(by_res[r])),
            })
    if not records:
        raise FileNotFoundError(f"No matching NaV1.5 PDB ZIP archives found under {pdb_dir}")
    return pd.DataFrame(records)


def _load_plddt_profiles(plddt_csv: Path | None, pdb_dir: Path | None) -> pd.DataFrame:
    candidates = []
    if plddt_csv is not None:
        candidates.append(plddt_csv)
    env_csv = os.environ.get("VGIC_NAV15_PLDDT_CSV")
    if env_csv:
        candidates.append(Path(env_csv).expanduser())
    candidates.append(REPO / "analysis/msa_evolutionary_anatomy/data/per_residue_msa_plddt_rmsf_10pairs.csv.gz")
    if not any(c.is_file() for c in candidates):
        try:
            candidates.append(data_access.resolve("data/extra/per_residue_msa_plddt_rmsf_10pairs.csv.gz"))
        except Exception:
            pass

    for cand in candidates:
        if cand.is_file():
            df = pd.read_csv(cand)
            if {"channel", "background", "mask_protocol", "res_model_1based", "plddt_med_van", "plddt_med_msk"}.issubset(df.columns):
                nv = df[df["channel"].astype(str).str.lower() == "nav1.5"].copy()
                rows: list[pd.DataFrame] = []
                for bg in ("WT", "QQQ"):
                    sub_bg = nv[nv["background"].astype(str).str.upper() == bg]
                    if sub_bg.empty:
                        continue
                    van = (
                        sub_bg.groupby("res_model_1based", as_index=False)["plddt_med_van"]
                        .median()
                        .rename(columns={"res_model_1based": "residue", "plddt_med_van": "plddt_median"})
                    )
                    van["background"] = bg
                    van["protocol"] = "vanilla"
                    rows.append(van)
                    for proto, g in sub_bg.groupby("mask_protocol"):
                        part = g[["res_model_1based", "plddt_med_msk"]].rename(
                            columns={"res_model_1based": "residue", "plddt_med_msk": "plddt_median"}
                        )
                        part["background"] = bg
                        part["protocol"] = str(proto)
                        rows.append(part)
                if rows:
                    print(f"Loaded precomputed NaV1.5 per-residue C-alpha pLDDT from {cand}")
                    return pd.concat(rows, ignore_index=True)

            # Generic long-format pLDDT table fallback
            plddt_col = next((c for c in df.columns if "plddt" in c.lower()), None)
            if plddt_col is not None:
                res_col = next(c for c in ("raw_residue_number", "res_model_1based", "residue_number", "residue", "resnum") if c in df.columns)
                bg_col = next((c for c in ("background", "sequence_condition") if c in df.columns), None)
                pr_col = next((c for c in ("protocol", "mask_protocol", "dataset", "cohort") if c in df.columns), None)
                if bg_col and pr_col:
                    out = df[[bg_col, pr_col, res_col, plddt_col]].rename(
                        columns={bg_col: "background", pr_col: "protocol", res_col: "residue", plddt_col: "plddt_median"}
                    )
                    print(f"Loaded NaV1.5 per-residue C-alpha pLDDT from {cand}")
                    return out

    if pdb_dir is None and os.environ.get("VGIC_NAV15_PDB_DIR"):
        pdb_dir = Path(os.environ["VGIC_NAV15_PDB_DIR"]).expanduser()
    if pdb_dir is not None and pdb_dir.exists():
        print(f"Computing NaV1.5 per-residue C-alpha pLDDT directly from PDB B-factors under {pdb_dir}...")
        return _compute_plddt_from_pdb_dir(pdb_dir)

    raise FileNotFoundError(
        "No NaV1.5 per-residue pLDDT source found. Provide either "
        "VGIC_NAV15_PLDDT_CSV (e.g., analysis/msa_evolutionary_anatomy/data/per_residue_msa_plddt_rmsf_10pairs.csv.gz) "
        "or --pdb-dir / VGIC_NAV15_PDB_DIR pointing to the NaV1.5 PDB ZIP archives from Hugging Face."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plddt-csv", type=Path, default=None, help="Optional precomputed per-residue pLDDT CSV/CSV.GZ.")
    parser.add_argument("--pdb-dir", type=Path, default=None, help="Optional directory containing NaV1.5 PDB ZIP archives.")
    args = parser.parse_args()

    prof = _load_plddt_profiles(args.plddt_csv, args.pdb_dir)

    fig, axes = plt.subplots(2, 1, figsize=(12.2, 7.0), sharex=True, sharey=True)
    specs = [
        (axes[0], "WT", "WT NaV1.5 per-residue Cα pLDDT"),
        (axes[1], "QQQ", "IFM→QQQ NaV1.5 per-residue Cα pLDDT"),
    ]
    proto_style = [
        ("vanilla", "Vanilla", NAV15_PALETTE["WT_VAN"], "#7A6388", 1.3, "-"),
        ("v1_50pct", "50% mask v1 (std)", NAV15_PALETTE["WT_HM"], NAV15_PALETTE["WT_HM"], 1.35, "-"),
        ("v2_50pct", "50% mask v2 (res)", NAV15_PALETTE["QQQ_HM"], NAV15_PALETTE["QQQ_HM"], 1.35, "--"),
    ]
    for ax, bg, title in specs:
        sub_bg = prof[prof["background"].astype(str).str.upper() == bg]
        # Highlight III-IV inactivation gate (1169-1171 = IFM) & DIV receptor pocket
        ax.axvspan(1165, 1185, color="#F4EBF8", alpha=0.85, zorder=0, label="III–IV linker (IFM/QQQ)")
        ax.axhline(70, color="#CBD5E1", ls=":", lw=0.9, zorder=1)
        ax.axhline(90, color="#CBD5E1", ls=":", lw=0.9, zorder=1)
        for pkey, lbl, _, col, lw, ls in proto_style:
            gdf = sub_bg[sub_bg["protocol"].astype(str).str.lower() == pkey].sort_values("residue")
            if gdf.empty:
                continue
            ax.plot(gdf["residue"], gdf["plddt_median"], lw=lw, ls=ls, color=col, label=f"{lbl} (med={gdf['plddt_median'].median():.1f})")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Median Cα pLDDT", fontsize=10)
        ax.set_ylim(20, 100)
        ax.legend(fontsize=8.2, frameon=False, ncol=4, loc="lower right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[1].set_xlabel("NaV1.5C construct residue index", fontsize=10)
    fig.tight_layout()
    out_png = OUT_DIR / "Supplementary_Figure_S8.png"
    fig.savefig(out_png, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
