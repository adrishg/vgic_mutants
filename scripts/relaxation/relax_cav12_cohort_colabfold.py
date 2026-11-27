#!/usr/bin/env python3
"""Relax one full Cav1.2 cohort (500 r10 models sequentially on 1 A100 GPU) with exact LocalColabFold AmberRelaxation.

Cohorts (indexed 0..3 for Slurm --array=0-3%4):
  0: cav12_wt_vanilla       (Cav1.2/wt/vanilla)
  1: cav12_wt_masked_v3     (Cav1.2/wt/masked_v3_50pct/models)
  2: cav12_g402s_vanilla    (Cav1.2/g402s/vanilla)
  3: cav12_g402s_masked_v3  (Cav1.2/g402s/masked_v3_50pct/models)

Strictly read-only on source directories; atomic writes; resumable skip on existing JSONs.
"""

from __future__ import annotations

import os

# Keep JAX/TF off GPU memory so OpenMM CUDA owns the A100 cleanly
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import gc
import json
import re
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

COHORTS = [
    (0, "cav12_wt_vanilla", "WT", "vanilla", "Cav1.2/wt/vanilla"),
    (1, "cav12_wt_masked_v3", "WT", "masked_v3_50pct", "Cav1.2/wt/masked_v3_50pct/models"),
    (2, "cav12_g402s_vanilla", "G402S", "vanilla", "Cav1.2/g402s/vanilla"),
    (3, "cav12_g402s_masked_v3", "G402S", "masked_v3_50pct", "Cav1.2/g402s/masked_v3_50pct/models"),
]

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90}
LOCAL_HELIX_RES = set(range(395, 416)) | set(range(1515, 1541))
_MS_RE = re.compile(r"model_(\d+)_seed_(\d+)(?:\.r(\d+))?\.pdb$")


def _to_float(val: object) -> float:
    if val is None:
        return float("nan")
    if hasattr(val, "value_in_unit") and hasattr(val, "unit"):
        return float(val.value_in_unit(val.unit))
    try:
        return float(val)
    except Exception:
        return float("nan")


def _parse_pdb_heavy(pdb_path: Path):
    coords = []
    resnums = []
    atomnames = []
    radii = []
    ca_map: dict[int, np.ndarray] = {}
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            if not ln.startswith("ATOM  "):
                continue
            if ln[16] not in (" ", "A"):
                continue
            an = ln[12:16].strip()
            el = (ln[76:78].strip() or an[0]).upper()
            if el in ("H", "D"):
                continue
            ri = int(ln[22:26])
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
            coords.append(xyz)
            resnums.append(ri)
            atomnames.append(an)
            radii.append(VDW.get(el, 1.70))
            if an == "CA":
                ca_map[ri] = xyz
    return (
        np.asarray(coords, dtype=np.float64),
        np.asarray(resnums, dtype=np.int32),
        np.asarray(atomnames),
        np.asarray(radii, dtype=np.float64),
        ca_map,
    )


def _ca_dist(ca: dict[int, np.ndarray], a: int, b: int) -> float:
    if a not in ca or b not in ca:
        return float("nan")
    return float(np.linalg.norm(ca[a] - ca[b]))


def _kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    if len(p) < 3:
        return float("nan")
    pc = p - p.mean(axis=0)
    qc = q - q.mean(axis=0)
    h = pc.T @ qc
    u, _, vt = np.linalg.svd(h)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    diff = (pc @ rot.T) - qc
    return float(np.sqrt((diff * diff).sum(axis=1).mean()))


def _measure_cav12(pdb_path: Path) -> tuple[dict[str, float], dict[int, np.ndarray]]:
    coords, resnums, atomnames, radii, ca = _parse_pdb_heavy(pdb_path)
    # Heavy-atom steric clash count (|i-j| >= 2, excluding disulfides)
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=2.80, output_type="ndarray")
    n_ov08 = 0
    n_lt20 = 0
    if len(pairs) > 0:
        i_idx, j_idx = pairs[:, 0], pairs[:, 1]
        valid = np.abs(resnums[i_idx] - resnums[j_idx]) >= 2
        if valid.any():
            i_idx, j_idx = i_idx[valid], j_idx[valid]
            d = np.linalg.norm(coords[i_idx] - coords[j_idx], axis=1)
            is_ss = (atomnames[i_idx] == "SG") & (atomnames[j_idx] == "SG") & (d < 2.35)
            ov = (radii[i_idx] + radii[j_idx]) - d
            n_ov08 = int((~is_ss & (ov > 0.80)).sum())
            n_lt20 = int((~is_ss & (d < 2.00)).sum())

    di_div_pairs = [(402, 1524), (402, 1528), (406, 1528), (406, 1531), (406, 1533), (408, 1532)]
    di_div_vals = [_ca_dist(ca, a, b) for a, b in di_div_pairs]
    gate_pairs = [(401, 1185), (753, 1528), (401, 753), (753, 1185), (1185, 1528), (401, 1528)]
    gate_vals = [_ca_dist(ca, a, b) for a, b in gate_pairs]

    metrics = {
        "n_clash_ov08": float(n_ov08),
        "n_clash_lt20": float(n_lt20),
        "clash_ov08_per_1k": float(1000.0 * n_ov08 / max(len(coords), 1)),
        "ca_401_753": _ca_dist(ca, 401, 753),
        "ca_401_749": _ca_dist(ca, 401, 749),
        "ca_401_1532": _ca_dist(ca, 401, 1532),
        "ca_402_1524": _ca_dist(ca, 402, 1524),
        "ca_406_1531": _ca_dist(ca, 406, 1531),
        "ca_406_1528": _ca_dist(ca, 406, 1528),
        "di_div_ca_mean": float(np.nanmean(di_div_vals)),
        "gate_di_diii": _ca_dist(ca, 401, 1185),
        "gate_dii_div": _ca_dist(ca, 753, 1528),
        "gate_max": float(np.nanmax(gate_vals)),
    }
    return metrics, ca


def _compute_rmsds(ca_pre: dict[int, np.ndarray], ca_post: dict[int, np.ndarray]) -> dict[str, float]:
    common = sorted(set(ca_pre.keys()) & set(ca_post.keys()))
    p_all = np.vstack([ca_pre[r] for r in common])
    q_all = np.vstack([ca_post[r] for r in common])
    loc = [r for r in common if r in LOCAL_HELIX_RES]
    p_loc = np.vstack([ca_pre[r] for r in loc])
    q_loc = np.vstack([ca_post[r] for r in loc])
    return {
        "global_ca_rmsd_A": _kabsch_rmsd(p_all, q_all),
        "local_dis6_divs6_ca_rmsd_A": _kabsch_rmsd(p_loc, q_loc),
    }


def _atomic_write_text(text: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".part", dir=out_path.parent)
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, out_path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("${VGIC_CLUSTER_ROOT}"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cohort-index", type=int, required=True, help="0..3")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for smoke testing (0 = all 500)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    idx, cohort_id, bg, protocol, rel_dir = COHORTS[args.cohort_index]
    in_dir = args.data_root / rel_dir
    pdbs = sorted(in_dir.glob("*.r10.pdb"))
    if not pdbs:
        raise FileNotFoundError(f"No *.r10.pdb found in {in_dir}")
    if args.limit > 0:
        pdbs = pdbs[: args.limit]

    # Fail loudly if OpenMM CUDA is unavailable (never silently fall back to slow CPU)
    import openmm

    platforms = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    if "CUDA" not in platforms:
        raise RuntimeError(f"OpenMM CUDA platform not available (found: {platforms})")

    from alphafold.common import protein
    from alphafold.relax import relax

    amber_relaxer = relax.AmberRelaxation(
        max_iterations=0,
        tolerance=2.39,
        stiffness=10.0,
        exclude_residues=[],
        max_outer_iterations=3,
        use_gpu=True,
    )

    cohort_out = args.out_dir / cohort_id
    pdb_dir = cohort_out / "pdbs"
    met_dir = cohort_out / "metrics"
    err_dir = cohort_out / "errors"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    print(f"[START] idx={idx} {cohort_id} ({len(pdbs)} r10 PDBs) -> {cohort_out}", flush=True)
    t_all = time.perf_counter()
    n_done = 0
    n_skip = 0
    n_err = 0

    for i, in_pdb in enumerate(pdbs):
        stem = in_pdb.stem
        out_pdb = pdb_dir / f"{stem}_colabfold_amber.pdb"
        out_json = met_dir / f"{stem}_colabfold_amber.json"
        if out_json.exists() and out_pdb.exists() and not args.overwrite:
            n_skip += 1
            continue

        m = _MS_RE.search(in_pdb.name)
        model_num = int(m.group(1)) if m else -1
        seed = int(m.group(2)) if m else -1
        recycle = int(m.group(3)) if (m and m.group(3) is not None) else -1

        t0 = time.perf_counter()
        try:
            pre_m, ca_pre = _measure_cav12(in_pdb)
            pdb_obj = protein.from_pdb_string(in_pdb.read_text(encoding="utf-8"))
            relaxed_pdb_str, debug_data, violations = amber_relaxer.process(prot=pdb_obj)
            _atomic_write_text(relaxed_pdb_str, out_pdb)

            post_m, ca_post = _measure_cav12(out_pdb)
            rmsds = _compute_rmsds(ca_pre, ca_post)
            elapsed = time.perf_counter() - t0

            e_init = _to_float(debug_data.get("initial_energy")) if isinstance(debug_data, dict) else float("nan")
            e_fin = _to_float(debug_data.get("final_energy")) if isinstance(debug_data, dict) else float("nan")
            attempts = int(debug_data.get("attempts", -1)) if isinstance(debug_data, dict) else -1
            af2_rmsd = _to_float(debug_data.get("rmsd")) if isinstance(debug_data, dict) else float("nan")
            n_viol = int(np.sum(np.asarray(violations) > 0)) if violations is not None else -1

            rec = {
                "cohort_id": cohort_id,
                "channel": "Cav1.2",
                "background": bg,
                "protocol": protocol,
                "relax_mode": "colabfold_amber",
                "pdb_file": in_pdb.name,
                "model_number": model_num,
                "seed": seed,
                "recycle": recycle,
                "platform_used": "CUDA",
                "elapsed_sec": float(elapsed),
                "energy_before": e_init,
                "energy_after": e_fin,
                "delta_energy": float(e_fin - e_init) if (np.isfinite(e_init) and np.isfinite(e_fin)) else float("nan"),
                "relax_attempts": attempts,
                "af2_relax_rmsd_A": af2_rmsd,
                "remaining_violation_residues": n_viol,
                **{f"pre_{k}": v for k, v in pre_m.items()},
                **{f"post_{k}": v for k, v in post_m.items()},
                **rmsds,
            }
            _atomic_write_text(json.dumps(rec, indent=2) + "\n", out_json)
            n_done += 1
            print(
                f"[OK {i+1:03d}/{len(pdbs)}] {cohort_id} m{model_num}_s{seed:03d} | "
                f"clash_ov08: {int(pre_m['n_clash_ov08'])}->{int(post_m['n_clash_ov08'])} | "
                f"401-753: {pre_m['ca_401_753']:.2f}->{post_m['ca_401_753']:.2f}A | "
                f"402-1524: {pre_m['ca_402_1524']:.2f}->{post_m['ca_402_1524']:.2f}A | "
                f"RMSD={rmsds['global_ca_rmsd_A']:.2f}A ({elapsed:.1f}s)",
                flush=True,
            )
        except Exception as exc:
            n_err += 1
            err_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(
                f"{in_pdb}\n{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                err_dir / f"{stem}.err.txt",
            )
            print(f"[ERR {i+1:03d}/{len(pdbs)}] {cohort_id} {in_pdb.name}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            gc.collect()

    print(
        f"[COHORT COMPLETE] {cohort_id}: done={n_done}, skipped={n_skip}, errors={n_err}, "
        f"total_elapsed={(time.perf_counter()-t_all)/3600:.2f}h",
        flush=True,
    )
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
