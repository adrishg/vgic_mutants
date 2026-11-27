#!/usr/bin/env python3
"""Relax one full Kv2.1 homotetramer cohort (500 final unrelaxed models sequentially on 1 A100 GPU)
using exact LocalColabFold AmberRelaxation (stiffness=10.0, tolerance=2.39, max_outer_iterations=3).

Cohorts (indexed 0..5):
  0: kv21_wt_vanilla
  1: kv21_l403a_vanilla
  2: kv21_f412l_vanilla
  3: kv21_wt_masked_c99
  4: kv21_l403a_masked_c99
  5: kv21_f412l_masked_c99

Strictly read-only on source directories; atomic writes; resumable skip on existing JSONs.
"""

from __future__ import annotations

import os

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
    (0, "kv21_wt_vanilla", "WT", "vanilla", "Kv2.1/wt/vanilla"),
    (1, "kv21_l403a_vanilla", "L403A", "vanilla", "Kv2.1/l403a/vanilla"),
    (2, "kv21_f412l_vanilla", "F412L", "vanilla", "Kv2.1/f412l/vanilla"),
    (3, "kv21_wt_masked_c99", "WT", "masked_common99_50pct", "Kv2.1/wt/masked_common99_50pct/models"),
    (4, "kv21_l403a_masked_c99", "L403A", "masked_common99_50pct", "Kv2.1/l403a/masked_common99_50pct/models"),
    (5, "kv21_f412l_masked_c99", "F412L", "masked_common99_50pct", "Kv2.1/f412l/masked_common99_50pct/models"),
]

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90}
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


def _discover_final_pdbs(in_dir: Path) -> list[Path]:
    """Return all 500 final unrelaxed PDBs (one per (model, seed), preferring no-.rN final)."""
    raw: list[Path] = []
    flat = list(in_dir.glob("*.pdb"))
    if flat:
        raw.extend(flat)
    else:
        for sh in sorted(in_dir.glob("shard_*")):
            if sh.is_dir():
                raw.extend(sh.glob("*.pdb"))
    by_traj: dict[tuple[int, int], tuple[int, Path]] = {}
    for p in raw:
        m = _MS_RE.search(p.name)
        if not m:
            continue
        mn, sd = int(m.group(1)), int(m.group(2))
        rec = 999 if m.group(3) is None else int(m.group(3))
        prev = by_traj.get((mn, sd))
        if prev is None or rec > prev[0]:
            by_traj[(mn, sd)] = (rec, p)
    return [v[1] for _, v in sorted(by_traj.items())]


def _parse_multimer(pdb_path: Path):
    coords, chains, resnums, atomnames, radii = [], [], [], [], []
    ca: dict[tuple[str, int], np.ndarray] = {}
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
            ch = ln[21].strip() or "A"
            ri = int(ln[22:26])
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
            coords.append(xyz)
            chains.append(ch)
            resnums.append(ri)
            atomnames.append(an)
            radii.append(VDW.get(el, 1.70))
            if an == "CA":
                ca[(ch, ri)] = xyz
    return (
        np.asarray(coords, dtype=np.float64),
        np.asarray(chains),
        np.asarray(resnums, dtype=np.int32),
        np.asarray(atomnames),
        np.asarray(radii, dtype=np.float64),
        ca,
    )


def _kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    pc = p - p.mean(axis=0)
    qc = q - q.mean(axis=0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    diff = (pc @ rot.T) - qc
    return float(np.sqrt((diff * diff).sum(axis=1).mean()))


def _measure_kv21(pdb_path: Path) -> tuple[dict[str, float], dict[tuple[str, int], np.ndarray]]:
    coords, chains, resnums, atomnames, radii, ca = _parse_multimer(pdb_path)
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=2.80, output_type="ndarray")
    n_ov08 = 0
    n_lt20 = 0
    worst_d = float("nan")
    if len(pairs) > 0:
        i_idx, j_idx = pairs[:, 0], pairs[:, 1]
        valid = (chains[i_idx] != chains[j_idx]) | (np.abs(resnums[i_idx] - resnums[j_idx]) >= 2)
        if valid.any():
            i_idx, j_idx = i_idx[valid], j_idx[valid]
            d = np.linalg.norm(coords[i_idx] - coords[j_idx], axis=1)
            is_ss = (atomnames[i_idx] == "SG") & (atomnames[j_idx] == "SG") & (d < 2.35)
            ov = (radii[i_idx] + radii[j_idx]) - d
            hit_ov = (~is_ss) & (ov > 0.80)
            hit_20 = (~is_ss) & (d < 2.00)
            n_ov08 = int(hit_ov.sum())
            n_lt20 = int(hit_20.sum())
            if hit_ov.any():
                worst_d = float(d[hit_ov].min())

    ch_list = sorted({c for c, _ in ca.keys()})

    def ring_max(res_num: int) -> float:
        pts = [ca[(c, res_num)] for c in ch_list if (c, res_num) in ca]
        if len(pts) < 4:
            return float("nan")
        return float(max(np.linalg.norm(pts[i] - pts[j]) for i in range(len(pts)) for j in range(i + 1, len(pts))))

    e423_vals = [float(np.linalg.norm(ca[(c, 425)] - ca[(c, 181)])) for c in ch_list if (c, 425) in ca and (c, 181) in ca]
    v182_k427 = [float(np.linalg.norm(ca[(c, 184)] - ca[(c, 429)])) for c in ch_list if (c, 184) in ca and (c, 429) in ca]
    return {
        "n_chains": float(len(ch_list)),
        "n_heavy_atoms": float(len(coords)),
        "n_clash_ov08": float(n_ov08),
        "n_clash_lt20": float(n_lt20),
        "clash_ov08_per_1k": float(1000.0 * n_ov08 / max(len(coords), 1)),
        "worst_clash_dist_A": worst_d,
        "e423_n179_max_A": float(max(e423_vals)) if e423_vals else float("nan"),
        "e423_n179_mean_A": float(np.mean(e423_vals)) if e423_vals else float("nan"),
        "v182_k427_mean_A": float(np.mean(v182_k427)) if v182_k427 else float("nan"),
        "g375_ring_max_A": ring_max(377),
        "y376_ring_max_A": ring_max(378),
        "g377_ring_max_A": ring_max(379),
        "i401_ring_max_A": ring_max(403),
        "a402_gate_max_A": ring_max(404),
    }, ca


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
    parser.add_argument("--cohort-index", type=int, required=True, help="0..5")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    idx, cohort_id, bg, protocol, rel_dir = COHORTS[args.cohort_index]
    in_dir = args.data_root / rel_dir
    pdbs = _discover_final_pdbs(in_dir)
    if not pdbs:
        raise FileNotFoundError(f"No PDBs found in {in_dir}")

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

    print(f"[START] idx={idx} {cohort_id} ({len(pdbs)} final PDBs) -> {cohort_out}", flush=True)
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

        t0 = time.perf_counter()
        try:
            pre_m, ca_pre = _measure_kv21(in_pdb)
            pdb_obj = protein.from_pdb_string(in_pdb.read_text(encoding="utf-8"))
            relaxed_pdb_str, debug_data, violations = amber_relaxer.process(prot=pdb_obj)
            _atomic_write_text(relaxed_pdb_str, out_pdb)

            post_m, ca_post = _measure_kv21(out_pdb)
            common = sorted(set(ca_pre.keys()) & set(ca_post.keys()))
            glob_rmsd = _kabsch_rmsd(
                np.vstack([ca_pre[k] for k in common]),
                np.vstack([ca_post[k] for k in common]),
            )
            elapsed = time.perf_counter() - t0

            e_init = _to_float(debug_data.get("initial_energy")) if isinstance(debug_data, dict) else float("nan")
            e_fin = _to_float(debug_data.get("final_energy")) if isinstance(debug_data, dict) else float("nan")
            attempts = int(debug_data.get("attempts", -1)) if isinstance(debug_data, dict) else -1
            af2_rmsd = _to_float(debug_data.get("rmsd")) if isinstance(debug_data, dict) else float("nan")
            n_viol = int(np.sum(np.asarray(violations) > 0)) if violations is not None else -1

            rec = {
                "cohort_id": cohort_id,
                "channel": "Kv2.1",
                "background": bg,
                "protocol": protocol,
                "relax_mode": "colabfold_amber",
                "pdb_file": in_pdb.name,
                "model_number": model_num,
                "seed": seed,
                "platform_used": "CUDA",
                "elapsed_sec": float(elapsed),
                "energy_before": e_init,
                "energy_after": e_fin,
                "delta_energy": float(e_fin - e_init) if (np.isfinite(e_init) and np.isfinite(e_fin)) else float("nan"),
                "relax_attempts": attempts,
                "af2_relax_rmsd_A": af2_rmsd,
                "remaining_violation_residues": n_viol,
                "global_ca_rmsd_A": glob_rmsd,
                **{f"pre_{k}": v for k, v in pre_m.items()},
                **{f"post_{k}": v for k, v in post_m.items()},
            }
            _atomic_write_text(json.dumps(rec, indent=2) + "\n", out_json)
            n_done += 1
            print(
                f"[OK {i+1:03d}/{len(pdbs)}] {cohort_id} m{model_num}_s{seed:03d} | "
                f"clash_ov08: {int(pre_m['n_clash_ov08'])}->{int(post_m['n_clash_ov08'])} | "
                f"E423-N179: {pre_m['e423_n179_max_A']:.2f}->{post_m['e423_n179_max_A']:.2f}A | "
                f"Y376: {pre_m['y376_ring_max_A']:.2f}->{post_m['y376_ring_max_A']:.2f}A | "
                f"RMSD={glob_rmsd:.2f}A ({elapsed:.1f}s)",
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
