#!/usr/bin/env python3
"""Two-tier Amber/OpenMM relaxation + unified pre/post geometric evaluation for Cav1.2 G406R.

Protocols (both run inside the LocalColabFold conda environment, OpenMM 8.2):
  1. colabfold_amber: Invokes LocalColabFold's OWN exact ``colabfold.batch.relax_me``
                      (``alphafold.relax.relax.AmberRelaxation``: pdbfixer + amber99sb,
                      stiffness=10.0 kcal/(mol*A^2) on heavy atoms, tolerance=2.39,
                      max_outer_iterations=3 iterative violation loop, max_iterations=0).
                      100% identical to ``colabfold_batch --amber`` without re-running AF2.
  2. sc_free_gb:      Backbone-only restrained OpenMM minimization (N, CA, C, O at
                      k = 2.0 kcal/(mol*A^2)), side chains 100% free, GBn2 implicit solvent
                      (amber14-all + implicit/gbn2, fallback amber99sb + amber99_obc) so
                      Arg406-Asp1528/1533 electrostatics are physically screened rather than
                      vacuum-exaggerated.

Hive safety:
  - Strictly read-only on input PDB directories.
  - One writer per output file with atomic rename.
  - Resumable: skips models whose output JSON already exists unless --overwrite is passed.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import tempfile
import time
from pathlib import Path

# Prevent JAX (imported transitively by colabfold.batch) from fighting OpenMM for GPU memory
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pandas as pd

BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})
ARG_POLAR = frozenset({"NE", "NH1", "NH2"})
ASP_POLAR = frozenset({"OD1", "OD2"})
DIV_S6_RES = list(range(1519, 1536))
DI_S6_RES = list(range(397, 413))
GATE_RES = (401, 749, 1182, 1516)

# 1 kcal/(mol*A^2) = 418.4 kJ/(mol*nm^2)
KCAL_A2_TO_KJ_NM2 = 418.4


def parse_heavy_atoms_from_pdb(pdb_path: Path) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, str]]:
    """Parse non-hydrogen atoms keyed by residue number (chain A / single chain)."""
    atoms: dict[int, dict[str, np.ndarray]] = {}
    resnames: dict[int, str] = {}
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.startswith("ATOM  "):
                continue
            if line[16] not in (" ", "A"):
                continue
            aname = line[12:16].strip()
            elem = (line[76:78].strip() if len(line) >= 78 else "") or aname.lstrip("0123456789")[:1]
            if elem.upper() in ("H", "D"):
                continue
            rnum = int(line[22:26])
            rname = line[17:20].strip()
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
            atoms.setdefault(rnum, {}).setdefault(aname, xyz)
            resnames.setdefault(rnum, rname)
    return atoms, resnames


def _min_dist(a_list: list[np.ndarray], b_list: list[np.ndarray]) -> float:
    if not a_list or not b_list:
        return float("nan")
    a = np.vstack(a_list)
    b = np.vstack(b_list)
    d = a[:, None, :] - b[None, :, :]
    return float(np.sqrt(np.einsum("ijk,ijk->ij", d, d).min()))


def _sc_atoms(atoms: dict[int, dict[str, np.ndarray]], rnum: int) -> list[np.ndarray]:
    return [v for k, v in atoms.get(rnum, {}).items() if k not in BACKBONE_ATOMS]


def _named_atoms(atoms: dict[int, dict[str, np.ndarray]], rnum: int, names: frozenset[str]) -> list[np.ndarray]:
    return [v for k, v in atoms.get(rnum, {}).items() if k in names]


def measure_structure(pdb_path: Path) -> dict[str, object]:
    """Unified, schema-consistent side-chain, salt-bridge, and backbone geometry metrics."""
    atoms, resnames = parse_heavy_atoms_from_pdb(pdb_path)
    r406_sc = _sc_atoms(atoms, 406)
    r406_pol = _named_atoms(atoms, 406, ARG_POLAR)
    r406_all = list(atoms.get(406, {}).values())

    sc_dists = {}
    clash_pairs_lt2 = 0
    for p in DIV_S6_RES:
        p_sc = _sc_atoms(atoms, p)
        d_sc = _min_dist(r406_sc, p_sc) if p_sc else _min_dist(r406_sc, list(atoms.get(p, {}).values()))
        sc_dists[p] = d_sc
        # Count heavy-atom pairs < 2.0 A between R406 and partner p
        p_all = list(atoms.get(p, {}).values())
        if r406_all and p_all:
            a, b = np.vstack(r406_all), np.vstack(p_all)
            dd = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
            clash_pairs_lt2 += int((dd < 2.0).sum())

    min_p = min(sc_dists, key=lambda k: sc_dists[k] if np.isfinite(sc_dists[k]) else 1e9)
    ca = {r: atoms[r]["CA"] for r in atoms if "CA" in atoms[r]}

    def ca_d(r1: int, r2: int) -> float:
        return float(np.linalg.norm(ca[r1] - ca[r2])) if (r1 in ca and r2 in ca) else float("nan")

    di_div_ca = [ca_d(i, j) for i in range(401, 409) for j in range(1520, 1535) if i in ca and j in ca]
    gate_pairs = [ca_d(GATE_RES[i], GATE_RES[j]) for i in range(4) for j in range(i + 1, 4)]

    return {
        "r406_sc_min_divs6": float(sc_dists[min_p]),
        "r406_sc_min_partner": f"{resnames.get(min_p, 'UNK')}{min_p}",
        "r406_sc_t1531": float(sc_dists.get(1531, float("nan"))),
        "r406_sc_d1528": float(sc_dists.get(1528, float("nan"))),
        "r406_sc_d1533": float(sc_dists.get(1533, float("nan"))),
        "r406_polar_t1531_og1": _min_dist(r406_pol, _named_atoms(atoms, 1531, frozenset({"OG1"}))),
        "r406_sb_d1528": _min_dist(r406_pol, _named_atoms(atoms, 1528, ASP_POLAR)),
        "r406_sb_d1533": _min_dist(r406_pol, _named_atoms(atoms, 1533, ASP_POLAR)),
        "r406_divs6_clash_atom_pairs_lt2A": int(clash_pairs_lt2),
        "ca_406_1531": ca_d(406, 1531),
        "ca_406_1528": ca_d(406, 1528),
        "ca_406_1533": ca_d(406, 1533),
        "di_div_ca_mean": float(np.mean(di_div_ca)) if di_div_ca else float("nan"),
        "gate_max": float(np.nanmax(gate_pairs)) if gate_pairs else float("nan"),
    }


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Superposed RMSD between two (N, 3) coordinate arrays."""
    if len(P) < 3:
        return float("nan")
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    diff = Pc @ R.T - Qc
    return float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))


def compute_pre_post_rmsds(pre_pdb: Path, post_pdb: Path) -> dict[str, float]:
    a_pre, _ = parse_heavy_atoms_from_pdb(pre_pdb)
    a_post, _ = parse_heavy_atoms_from_pdb(post_pdb)

    # Global CA RMSD
    common_ca = sorted(r for r in a_pre if "CA" in a_pre[r] and r in a_post and "CA" in a_post[r])
    g_pre = np.vstack([a_pre[r]["CA"] for r in common_ca])
    g_post = np.vstack([a_post[r]["CA"] for r in common_ca])
    global_ca_rmsd = kabsch_rmsd(g_pre, g_post)

    # Local interface (DI-S6 397-412 + DIV-S6 1519-1535) CA & heavy-atom RMSD (after local fit)
    loc_res = DI_S6_RES + DIV_S6_RES
    lca_pre = np.vstack([a_pre[r]["CA"] for r in loc_res if r in a_pre and "CA" in a_pre[r] and r in a_post and "CA" in a_post[r]])
    lca_post = np.vstack([a_post[r]["CA"] for r in loc_res if r in a_pre and "CA" in a_pre[r] and r in a_post and "CA" in a_post[r]])
    local_ca_rmsd = kabsch_rmsd(lca_pre, lca_post)

    # Unsuperposed (in-place) R406 side-chain heavy-atom displacement after fitting local CA
    # Fit local CA transformation, then measure R406 side-chain shift
    Pc = lca_pre - lca_pre.mean(axis=0)
    Qc = lca_post - lca_post.mean(axis=0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    D = np.diag([1.0, 1.0, -1.0 if np.linalg.det(Vt.T @ U.T) < 0 else 1.0])
    R = Vt.T @ D @ U.T
    mu_p, mu_q = lca_pre.mean(axis=0), lca_post.mean(axis=0)

    r406_names = sorted(k for k in a_pre.get(406, {}) if k not in BACKBONE_ATOMS and k in a_post.get(406, {}))
    if r406_names:
        s_pre = (np.vstack([a_pre[406][k] for k in r406_names]) - mu_p) @ R.T + mu_q
        s_post = np.vstack([a_post[406][k] for k in r406_names])
        r406_sc_shift = float(np.sqrt(np.mean(np.sum((s_pre - s_post) ** 2, axis=1))))
    else:
        r406_sc_shift = float("nan")

    return {
        "global_ca_rmsd_A": global_ca_rmsd,
        "local_dis6_divs6_ca_rmsd_A": local_ca_rmsd,
        "r406_sc_rmsd_in_local_frame_A": r406_sc_shift,
    }


def _to_float(val: object) -> float:
    if val is None:
        return float("nan")
    if hasattr(val, "value_in_unit") and hasattr(val, "unit"):
        return float(val.value_in_unit(val.unit))
    try:
        return float(val)
    except Exception:
        return float("nan")


def relax_pdb_colabfold(
    in_pdb: Path,
    out_pdb: Path,
    use_gpu: bool = True,
    max_iterations: int = 0,
    tolerance: float = 2.39,
    stiffness: float = 10.0,
    max_outer_iterations: int = 3,
) -> dict[str, object]:
    """Invoke LocalColabFold's exact Amber relaxation pipeline (identical to colabfold.batch.relax_me)."""
    from alphafold.common import protein
    from alphafold.relax import relax

    t0 = time.perf_counter()
    pdb_obj = protein.from_pdb_string(in_pdb.read_text(encoding="utf-8"))
    amber_relaxer = relax.AmberRelaxation(
        max_iterations=max_iterations,
        tolerance=tolerance,
        stiffness=stiffness,
        exclude_residues=[],
        max_outer_iterations=max_outer_iterations,
        use_gpu=use_gpu,
    )
    relaxed_pdb_str, debug_data, violations = amber_relaxer.process(prot=pdb_obj)

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_pdb.name}.", suffix=".part", dir=out_pdb.parent)
    os.close(fd)
    try:
        with open(tmp_name, "w", encoding="utf-8") as fh:
            fh.write(relaxed_pdb_str)
        os.replace(tmp_name, out_pdb)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise

    e_init = _to_float(debug_data.get("initial_energy")) if isinstance(debug_data, dict) else float("nan")
    e_fin = _to_float(debug_data.get("final_energy")) if isinstance(debug_data, dict) else float("nan")
    attempts = int(debug_data.get("attempts", -1)) if isinstance(debug_data, dict) else -1
    af2_rmsd = _to_float(debug_data.get("rmsd")) if isinstance(debug_data, dict) else float("nan")
    n_viol = int(np.sum(np.asarray(violations) > 0)) if violations is not None else -1

    return {
        "energy_before_kJ": e_init,
        "energy_after_kJ": e_fin,
        "delta_energy_kJ": float(e_fin - e_init) if np.isfinite(e_init) and np.isfinite(e_fin) else float("nan"),
        "relax_attempts": attempts,
        "af2_relax_rmsd_A": af2_rmsd,
        "remaining_violation_residues": n_viol,
        "platform_used": "CUDA" if use_gpu else "CPU",
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def relax_pdb_openmm(
    in_pdb: Path,
    out_pdb: Path,
    relax_mode: str,
    platform_name: str = "CUDA",
    max_iterations: int = 2000,
) -> dict[str, object]:
    """Run OpenMM energy minimization under colabfold_amber or sc_free_gb protocol."""
    if relax_mode == "colabfold_amber":
        return relax_pdb_colabfold(
            in_pdb=in_pdb,
            out_pdb=out_pdb,
            use_gpu=(platform_name.upper() == "CUDA"),
        )

    import openmm
    import openmm.app as app
    import openmm.unit as unit
    from pdbfixer import PDBFixer

    t0 = time.perf_counter()
    fixer = PDBFixer(filename=str(in_pdb))
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()

    modeller = app.Modeller(fixer.topology, fixer.positions)

    if relax_mode == "sc_free_gb":
        try:
            ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
        except Exception:
            ff = app.ForceField("amber99sb.xml", "amber99_obc.xml")
        k_kj_nm2 = 2.0 * KCAL_A2_TO_KJ_NM2  # Gentle backbone-only restraint; side chains free
        restrain_atoms = "backbone"
    else:
        raise ValueError(f"Unknown relax_mode: {relax_mode}")

    # Strip any stray H and add standard pH 7.0 hydrogens
    h_atoms = [a for a in modeller.topology.atoms() if a.element is not None and a.element.symbol == "H"]
    if h_atoms:
        modeller.delete(h_atoms)
    modeller.addHydrogens(ff, pH=7.0)

    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=None,
    )

    # Add harmonic position restraints
    restraint = openmm.CustomExternalForce("0.5 * k * ((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
    restraint.addGlobalParameter("k", k_kj_nm2)
    restraint.addPerParticleParameter("x0")
    restraint.addPerParticleParameter("y0")
    restraint.addPerParticleParameter("z0")

    pos_nm = modeller.positions.value_in_unit(unit.nanometer)
    n_restrained = 0
    for atom in modeller.topology.atoms():
        elem = atom.element.symbol if atom.element is not None else ""
        if elem == "H":
            continue
        if restrain_atoms == "backbone" and atom.name not in BACKBONE_ATOMS:
            continue
        p = pos_nm[atom.index]
        restraint.addParticle(atom.index, [p.x, p.y, p.z])
        n_restrained += 1
    system.addForce(restraint)

    platform = openmm.Platform.getPlatformByName(platform_name)
    precision_used = "mixed" if platform_name.upper() == "CUDA" else "default"

    def _run_minimize(prec: str, jitter_nm: float = 0.0):
        integ = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
        if platform_name.upper() == "CUDA":
            sim_local = app.Simulation(modeller.topology, system, integ, platform, {"Precision": prec})
        else:
            sim_local = app.Simulation(modeller.topology, system, integ, platform)
        pos_use = modeller.positions
        if jitter_nm > 0.0:
            rng = np.random.default_rng(20261123)
            arr_nm = np.array([[p.x, p.y, p.z] for p in modeller.positions.value_in_unit(unit.nanometer)], dtype=np.float64)
            arr_nm = arr_nm + rng.normal(0.0, jitter_nm, size=arr_nm.shape)
            pos_use = [openmm.Vec3(float(x), float(y), float(z)) for x, y, z in arr_nm] * unit.nanometer
        sim_local.context.setPositions(pos_use)
        eb = sim_local.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        sim_local.minimizeEnergy(
            tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer,
            maxIterations=max_iterations,
        )
        st = sim_local.context.getState(getPositions=True, getEnergy=True)
        ea = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        return eb, ea, st

    try:
        e_before, e_after, state = _run_minimize("mixed", jitter_nm=0.0)
    except openmm.OpenMMException as exc:
        if "NaN" not in str(exc):
            raise
        print(f"  [WARN] CUDA mixed NaN on {in_pdb.name}; retrying in CUDA double precision...", flush=True)
        precision_used = "double"
        try:
            e_before, e_after, state = _run_minimize("double", jitter_nm=0.0)
        except openmm.OpenMMException as exc2:
            if "NaN" not in str(exc2):
                raise
            print(f"  [WARN] CUDA double NaN on {in_pdb.name}; retrying double + 0.002 nm jitter...", flush=True)
            precision_used = "double_jitter"
            e_before, e_after, state = _run_minimize("double", jitter_nm=0.002)

    # Atomic write of relaxed PDB
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_pdb.name}.", suffix=".part", dir=out_pdb.parent)
    os.close(fd)
    try:
        with open(tmp_name, "w", encoding="utf-8") as fh:
            app.PDBFile.writeFile(modeller.topology, state.getPositions(), fh, keepIds=True)
        os.replace(tmp_name, out_pdb)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise

    return {
        "energy_before_kJ": float(e_before),
        "energy_after_kJ": float(e_after),
        "delta_energy_kJ": float(e_after - e_before),
        "n_restrained_atoms": int(n_restrained),
        "platform_used": platform.getName(),
        "cuda_precision_used": precision_used,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("${VGIC_CLUSTER_ROOT}"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0, help="Inclusive start task_index")
    parser.add_argument("--end", type=int, default=150, help="Exclusive end task_index")
    parser.add_argument("--protocol", choices=("colabfold_amber", "sc_free_gb", "both"), default="both")
    parser.add_argument("--platform", default="CUDA")
    parser.add_argument("--max-iterations", type=int, default=2000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.manifest)
    sub = df[(df["task_index"] >= args.start) & (df["task_index"] < args.end)].copy()
    modes = ["colabfold_amber", "sc_free_gb"] if args.protocol == "both" else [args.protocol]

    for _, row in sub.iterrows():
        tidx = int(row["task_index"])
        in_pdb = args.data_root / str(row["hive_relpath"])
        if not in_pdb.exists():
            # Fallback: check if PDB sits under models/ subdirectory
            alt = in_pdb.parent / "models" / in_pdb.name
            if alt.exists():
                in_pdb = alt
            else:
                raise FileNotFoundError(f"Input PDB not found: {in_pdb}")

        pre_metrics = measure_structure(in_pdb)
        stem = Path(str(row["pdb_file"])).stem

        for mode in modes:
            mode_dir = args.out_dir / mode
            pdb_out = mode_dir / "pdbs" / f"{tidx:03d}_{stem}_{mode}.pdb"
            json_out = mode_dir / "metrics" / f"{tidx:03d}_{stem}_{mode}.json"
            if json_out.exists() and not args.overwrite:
                print(f"[SKIP] {json_out.name} exists")
                continue

            relax_stats = relax_pdb_openmm(
                in_pdb, pdb_out, relax_mode=mode, platform_name=args.platform, max_iterations=args.max_iterations
            )
            post_metrics = measure_structure(pdb_out)
            rmsd_metrics = compute_pre_post_rmsds(in_pdb, pdb_out)

            record = {
                "task_index": tidx,
                "protocol": str(row["protocol"]),
                "stratum": str(row["stratum"]),
                "model_number": int(row["model_number"]),
                "seed": int(row["seed"]),
                "recycle": int(row["recycle"]),
                "pdb_file": str(row["pdb_file"]),
                "relax_mode": mode,
                **relax_stats,
                **{f"pre_{k}": v for k, v in pre_metrics.items()},
                **{f"post_{k}": v for k, v in post_metrics.items()},
                **rmsd_metrics,
            }

            json_out.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_j = tempfile.mkstemp(prefix=f".{json_out.name}.", suffix=".part", dir=json_out.parent)
            os.close(fd)
            try:
                with open(tmp_j, "w", encoding="utf-8") as fh:
                    json.dump(record, fh, indent=2)
                os.replace(tmp_j, json_out)
            except BaseException:
                Path(tmp_j).unlink(missing_ok=True)
                raise

            print(
                f"[OK] idx={tidx:03d} {mode:15s} {row['stratum']:20s} | "
                f"R406-T1531: {pre_metrics['r406_sc_t1531']:.2f} -> {post_metrics['r406_sc_t1531']:.2f} A | "
                f"SB D1528: {pre_metrics['r406_sb_d1528']:.2f}->{post_metrics['r406_sb_d1528']:.2f}, "
                f"D1533: {pre_metrics['r406_sb_d1533']:.2f}->{post_metrics['r406_sb_d1533']:.2f} | "
                f"dCA(406-1531)={post_metrics['ca_406_1531']-pre_metrics['ca_406_1531']:+.2f} A ({relax_stats['elapsed_sec']:.1f}s)",
                flush=True,
            )
            gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
