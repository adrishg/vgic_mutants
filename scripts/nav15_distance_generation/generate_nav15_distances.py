#!/usr/bin/env python3
"""Generate Nav1.5 distance tables from existing CSV schemas.

Shortest distances use non-hydrogen side-chain/distal atoms only; backbone
N, CA, C, O, and OXT are excluded. C-alpha columns use the named CA atoms.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.atom_selection import is_side_chain_non_hydrogen_atom


SHORT = re.compile(r"^shortest_([A-Z]{3})(\d+)-([A-Z]{3})(\d+)$")
CA = re.compile(r"^CA_([A-Z]{3})(\d+)_CA-([A-Z]{3})(\d+)_CA$")
MEASUREMENTS: list[tuple[str, tuple[str, int, str, int]]] = []


def parse_pdb(path: Path, chain: str):
    heavy: dict[tuple[str, int], list[np.ndarray]] = {}
    ca: dict[tuple[str, int], np.ndarray] = {}
    with path.open(errors="ignore") as handle:
        for line in handle:
            if line[:6].strip() not in {"ATOM", "HETATM"} or len(line) < 54:
                continue
            if line[16] not in {" ", "A"} or (chain and line[21].strip() != chain):
                continue
            try:
                residue = (line[17:20].strip(), int(line[22:26]))
                atom = line[12:16].strip()
                element = line[76:78].strip() or atom[:1]
                xyz = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=float,
                )
            except (IndexError, ValueError):
                continue
            if is_side_chain_non_hydrogen_atom(atom, element):
                heavy.setdefault(residue, []).append(xyz)
            if atom == "CA":
                ca[residue] = xyz
    return {key: np.vstack(value) for key, value in heavy.items()}, ca


def minimum_distance(first: np.ndarray, second: np.ndarray) -> float:
    delta = first[:, None, :] - second[None, :, :]
    return float(np.sqrt(np.einsum("ijk,ijk->ij", delta, delta).min()))


def calculate_row(path: Path, chain: str) -> tuple[list[str], int]:
    heavy, ca = parse_pdb(path, chain)
    row = [path.name]
    missing = 0
    for kind, (res_a, num_a, res_b, num_b) in MEASUREMENTS:
        coordinates = ca if kind == "ca" else heavy
        first = coordinates.get((res_a, num_a))
        second = coordinates.get((res_b, num_b))
        if first is None or second is None:
            row.append("")
            if kind == "ca" or res_a != "GLY" and res_b != "GLY":
                missing += 1
        elif kind == "ca":
            row.append(f"{math.dist(first, second):.2f}".rstrip("0").rstrip("."))
        else:
            row.append(f"{minimum_distance(first, second):.1f}")
    return row, missing


def read_header(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return next(csv.reader(handle))


def configure(headers: list[str]) -> None:
    global MEASUREMENTS
    MEASUREMENTS = []
    for label in headers:
        if label == "pdb_file":
            continue
        match = SHORT.fullmatch(label)
        if match:
            MEASUREMENTS.append(("shortest", (match[1], int(match[2]), match[3], int(match[4]))))
            continue
        match = CA.fullmatch(label)
        if match:
            MEASUREMENTS.append(("ca", (match[1], int(match[2]), match[3], int(match[4]))))
            continue
        raise ValueError(f"Unrecognized Nav1.5 distance column: {label}")


def write_table(paths: list[Path], headers: list[str], output: Path, chain: str, workers: int) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".part", dir=output.parent)
    os.close(fd)
    rows = missing = 0
    try:
        with open(temporary, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(headers)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                calculate = partial(calculate_row, chain=chain)
                for row, row_missing in pool.map(calculate, paths, chunksize=16):
                    writer.writerow(row)
                    rows += 1
                    missing += row_missing
        if rows != len(paths):
            raise RuntimeError(f"Wrote {rows} rows for {len(paths)} inputs")
        if missing:
            raise RuntimeError(f"Missing measurements: {missing} cell values in {output}")
        os.replace(temporary, output)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return rows


def preserve_template_ca_values(template: Path, output: Path) -> None:
    """Keep legacy Cα cells byte-for-byte stable while replacing shortest cells."""
    with template.open(newline="", encoding="utf-8-sig") as handle:
        template_rows = {row["pdb_file"]: row for row in csv.DictReader(handle)}
    with output.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        rows = list(reader)
    ca_columns = [column for column in headers if column.startswith("CA")]
    for row in rows:
        source = template_rows.get(row["pdb_file"])
        if source is None:
            raise RuntimeError(f"Missing template row for {row['pdb_file']}")
        for column in ca_columns:
            row[column] = source[column]
    temporary = output.with_suffix(output.suffix + ".ca_part")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--main-template", type=Path, required=True)
    parser.add_argument("--extra-template", type=Path, required=True)
    parser.add_argument("--main-output", type=Path, required=True)
    parser.add_argument("--extra-output", type=Path, required=True)
    parser.add_argument("--chain", default="A")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    paths = sorted(args.input_dir.rglob("*.pdb"))
    if not paths:
        raise SystemExit(f"No PDB files below {args.input_dir}")
    if args.main_output.exists() or args.extra_output.exists():
        raise SystemExit("Refusing to overwrite an existing output")
    main_headers = read_header(args.main_template)
    extra_headers = read_header(args.extra_template)
    for headers in (main_headers, extra_headers):
        if headers[0] != "pdb_file":
            raise SystemExit("Distance templates must begin with pdb_file")
    configure(main_headers[1:])
    main_rows = write_table(paths, main_headers, args.main_output, args.chain, args.workers)
    preserve_template_ca_values(args.main_template, args.main_output)
    configure(extra_headers[1:])
    extra_rows = write_table(paths, extra_headers, args.extra_output, args.chain, args.workers)
    preserve_template_ca_values(args.extra_template, args.extra_output)
    if main_rows != extra_rows:
        raise SystemExit("Main and extra tables have different row counts")
    print(f"Wrote {main_rows} rows to {args.main_output} and {args.extra_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
