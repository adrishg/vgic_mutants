from pathlib import Path

import numpy as np

from scripts.cav12_distance_generation import generate_cav12_distances as cav12
from scripts.kv21_distance_generation import generate_kv21_distance_shard as kv21
from scripts.nav15_distance_generation import generate_nav15_ifm_distances as nav15
from shared.atom_selection import BACKBONE_ATOMS, is_side_chain_non_hydrogen_atom


def _atom_line(serial: int, name: str, residue: str, number: int, xyz: tuple[float, float, float]) -> str:
    x, y, z = xyz
    element = name.lstrip("0123456789")[0]
    return (
        f"ATOM  {serial:5d} {name:<4}{residue:>4} A{number:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           {element:>2}\n"
    )


def _write_pair(path: Path, first: tuple[str, int], second: tuple[str, int]) -> None:
    lines = []
    serial = 1
    for residue, number, offset in (
        (first[0], first[1], 0.0),
        (second[0], second[1], 1.0),
    ):
        # Backbone atoms are close enough to win under the broken rule. The
        # distal atoms are deliberately 6.85 Å apart.
        for atom, xyz in (
            ("N", (offset, 0.0, 0.0)),
            ("CA", (offset, 0.0, 0.1)),
            ("C", (offset, 0.0, 0.2)),
            ("O", (offset, 0.0, 0.3)),
            ("OXT", (offset, 0.0, 0.4)),
        ):
            lines.append(_atom_line(serial, atom, residue, number, xyz))
            serial += 1
        distal = (0.0, 0.0, 10.0) if offset == 0.0 else (0.0, 0.0, 16.85)
        lines.append(_atom_line(serial, "CB", residue, number, distal))
        serial += 1
    path.write_text("".join(lines))


def test_shortest_distance_rule_excludes_backbone_and_deuterium():
    assert BACKBONE_ATOMS == {"N", "CA", "C", "O", "OXT"}
    assert is_side_chain_non_hydrogen_atom("CB", "C")
    assert not is_side_chain_non_hydrogen_atom("N", "N")
    assert not is_side_chain_non_hydrogen_atom("CA", "C")
    assert not is_side_chain_non_hydrogen_atom("OXT", "O")
    assert not is_side_chain_non_hydrogen_atom("HD1", "D")


def test_all_three_generators_use_side_chain_distal_atoms(tmp_path):
    cav_path = tmp_path / "cav.pdb"
    _write_pair(cav_path, ("ARG", 406), ("ASP", 1533))
    cav_heavy, cav_ca = cav12.parse_pdb(cav_path, "A")

    nav_path = tmp_path / "nav.pdb"
    _write_pair(nav_path, ("PHE", 1170), ("ASN", 1343))
    nav_heavy, nav_ca = nav15.parse_pdb(nav_path, "A")

    kv_path = tmp_path / "kv.pdb"
    _write_pair(kv_path, ("ARG", 406), ("ASP", 1533))
    kv_heavy, kv_ca = kv21.parse_pdb(kv_path)

    for heavy, ca, first, second in (
        (cav_heavy, cav_ca, ("ARG", 406), ("ASP", 1533)),
        (nav_heavy, nav_ca, ("PHE", 1170), ("ASN", 1343)),
    ):
        assert len(heavy[first]) == 1
        assert len(heavy[second]) == 1
        assert np.isclose(cav12.minimum_distance(heavy[first], heavy[second]), 6.85)
        assert first in ca and second in ca

    first = ("A", "ARG", 406)
    second = ("A", "ASP", 1533)
    assert len(kv_heavy[first]) == 1
    assert len(kv_heavy[second]) == 1
    assert np.isclose(kv21.minimum_distance(kv_heavy[first], kv_heavy[second]), 6.85)
    assert first in kv_ca and second in kv_ca
