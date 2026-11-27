"""Shared atom-selection rules for residue-distance calculations."""

from __future__ import annotations


# Backbone atoms are excluded from the historical ``shortest_*`` distance
# definition used by the vanilla distance tables. OXT is included because it
# is a terminal backbone atom, not a distal/side-chain atom.
BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})


def is_side_chain_non_hydrogen_atom(atom_name: str, element: str) -> bool:
    """Return whether an atom belongs to the legacy shortest-distance set.

    The rule is all non-hydrogen atoms except backbone ``N``, ``CA``, ``C``,
    ``O``, and terminal ``OXT``. Keeping the element check here also excludes
    deuterium in the unlikely event it is present in an input structure.
    """

    return (
        element.strip().upper() not in {"H", "D"}
        and atom_name.strip().upper() not in BACKBONE_ATOMS
    )
