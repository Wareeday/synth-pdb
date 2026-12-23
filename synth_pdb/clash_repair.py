"""Re-pick side-chain rotamers that collide with the rest of a freshly built chain.

EDUCATIONAL NOTE - Why a repair pass is needed:
------------------------------------------------
The generator builds a chain one residue at a time and draws each side chain's
rotamer at random (weighted by library probability). When a residue is placed,
the residues after it do not exist yet, so nothing stops two side chains from
landing on top of each other. In an alpha helix, residues i and i+4 sit one
turn apart, and a long side chain such as tryptophan can fold back onto the
previous turn: synth-pdb 2.2.0 built ACDEFGHIKLMNPQRSTVWY with a steric clash
for 14 of 20 seeds, most often a Trp ring hydrogen 0.4 A from Arg CB.

This pass looks for side-chain atoms that overlap other residues and re-draws
only those residues' rotamers, from the same backbone-dependent rotamer set the
validator checks against, using the generator's seeded RNG. Residues without
clashes keep the rotamer they were given, so the rotamer distribution only
changes where a draw was physically impossible.
"""

from __future__ import annotations

import logging
import random
from typing import Any

import biotite.structure as struc
import numpy as np

from .data import BACKBONE_DEPENDENT_ROTAMER_LIBRARY, ROTAMER_LIBRARY, rotamer_backbone_class
from .geometry.sidechain import BACKBONE_ATOM_NAMES, reconstruct_sidechain

logger = logging.getLogger(__name__)

# Closest allowed distance (A) between a side-chain atom and an atom of another
# residue. Heavy-atom pairs this close overlap badly (a C-C van der Waals
# contact is ~3.4 A, and the closest normal non-bonded contacts are ~2.6 A);
# hydrogens are allowed closer because they are small and often H-bond.
HEAVY_ATOM_CLASH_DISTANCE = 2.2
HYDROGEN_CLASH_DISTANCE = 1.5

# Only residues whose CA lies within this distance can touch a side chain.
_NEIGHBOR_CA_CUTOFF = 16.0
_MAX_ROUNDS = 3


def _phi_degrees(
    chain: struc.AtomArray, idx: dict[tuple[str, int, str], int], key: Any
) -> float | None:
    chain_id, res_id = key
    try:
        c_prev = chain.coord[idx[(chain_id, res_id - 1, "C")]]
        n = chain.coord[idx[(chain_id, res_id, "N")]]
        ca = chain.coord[idx[(chain_id, res_id, "CA")]]
        c = chain.coord[idx[(chain_id, res_id, "C")]]
    except KeyError:
        return None
    return float(np.degrees(struc.dihedral(c_prev, n, ca, c)))


def _rotamer_options(res_name: str, phi: float | None) -> list[dict[str, Any]]:
    """Rotamers the validator accepts for this residue's backbone.

    Mirrors ``PDBValidator.validate_side_chain_rotamers``: the alpha or beta set
    by phi, and either set when phi is undefined (the N-terminal residue).
    """
    library = BACKBONE_DEPENDENT_ROTAMER_LIBRARY.get(res_name, {})
    backbone_class = rotamer_backbone_class(phi)
    if backbone_class is None and library:
        return [rot for cls in ("alpha", "beta") for rot in library.get(cls, [])]
    if backbone_class in library:
        return list(library[backbone_class])
    return list(ROTAMER_LIBRARY.get(res_name, []))


def _clash_count(
    peptide: struc.AtomArray,
    moving: np.ndarray,
    others: np.ndarray,
    is_h: np.ndarray,
    is_sg: np.ndarray,
) -> int:
    """Count side-chain atoms in ``moving`` that overlap atoms in ``others``."""
    if len(moving) == 0 or len(others) == 0:
        return 0
    diff = peptide.coord[moving][:, None, :] - peptide.coord[others][None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    hydrogen_pair = is_h[moving][:, None] | is_h[others][None, :]
    limit = np.where(hydrogen_pair, HYDROGEN_CLASH_DISTANCE, HEAVY_ATOM_CLASH_DISTANCE)
    # Cysteine SG pairs may be about to form a disulfide (2.03 A).
    disulfide_pair = is_sg[moving][:, None] & is_sg[others][None, :]
    return int(np.sum((dist < limit) & ~disulfide_pair))


def resolve_sidechain_clashes(peptide: struc.AtomArray, rng: random.Random) -> int:
    """Re-draw rotamers for side chains that overlap other residues, in place.

    Args:
        peptide: Built structure (all chains); coordinates are updated in place.
        rng: The generator's seeded RNG, so the result is reproducible.

    Returns:
        Number of side-chain overlaps left after repair (0 when all were resolved).
    """
    if peptide.array_length() == 0:
        return 0

    names = peptide.atom_name
    is_h = peptide.element == "H"
    is_sg = names == "SG"
    is_sidechain = ~np.isin(names, list(BACKBONE_ATOM_NAMES))

    idx = {
        (str(c), int(r), str(a)): i
        for i, (c, r, a) in enumerate(zip(peptide.chain_id, peptide.res_id, names, strict=True))
    }
    residue_keys = list(
        dict.fromkeys(zip(peptide.chain_id.tolist(), peptide.res_id.tolist(), strict=True))
    )
    residue_atoms = {
        key: np.where((peptide.chain_id == key[0]) & (peptide.res_id == key[1]))[0]
        for key in residue_keys
    }
    ca_coord = {
        key: peptide.coord[idx[(key[0], key[1], "CA")]]
        for key in residue_keys
        if (key[0], key[1], "CA") in idx
    }

    ca_keys = list(ca_coord)
    ca_xyz = np.array([ca_coord[k] for k in ca_keys])
    ca_pos = {k: i for i, k in enumerate(ca_keys)}

    # Residues we can re-draw: L-amino acids with a rotamer set (not GLY/ALA, not D-forms).
    candidates: dict[Any, dict[str, Any]] = {}
    for key in residue_keys:
        atoms = residue_atoms[key]
        res_name = str(peptide.res_name[atoms[0]])
        if key not in ca_coord or (
            res_name not in BACKBONE_DEPENDENT_ROTAMER_LIBRARY and res_name not in ROTAMER_LIBRARY
        ):
            continue
        options = _rotamer_options(res_name, _phi_degrees(peptide, idx, key))
        if not options:
            continue
        near = np.linalg.norm(ca_xyz - ca_xyz[ca_pos[key]], axis=1) < _NEIGHBOR_CA_CUTOFF
        neighbours = [ca_keys[j] for j in np.where(near)[0] if ca_keys[j] != key]
        others = (
            np.concatenate([residue_atoms[o] for o in neighbours])
            if neighbours
            else np.array([], int)
        )
        candidates[key] = {
            "res_name": res_name,
            "options": options,
            "moving": atoms[is_sidechain[atoms]],
            "others": others,
        }

    def clashes(key: Any) -> int:
        c = candidates[key]
        return _clash_count(peptide, c["moving"], c["others"], is_h, is_sg)

    remaining = 0
    for _round in range(_MAX_ROUNDS):
        clashing = [key for key in candidates if clashes(key) > 0]
        if not clashing:
            return 0
        for key in clashing:
            if clashes(key) == 0:  # fixed when a partner was re-drawn
                continue
            c = candidates[key]
            # Try rotamers in probability-weighted random order (sampling without
            # replacement) and keep the first that fits. The kept rotamer is then
            # distributed by library probability among the clash-free ones, as if
            # all had been scored, but usually after one or two tries.
            pool = list(c["options"])
            scored = []
            chosen = None
            while pool:
                weights = [float(opt.get("prob", 0.0)) or 1e-6 for opt in pool]
                option = pool.pop(rng.choices(range(len(pool)), weights=weights, k=1)[0])
                reconstruct_sidechain(peptide, key[1], option, c["res_name"], chain_id=key[0])
                n_clash = clashes(key)
                if n_clash == 0:
                    chosen = option
                    break
                scored.append((n_clash, option))
            if chosen is None:
                # Nothing fits: keep the rotamer with the fewest overlaps.
                chosen = min(scored, key=lambda s: (s[0], -float(s[1].get("prob", 0.0))))[1]
                reconstruct_sidechain(peptide, key[1], chosen, c["res_name"], chain_id=key[0])
        remaining = sum(clashes(key) for key in candidates)

    if remaining:
        logger.debug("Side-chain clash repair left %s overlapping atom pairs.", remaining)
    return remaining
