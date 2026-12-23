"""
Sidechain reconstruction and rotation utilities.
"""

import logging

import biotite.structure as struc
import biotite.structure.info as struc_info
import numpy as np

from synth_pdb.geometry._numba import njit
from synth_pdb.geometry.superposition import superimpose_biotite

logger = logging.getLogger(__name__)


# Atoms fixed by the backbone build, which side-chain reconstruction must not move.
BACKBONE_ATOM_NAMES = frozenset(
    {"N", "CA", "C", "O", "OXT", "H", "H1", "H2", "H3", "HXT", "HA", "HA2", "HA3"}
)


@njit
def rotate_points(
    points: np.ndarray, axis_p1: np.ndarray, axis_p2: np.ndarray, angle_deg: float
) -> np.ndarray:
    """Rotate points about an axis defined by two points."""
    # Translate to origin
    v = (axis_p2 - axis_p1).astype(np.float64)
    v_norm = np.sqrt(np.sum(v**2))
    if v_norm > 0:
        v = v / v_norm

    # Rodriguez rotation formula or similar
    angle_rad = np.deg2rad(angle_deg)
    c, s = np.cos(angle_rad), np.sin(angle_rad)

    # Pre-allocate for JIT efficiency and type stability
    n_points = points.shape[0]
    result = np.zeros((n_points, 3), dtype=np.float64)

    for i in range(n_points):
        p = points[i]
        px = p.astype(np.float64) - axis_p1.astype(np.float64)

        # Project px onto v
        proj = np.sum(px * v) * v
        perp = px - proj

        # Rotate perp component
        w = np.cross(v, perp)
        rotated_perp = perp * c + w * s

        result[i] = proj + rotated_perp + axis_p1.astype(np.float64)
    return result


def _downstream_atoms(template: struc.AtomArray, pivot: int, anchor: int) -> np.ndarray:
    """Return indices of atoms on the ``pivot`` side of the ``anchor``-``pivot`` bond.

    The search walks the template's bond graph starting at ``pivot`` and never
    crosses back through ``anchor``, so it collects exactly the atoms (including
    hydrogens) that move when the dihedral about that bond is changed.
    """
    bonds = template.bonds
    if bonds is None:
        return np.array([], dtype=int)
    seen = {anchor, pivot}
    stack = [pivot]
    moving: list[int] = []
    while stack:
        current = stack.pop()
        partners, _ = bonds.get_bonds(current)
        for raw_partner in partners:
            partner = int(raw_partner)
            if partner not in seen:
                seen.add(partner)
                moving.append(partner)
                stack.append(partner)
    return np.array(moving, dtype=int)


def apply_rotamer_chis(
    template: struc.AtomArray,
    rotamer: dict[str, float | list[float]],
    res_name: str,
) -> None:
    """Set every chi angle given in ``rotamer`` on a single-residue template, in place.

    EDUCATIONAL NOTE - Building a side chain chi by chi:
    A rotamer is a combination of side-chain dihedrals (chi1, chi2, ...). Each chi
    is a rotation about one side-chain bond (CA-CB for chi1, CB-CG for chi2, ...).
    Rotating about that bond moves only the atoms further out along the chain, so
    the angles are applied from chi1 outwards; earlier chis are unaffected by
    later rotations. Setting only chi1 would leave chi2+ at whatever the ideal
    template happened to contain, which need not be a real rotamer.

    Args:
        template: Single-residue AtomArray with a bond list (e.g. from
            ``biotite.structure.info.residue``). Coordinates are modified in place.
        rotamer: Mapping such as ``{"chi1": [-60.0], "chi2": [180.0], "prob": 0.7}``.
        res_name: Standard three-letter residue name used to look up chi definitions.
    """
    from synth_pdb.data import AMINO_ACID_CHI_DEFINITIONS

    for chi_def in AMINO_ACID_CHI_DEFINITIONS.get(res_name, []):
        chi_name = str(chi_def["name"])
        if chi_name not in rotamer:
            continue
        target_val = rotamer[chi_name]
        target = float(target_val[0] if isinstance(target_val, list) else target_val)

        idx = []
        for atom_name in chi_def["atoms"]:
            hits = np.where(template.atom_name == atom_name)[0]
            if len(hits) == 0:
                break
            idx.append(int(hits[0]))
        if len(idx) != 4:
            continue

        a, b, c, d = (template.coord[i] for i in idx)
        current = float(np.rad2deg(struc.dihedral(a, b, c, d)))
        delta = target - current
        moving = _downstream_atoms(template, pivot=idx[2], anchor=idx[1])
        if len(moving) == 0:
            continue
        template.coord[moving] = rotate_points(
            template.coord[moving].astype(np.float64),
            template.coord[idx[1]].astype(np.float64),
            template.coord[idx[2]].astype(np.float64),
            delta,
        )


def reconstruct_sidechain(
    peptide: struc.AtomArray,
    res_id: int,
    rotamer: dict[str, float | list[float]],
    res_name: str | None = None,
    chain_id: str | None = None,
) -> None:
    """Reconstructs the sidechain of a specific residue in the peptide using the provided rotamer angles.

    Updates side-chain coordinates in place. Backbone atoms (``BACKBONE_ATOM_NAMES``,
    including the carbonyl O and amide H placed in the peptide plane) are left
    unchanged. Pass ``chain_id`` when residue numbers repeat across chains.
    """
    # 1. Isolate the residue atoms
    mask = peptide.res_id == res_id
    if chain_id is not None:
        mask &= peptide.chain_id == chain_id
    if not np.any(mask):
        raise ValueError(f"Residue {res_id} not found in structure.")

    res_atoms_indices = np.where(mask)[0]

    # Get backbone atoms as reference
    try:
        n_idx = np.where(mask & (peptide.atom_name == "N"))[0][0]
        ca_idx = np.where(mask & (peptide.atom_name == "CA"))[0][0]
        c_idx = np.where(mask & (peptide.atom_name == "C"))[0][0]
    except IndexError:
        logger.warning(
            "Residue %s missing backbone atoms (N, CA, C). Cannot reconstruct sidechain.",
            res_id,
        )
        return

    if res_name is None:
        res_name = peptide.res_name[ca_idx]

    # Get standard template
    try:
        ref_res_template = struc_info.residue(res_name).copy()  # type: ignore
    except KeyError:
        logger.warning("Unknown residue %s, cannot reconstruct.", res_name)
        return

    if "chi1" not in rotamer:
        return

    # Basic rigid body alignment of the whole template to the backbone

    mob_n = ref_res_template[ref_res_template.atom_name == "N"]
    mob_ca = ref_res_template[ref_res_template.atom_name == "CA"]
    mob_c = ref_res_template[ref_res_template.atom_name == "C"]

    if len(mob_n) == 0 or len(mob_ca) == 0 or len(mob_c) == 0:
        return

    mobile_bb = struc.array([mob_n[0], mob_ca[0], mob_c[0]])
    target_bb = struc.array([peptide[n_idx], peptide[ca_idx], peptide[c_idx]])

    _, transformation = superimpose_biotite(target_bb, mobile_bb)
    ref_res_template.coord = transformation.apply(ref_res_template.coord)

    # 2. Apply all chi rotations defined by the rotamer (chi1, chi2, ...)
    apply_rotamer_chis(ref_res_template, rotamer, res_name)

    # Update side-chain coordinates only; the backbone is already in place.
    for i in res_atoms_indices:
        atom_name = peptide.atom_name[i]
        if atom_name in BACKBONE_ATOM_NAMES:
            continue
        temp_idx = np.where(ref_res_template.atom_name == atom_name)[0]
        if len(temp_idx) > 0:
            peptide.coord[i] = ref_res_template.coord[temp_idx[0]]
