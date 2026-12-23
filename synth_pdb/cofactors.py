"""Cofactor and Metal Ion Coordination Module.

THE "AI TRINITY" PHASE 15: Inorganic Coordination.

Biological proteins aren't just chains of amino acids; they often require
inorganic "cofactors" or metal ions to function. Zinc (Zn2+) is one of
the most common, found in "Zinc Finger" motifs where it stabilizes the
fold by coordinating with Cysteine (C) and Histidine (H) residues.

Educational Note - Coordination Chemistry:
------------------------------------------
1. Ligands: The atoms that donate electrons to the metal (e.g., Cys Sulfur, His Nitrogen).
2. Coordination Number: The number of ligands (Zinc is usually 4 - Tetrahedral).
3. Geometric Centroid: The ideal position for the metal is the center of its ligands.

This module automatically detects these motifs and inserts the appropriate ions.
"""

import logging

import biotite.structure as struc
import numpy as np

logger = logging.getLogger(__name__)


def find_metal_binding_sites(
    structure: struc.AtomArray, distance_threshold: float = 20.0
) -> list[dict]:
    """Scans the structure for clusters of residues that could coordinate a metal ion.

    Args:
        structure: Biotite AtomArray.
        distance_threshold: Max distance between any two coordinating atoms in a cluster.

    Returns:
        List[Dict]: A list of detected sites, each with 'type' and 'ligand_indices'.

    """
    logger.info("Scanning for metal binding motifs (Zinc Fingers)...")

    # Standard ligands for Zinc
    # CYS (SG), HIS (NE2 or ND1) - including HID/HIE/HIP variants
    ligand_mask = ((structure.res_name == "CYS") & (structure.atom_name == "SG")) | (
        (np.isin(structure.res_name, ["HIS", "HID", "HIE", "HIP"]))
        & ((structure.atom_name == "NE2") | (structure.atom_name == "ND1"))
    )

    candidate_indices = np.where(ligand_mask)[0]
    if len(candidate_indices) < 3:
        return []

    candidate_coords = structure.coord[candidate_indices]
    sites = []
    assigned_residues: set[tuple[str, int]] = set()

    # -- Iterative Motif Detection (Tightest-Cluster First) ------------------
    # Unlike a simple greedy search which might pick arbitrary nearby atoms,
    # we iteratively identify the "best" coordination sites.
    #
    # The algorithm:
    # 1. For each unassigned ligand, find all neighbors within threshold.
    # 2. If 4+ ligands are found, calculate the 'spread' (average pair-wise
    #    distance) of the tightest sub-group of 4.
    # 3. Identify the cluster with the global minimum spread across the whole protein.
    # 4. 'Commit' that cluster as a site and mark the entire RESIDUE as assigned.
    # 5. Repeat until no more 4-ligand clusters can be formed.
    while True:
        best_cluster = None
        min_spread = float("inf")

        # Outer loop: Evaluate every possible ligand as a potential cluster 'seed'
        for i in range(len(candidate_indices)):
            idx_i = candidate_indices[i]
            c_id_i = structure.chain_id[idx_i]
            r_id_i = structure.res_id[idx_i]

            # Skip if this residue was already claimed by a previous site
            if (c_id_i, r_id_i) in assigned_residues:
                continue

            # Calculate distances from this seed to all other candidate ligands
            diffs = candidate_coords - candidate_coords[i]
            dists = np.sqrt(np.sum(diffs**2, axis=-1))

            # Filter unassigned neighbors that fall within the threshold
            neighbor_mask = dists < distance_threshold

            # UNIQUE RESIDUE SELECTION:
            # To avoid false positives (e.g. counting NE2 and ND1 of the same HIS),
            # we must ensure each ligand comes from a unique residue.
            # We map (chain, res_id) -> (distance, candidate_index)
            res_to_best_atom: dict[tuple[str, int], tuple[float, int]] = {}
            for j in range(len(candidate_indices)):
                idx_j = candidate_indices[j]
                c_id_j = structure.chain_id[idx_j]
                r_id_j = structure.res_id[idx_j]
                rid = (c_id_j, r_id_j)

                if neighbor_mask[j] and rid not in assigned_residues:
                    d = float(dists[j])
                    if rid not in res_to_best_atom or d < res_to_best_atom[rid][0]:
                        res_to_best_atom[rid] = (d, j)

            # Zinc Fingers traditionally coordinate with exactly 4 ligands (Cys4 or Cys2His2)
            if len(res_to_best_atom) >= 4:
                # EDUCATIONAL NOTE: Local Optimization
                # We sort residues by distance and take the 4 closest to the seed
                sorted_rids = sorted(res_to_best_atom.keys(), key=lambda r: res_to_best_atom[r][0])
                cluster_indices = [res_to_best_atom[rid][1] for rid in sorted_rids[:4]]

                # EDUCATIONAL NOTE: Geometric Realism
                # We calculate 'spread' as the average distance between ALL atoms in the group.
                # This prevents picking a string of atoms that happen to be near the threshold
                # but are far from each other.
                cluster_coords = candidate_coords[cluster_indices]
                spread = 0.0
                count = 0
                for ci in range(4):
                    for cj in range(ci + 1, 4):
                        spread += float(np.linalg.norm(cluster_coords[ci] - cluster_coords[cj]))
                        count += 1
                avg_spread = float(spread / count)

                # Track the tightest cluster found in this iteration
                if avg_spread < min_spread:
                    min_spread = avg_spread
                    best_cluster = [candidate_indices[idx] for idx in cluster_indices]

        # If a valid cluster was found, register it and continue scanning
        if best_cluster:
            sites.append({"type": "ZN", "ligand_indices": best_cluster})
            for idx in best_cluster:
                assigned_residues.add((structure.chain_id[idx], structure.res_id[idx]))
        else:
            # Termination condition: No more unassigned groups of 4 found
            break

    if sites:
        logger.info("Found %s potential metal binding sites.", len(sites))
    return sites


# EDUCATIONAL NOTE - Where to put the ion before minimization:
# In a real zinc finger the ion sits between its four ligands, about 2.0-2.3 A
# from each. Before minimization, though, the ligands found by
# find_metal_binding_sites can be up to 40 A apart, and their centroid can fall
# anywhere, including on top of the backbone (0.2-0.5 A from an N or C atom in
# some seeds). The ion is therefore placed at the centroid only if no other atom
# is within ION_MIN_CLEARANCE; otherwise at the nearest clear point. Minimization
# then pulls the ligands onto it.
ION_MIN_CLEARANCE = 2.6  # A; closest allowed non-ligand atom
_SEARCH_RADII = np.arange(0.5, 10.01, 0.5)  # A; shells searched around the centroid


def _sphere_directions(count: int = 96) -> np.ndarray:
    """Evenly spread unit vectors (Fibonacci sphere), deterministic."""
    k = np.arange(count) + 0.5
    polar = np.arccos(1 - 2 * k / count)
    azimuth = np.pi * (1 + 5**0.5) * k
    return np.column_stack(
        [np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)]
    )


def _clear_ion_position(
    structure: struc.AtomArray, ligand_indices: list[int], centroid: np.ndarray
) -> np.ndarray:
    """Return the point nearest the centroid that keeps clear of non-ligand atoms.

    Args:
        structure: Structure the ion is added to.
        ligand_indices: Indices of the coordinating atoms, which may be closer.
        centroid: Centroid of the ligand atoms.

    Returns:
        The centroid if every other atom is at least ``ION_MIN_CLEARANCE`` away;
        otherwise the clearest point on the first shell around it that has a
        clear point, or the clearest point searched if none is fully clear.

    """
    others = np.delete(structure.coord, ligand_indices, axis=0)
    if len(others) == 0:
        return centroid

    def clearance(points: np.ndarray) -> np.ndarray:
        gaps: np.ndarray = np.linalg.norm(points[:, None] - others[None], axis=2).min(axis=1)
        return gaps

    if clearance(centroid[None])[0] >= ION_MIN_CLEARANCE:
        return centroid
    directions = _sphere_directions()
    best, best_gap = centroid, clearance(centroid[None])[0]
    for radius in _SEARCH_RADII:
        points = centroid + radius * directions
        gaps = clearance(points)
        k = int(np.argmax(gaps))
        if gaps[k] >= ION_MIN_CLEARANCE:
            chosen: np.ndarray = points[k]
            return chosen
        if gaps[k] > best_gap:
            best, best_gap = points[k], gaps[k]
    return best


def add_metal_ion(structure: struc.AtomArray, site: dict) -> struc.AtomArray:
    """Adds a metal ion (HETATM) to the structure at the centroid of its ligands.

    If another atom lies within ``ION_MIN_CLEARANCE`` of the centroid, the ion is
    moved to the nearest point that is clear (see ``_clear_ion_position``).

    Args:
        structure: Original AtomArray.
        site: Identification of the site (from find_metal_binding_sites).

    Returns:
        struc.AtomArray: New AtomArray with the ion appended.

    """
    ion_type = site["type"]
    ligand_indices = site["ligand_indices"]

    # Calculate Centroid
    ligand_coords = structure.coord[ligand_indices]
    centroid = _clear_ion_position(structure, ligand_indices, np.mean(ligand_coords, axis=0))

    # Create the Ion Atom
    ion: struc.AtomArray = struc.AtomArray(1)
    ion.res_name = np.array([ion_type])
    ion.atom_name = np.array([ion_type])
    ion.element = np.array([ion_type])  # "ZN" not "Z" for Zinc
    ion.coord = np.array([centroid])  # type: ignore[assignment]

    # Metadata
    # Pick a residue ID higher than existing
    max_res_id = np.max(structure.res_id)
    ion.res_id = np.array([max_res_id + 1])
    ion.chain_id = np.array([structure.chain_id[0]])
    ion.hetero = np.array([True])  # type: ignore[assignment]

    logger.info("Injected %s ion at coordinated site %s.", ion_type, centroid)

    return structure + ion
