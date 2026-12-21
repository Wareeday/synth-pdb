# EDUCATIONAL OVERVIEW - How Synthetic Protein Generation Works:
# -----------------------------------------------------------
# 1. Sequence Resolution: Determine the amino acid string (e.g., "ALA-GLY-SER").
#    - Sequences can be single chains or multiple chains (separated by ':').
#    - Natural protein sequences often have specific frequencies of amino acids.
# 2. Backbone Generation: Place N-CA-C-O atoms for each residue.
#    - Geometrically constructing the chain using Bond Lengths and Angles.
#    - Setting Dihedral Angles (Phi/Psi) to define secondary structure (Helix/Sheet).
#    - The NeRF algorithm (Natural Extension Reference Frame) is used for stability.
# 3. Side-Chain Placement: Add side-chain atoms (CB, CG...) based on Rotamer Libraries.
#    - Backbone-dependent rotamer libraries (Dunbrack) provide realistic conformations.
#    - Rotation about Chi angles is performed using Rodrigues' rotation formula.
# 4. Refinement (Optional):
#    - Packing: Optimize rotamers via Monte Carlo to avoid steric clashes.
#    - Physics: Use OpenMM to minimize the potential energy of the assembly.
# 5. Metadata: Fill in B-factors and Occupancy.
#    - X-ray: Represents thermal motion (temperature factors).
#    - NMR: Often used to represent local ensemble flexibility or Order Parameters (S2).

# BIOPHYSICAL PRINCIPLES:
# ----------------------
# 1. Geometry: Bond lengths and angles are drawn from Engh & Huber (1991) standards.
# 2. Conformation: Phi/Psi angles determine the secondary structure (Helix, Sheet, Coil).
# 3. Side Chains: Rotamer libraries ensure side chain atoms are placed in low-energy states.
# 4. Solvation: Water molecules are added to simulate the biological environment.
# 5. Dynamics: B-factors and occupancies reflect the thermal motion and flexibility.
# 6. Stereochemistry: L-amino acids are the standard, but D-amino acids are supported for special peptides.
# 7. Connectivity: Disulfide bonds and cyclization are handled via CONECT and SSBOND records.
# 8. Forcefields: OpenMM provides the physics engine for energy minimization and MD equilibration.
# 9. Formats: Polyglot support for PDB, mmCIF, and BinaryCIF enables massive protein simulation.
# 10. Education: The code serves as a textbook for computational structural biology.
# - The Peptide Bond: A planar, trans-configured amide bond connecting residues.
# - The Ramachandran Plot: The conformational landscape defined by Phi and Psi angles.
# - Secondary Structure: Regular patterns of H-bonding (Helices, Sheets, Turns).
# - The Structural Interactome: Multi-chain assemblies that form functional machines.
# - Chiral Mirroring: Generating D-amino acids as reflections of standard L-isomers.

# Re-export for backward compatibility with tests
import functools
import io
import logging
import os
import random
import tempfile
from typing import Any, cast

import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import numpy as np
from biotite.structure.io.pdbx import BinaryCIFFile, CIFFile, get_structure, set_structure

from . import biophysics  # New Module
from .batch_generator import BatchedGenerator
from .data import (
    ALL_VALID_AMINO_ACIDS,
    AMINO_ACID_FREQUENCIES,
    ANGLE_C_N_CA,
    ANGLE_CA_C_N,
    ANGLE_CA_C_O,
    ANGLE_N_CA_C,
    BACKBONE_DEPENDENT_ROTAMER_LIBRARY,
    BETA_TURN_TYPES,
    BOND_LENGTH_C_N,
    BOND_LENGTH_C_O,
    BOND_LENGTH_CA_C,
    BOND_LENGTH_N_CA,
    BOND_LENGTH_N_H,
    L_TO_D_MAPPING,
    NON_STANDARD_RESIDUES,
    ONE_TO_THREE_LETTER_CODE,
    RAMACHANDRAN_PRESETS,
    RAMACHANDRAN_REGIONS,
    ROTAMER_LIBRARY,
    SSBOND_ANNOTATION_MAX,
    SSBOND_MIN_SEPARATION,
    STANDARD_AMINO_ACIDS,
    proline_compatible_phi,
    proline_kink_psi,
    rotamer_backbone_class,
)
from .geometry import (
    place_peptide_plane_atoms,
    position_atom_3d_from_internal_coords,
)
from .geometry.sidechain import apply_rotamer_chis
from .geometry.superposition import superimpose_biotite
from .clash_repair import resolve_sidechain_clashes
from .packing import optimize_sidechains as run_optimization
from .pdb_utils import (
    assemble_pdb_content,
    extract_atomic_content,
)
from .physics import EnergyMinimizer, InvalidDisulfideError
from .relaxation import predict_order_parameters

# Global cache for residue templates to prevent repeated expensive calls to
# struc.info.residue(), which parses internal XML/CIF databases on every call.
_RESIDUE_TEMPLATE_CACHE: dict[str, struc.AtomArray] = {}

# Used in _build_peptide_chain to orient the first residue's C atom
ANGLE_N_CA_C_RAD = np.deg2rad(ANGLE_N_CA_C)

# Ideal Omega for trans peptide bond
OMEGA_TRANS = 180.0
OMEGA_VARIATION = 4.0  # degrees - adds thermal fluctuation to peptide bond

logger = logging.getLogger(__name__)


# This constant is used in test_generator.py for coordinate calculations.
CA_DISTANCE = 3.8  # Approximate C-alpha to C-alpha distance in Angstroms for a linear chain


def _calculate_bfactor(
    atom_name: str,
    residue_number: int,
    total_residues: int,
    residue_name: str,
    s2: float = 0.85,
    rng: random.Random | None = None,
) -> float:
    r"""Calculate realistic B-factor (temperature factor) derived from Order Parameter (S2).

    EDUCATIONAL NOTE - B-factors (Temperature Factors):
    ===================================================
    B-factors represent atomic displacement due to thermal motion and static disorder.
    They are measured in A^2 (square Angstroms) and indicate atomic mobility.

    Physical Interpretation:
    - B = 8pi^2<u^2> where <u^2> is mean square displacement
    - Higher B-factor = more mobile/flexible atom
    - Lower B-factor = more rigid/constrained atom

    Typical Patterns in Real Protein Structures:
    1. Backbone vs Side Chains:
       - Backbone atoms (N, CA, C, O): 15-25 A^2 (constrained by peptide bonds)
       - Side chain atoms (CB, CG, etc.): 20-35 A^2 (more conformational freedom)

    2. Position Along Chain:
       In this synthetic generator, we simulate B-factors that follow these
       universal patterns of rigidity vs. flexibility.
       - Core residues: 10-20 A^2 (buried, constrained)
       - Terminal residues: 30-50 A^2 ("terminal fraying" - fewer constraints)

    3. Residue-Specific Effects:
       - Glycine: Higher (no side chain constraints, more flexible)
       - Proline: Lower (cyclic structure, rigid backbone)

    For Linear Peptides (our case):
    - No folding/packing, so all residues are "surface-like"
    - Terminal fraying effect is prominent
    - Backbone still more rigid than side chains

    4. NMR Perspective (Order Parameters):
       For NMR structures, the "B-factor" column is often repurposed.
       - It can store RMSD across the ensemble.
       - It can also represent the Order Parameter ($S^2$).
       - $S^2$ (from Lipari-Szabo) measures rigidity on ps-ns timescales.
       - $S^2 = 1.0 \rightarrow$ Rigid (Low B-factor).
       - $S^2 \approx 0.5 \rightarrow$ Flexible (High B-factor).

    In this generator, we explicitly link the geometric flexibility ($S^2$)
    to the crystallographic observable ($B$), creating a unified biophysical model.

    Args:
        atom_name: Atom name (e.g., 'N', 'CA', 'CB', 'CG')
        residue_number: Residue number (1-indexed)
        total_residues: Total number of residues in chain
        residue_name: Three-letter residue code (e.g., 'ALA', 'GLY')
        s2: Lipari-Szabo Order Parameter (0.0=Random, 1.0=Rigid). Default 0.85.

    Returns:
        B-factor value in A^2, rounded to 2 decimal places

    """
    # Define backbone atoms (more rigid due to peptide bond constraints)
    backbone_atoms = {"N", "CA", "C", "O", "H", "HA"}

    # Base physics: B-factor inversely related to Order Parameter
    # Calibration:
    # S2=1.00 -> B=5.0
    # S2=0.85 -> B=20.0 (Typical Core)
    # S2=0.50 -> B=55.0 (Typical Termini/Loop)

    # Simple linear map: B = M * (1 - S2) + C
    # Delta S2 = 0.35 (0.85->0.50) -> Delta B = 35 (20->55)
    # Slope M = 35/0.35 = 100
    # B = 100 * (1 - S2) + Offset
    # Check: S2=0.85 -> B = 100*0.15 = 15. Need 20. So Offset=5.

    base_bfactor = 100.0 * (1.0 - s2) + 5.0

    # Atom type adjustments
    if atom_name not in backbone_atoms:
        base_bfactor *= 1.5  # Side chains are more mobile than backbone

    # Residue-specific adjustments
    if residue_name == "GLY":
        base_bfactor += 5.0
    elif residue_name == "PRO":
        base_bfactor -= 3.0

    # Add small random variation
    _rng: Any = rng if rng is not None else random
    random_variation = float(_rng.uniform(-2.0, 2.0))

    # Calculate final B-factor
    bfactor = base_bfactor + random_variation

    # Clamp to realistic range (5-99 A^2)
    bfactor = max(5.0, min(99.0, bfactor))

    return round(bfactor, 2)


def _calculate_occupancy(
    atom_name: str,
    residue_number: int,
    total_residues: int,
    residue_name: str,
    bfactor: float,
    rng: random.Random | None = None,
) -> float:
    """Calculate realistic occupancy for an atom (0.85-1.00)."""
    backbone_atoms = {"N", "CA", "C", "O", "H", "HA"}

    # Base occupancy
    base_occupancy = 0.98 if atom_name in backbone_atoms else 0.95

    # Terminal disorder
    dist_from_n_term = (residue_number - 1) / max(total_residues - 1, 1)
    dist_from_c_term = (total_residues - residue_number) / max(total_residues - 1, 1)
    dist_from_nearest_term = min(dist_from_n_term, dist_from_c_term)
    terminal_factor = -0.10 * (1.0 - dist_from_nearest_term)

    # Residue-specific
    residue_factor = 0.0
    if residue_name in ["GLY", "SER", "ASN", "GLN"]:
        residue_factor = -0.03
    elif residue_name in ["PRO", "TRP", "PHE"]:
        residue_factor = +0.02

    # B-factor correlation
    normalized_bfactor = (bfactor - 5.0) / 55.0
    bfactor_correlation = -0.08 * normalized_bfactor

    # Random variation
    _rng: Any = rng if rng is not None else random
    random_variation = float(_rng.uniform(-0.01, 0.01))

    # Calculate and clamp
    occupancy = (
        base_occupancy + terminal_factor + residue_factor + bfactor_correlation + random_variation
    )
    occupancy = max(0.85, min(1.00, occupancy))

    return round(occupancy, 2)


# Helper function to create a minimal PDB ATOM line
def create_atom_line(
    atom_number: int,
    atom_name: str,
    residue_name: str,
    chain_id: str,
    residue_number: int,
    x: float,
    y: float,
    z: float,
    element: str,
    alt_loc: str = "",
    insertion_code: str = "",
    temp_factor: float = 0.00,  # B-factor (temperature factor) in A^2
    occupancy: float = 1.00,  # Occupancy (fraction of molecules)
) -> str:
    """Create a PDB ATOM line.

    EDUCATIONAL NOTE - PDB ATOM Record Format:
    - temp_factor (columns 61-66): Atomic mobility/flexibility
    - occupancy (columns 55-60): Fraction of molecules with atom at this position
    See _calculate_bfactor() and _calculate_occupancy() for details.
    """
    return (
        f"ATOM  {atom_number: >5} {atom_name: <4}{alt_loc: <1}{residue_name: >3} {chain_id: <1}"
        f"{residue_number: >4}{insertion_code: <1}   "
        f"{x: >8.3f}{y: >8.3f}{z: >8.3f}{occupancy: >6.2f}{temp_factor: >6.2f}          "
        f"{element: >2}  "
    )


def _place_atom_with_dihedral(
    atom1: np.ndarray,
    atom2: np.ndarray,
    atom3: np.ndarray,
    bond_length: float,
    bond_angle: float,
    dihedral: float,
) -> np.ndarray:
    """Place a new atom using bond length, angle, and dihedral.

    Wrapper around position_atom_3d_from_internal_coords with clearer naming.
    """
    return cast(
        np.ndarray,
        position_atom_3d_from_internal_coords(
            atom1, atom2, atom3, bond_length, bond_angle, dihedral
        ),
    )


def _get_random_sequence(
    length: int, use_plausible_frequencies: bool = False, rng: random.Random | None = None
) -> list[str]:
    """Generate a random amino acid sequence of a given length.

    If `use_plausible_frequencies` is True, uses frequencies from AMINO_ACID_FREQUENCIES.
    Otherwise, uses a uniform random distribution.

    Args:
        length: Number of residues to generate.
        use_plausible_frequencies: If True, uses biological distribution.
        rng: Optional local random generator.

    Returns:
        List of 3-letter amino acid codes.
    """
    # Use global random if no local rng provided (for backward compatibility)
    _rng: Any = rng if rng is not None else random

    # Handle potential non-standard types like numpy._NoValue
    if length is None or str(length) == "<no value>":
        return []

    try:
        length_int = int(length)
    except (TypeError, ValueError):
        logger.warning(f"Invalid sequence length: {length}. Returning empty list.")
        return []

    if length_int <= 0:
        return []

    if use_plausible_frequencies:
        amino_acids = list(AMINO_ACID_FREQUENCIES.keys())
        weights = list(AMINO_ACID_FREQUENCIES.values())
        return cast(list[str], _rng.choices(amino_acids, weights=weights, k=length))
    else:
        return [str(_rng.choice(STANDARD_AMINO_ACIDS)) for _ in range(length)]


def _validate_disulfide_pairs(
    sequence: list[str], disulfides: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Check named disulfide pairs against a resolved sequence.

    Residue numbers are 1-based positions in the sequence. They are
    translated to structure residue IDs later, once terminal capping has
    settled the numbering. Every problem raises InvalidDisulfideError
    with the offending pair named, so a typo fails before any structure
    is built.
    """
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for pair in disulfides:
        try:
            first, second = pair
        except (TypeError, ValueError):
            raise InvalidDisulfideError(
                f"Invalid disulfide pair {pair!r}: expected two residue numbers, "
                "for example (6, 20)."
            ) from None
        if first == second:
            raise InvalidDisulfideError(
                f"Invalid disulfide pair {first}-{second}: a residue cannot bond to itself."
            )
        for residue in (first, second):
            if isinstance(residue, bool) or not isinstance(residue, int):
                raise InvalidDisulfideError(
                    f"Invalid disulfide pair {pair!r}: residue numbers must be "
                    f"integers, got {residue!r}."
                )
            if not 1 <= residue <= len(sequence):
                raise InvalidDisulfideError(
                    f"Invalid disulfide pair {first}-{second}: residue {residue} "
                    f"is out of range for a sequence of length {len(sequence)}."
                )
            name = sequence[residue - 1]
            # D-cysteine is supported: sequences spell it DCY or D-CYS,
            # and the physics check accepts DCY alongside CYS and CYX.
            if name not in ("CYS", "DCY", "D-CYS"):
                raise InvalidDisulfideError(
                    f"Invalid disulfide pair {first}-{second}: residue {residue} "
                    f"is {name}, not cysteine."
                )
            if residue in used:
                raise InvalidDisulfideError(
                    f"Invalid disulfide pair {first}-{second}: residue {residue} "
                    "is named in more than one disulfide pair."
                )
            used.add(residue)
        pairs.append((min(first, second), max(first, second)))
    return pairs


def _translate_disulfide_pairs(
    peptide: struc.AtomArray,
    sequence: list[str],
    disulfides: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Map named pairs from sequence positions to structure residue IDs.

    The two numberings agree for a plain chain, but capped termini shift
    them: the ACE cap takes residue ID 1 and every sequence residue moves
    up by one. Looking the pairs up by ID without this step would bond
    the wrong residues, or fail on a neighbour that is not a cysteine.
    Caps and hetero residues are skipped, so position i in the sequence
    is the i-th remaining residue in the structure.
    """
    residue_ids: list[int] = []
    seen: set[tuple[int, str]] = set()
    for res_id, res_name, hetero in zip(peptide.res_id, peptide.res_name, peptide.hetero):
        key = (int(res_id), str(res_name))
        if hetero or res_name in ("ACE", "NME") or key in seen:
            continue
        seen.add(key)
        residue_ids.append(int(res_id))
    if len(residue_ids) != len(sequence):
        raise InvalidDisulfideError(
            "Named disulfide pairs could not be matched to the built "
            f"structure: sequence has {len(sequence)} residues, structure "
            f"has {len(residue_ids)}."
        )
    return [(residue_ids[first - 1], residue_ids[second - 1]) for first, second in disulfides]


# Final SG-SG distance range for a named pair to count as formed. The
# ideal bond is about 2.03 A; 2.5 A leaves room for a strained minimized
# structure without calling sulfurs that merely sit near each other bonded.
NAMED_DISULFIDE_SG_MIN_DISTANCE = 1.5
NAMED_DISULFIDE_SG_MAX_DISTANCE = 2.5


def _sg_distance(peptide: struc.AtomArray, first: int, second: int) -> float | None:
    """Final SG-SG distance for a residue pair, or None if an SG is missing."""
    coords = []
    for residue in (first, second):
        sg = peptide[(peptide.res_id == residue) & (peptide.atom_name == "SG")]
        if len(sg) == 0:
            return None
        coords.append(np.asarray(sg[0].coord, dtype=float))
    return float(np.linalg.norm(coords[0] - coords[1]))


def _formed_named_disulfides(
    peptide: struc.AtomArray, disulfides: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Named pairs whose final SG-SG distance is a bond distance.

    SSBOND and CONECT records are written only for these pairs, so a
    structure whose sulfurs never came together does not claim a bond
    its coordinates do not have.
    """
    formed = []
    for first, second in disulfides:
        distance = _sg_distance(peptide, first, second)
        if (
            distance is not None
            and NAMED_DISULFIDE_SG_MIN_DISTANCE <= distance <= NAMED_DISULFIDE_SG_MAX_DISTANCE
        ):
            formed.append((first, second))
    return formed


def _require_named_disulfides_formed(
    peptide: struc.AtomArray,
    disulfides: list[tuple[int, int]],
    minimization_succeeded: bool,
) -> None:
    """Fail visibly when a named pair was not bonded.

    Naming a pair is an explicit request, so quietly returning a
    structure without that bond, or with SSBOND records for a bond that
    never formed, would hide the failure. The caller gets an error
    naming the pair instead, and can retry with another seed or
    conformation. An empty list names no pairs and never fails here.
    """
    if not disulfides:
        return
    pairs = ", ".join(f"{first}-{second}" for first, second in disulfides)
    if not minimization_succeeded:
        raise RuntimeError(
            f"Energy minimization failed, so the named disulfide pair(s) "
            f"{pairs} were not bonded. No structure is returned; retry "
            "with another seed or conformation."
        )
    for first, second in disulfides:
        distance = _sg_distance(peptide, first, second)
        if distance is None:
            raise RuntimeError(
                f"Named disulfide pair {first}-{second} was not bonded: "
                "an SG atom is missing from the minimized structure. "
                "No structure is returned."
            )
        if not (NAMED_DISULFIDE_SG_MIN_DISTANCE <= distance <= NAMED_DISULFIDE_SG_MAX_DISTANCE):
            raise RuntimeError(
                f"Named disulfide pair {first}-{second} was not bonded: "
                f"final SG-SG distance is {distance:.2f} A, outside the "
                f"{NAMED_DISULFIDE_SG_MIN_DISTANCE:.1f}-"
                f"{NAMED_DISULFIDE_SG_MAX_DISTANCE:.1f} A bond range. "
                "No structure is returned; retry with another seed or "
                "conformation."
            )


def _detect_disulfide_bonds(peptide: struc.AtomArray) -> list:
    """Detect potential disulfide bonds between cysteine residues.

    EDUCATIONAL NOTE - Disulfide Bond Detection:
    ============================================
    Disulfide bonds form between two cysteine (CYS) residues when their
    sulfur atoms (SG) are close enough to form a covalent S-S bond.

    Detection Criteria:
    - Both residues must be CYS
    - SG-SG distance: 2.0-2.2 A (slightly relaxed from ideal 2.0-2.1 A)
    - Only report each pair once (avoid duplicates)

    Why Distance Matters:
    - < 2.0 A: Too close (steric clash, not realistic)
    - 2.0-2.1 A: Ideal disulfide bond distance
    - 2.1-2.2 A: Acceptable (allows for flexibility)
    - > 2.2 A: Too far (no covalent bond possible)

    Biological Context:
    - Disulfides stabilize protein structure
    - Common in extracellular proteins
    - Rare in cytoplasm (reducing environment)
    - Important for protein folding and stability

    Args:
        peptide: Biotite AtomArray structure

    Returns:
        List of tuples (res_id1, res_id2) representing disulfide bonds, in
        residue order. Each residue appears at most once: a cysteine has one SG
        atom, so where several sulfurs are mutually close the shortest contacts
        win and the rest are dropped.

    Example:
        >>> disulfides = _detect_disulfide_bonds(structure)
        >>> print(disulfides)
        [(3, 8), (12, 20)]  # CYS 3-8 and CYS 12-20 are bonded

    """
    disulfides: list[tuple[int, int]] = []

    # Find all cysteine residues, D-cysteine included
    cys_residues = peptide[np.isin(peptide.res_name, ["CYS", "CYX", "DCY"])]

    if len(cys_residues) < 2:
        return disulfides  # Need at least 2 CYS for a bond

    # Get unique residue IDs
    cys_res_ids = np.unique(cys_residues.res_id)

    # Collect every candidate pair with its distance, then choose between them.
    candidates: list[tuple[float, int, int]] = []
    for i, res_id1 in enumerate(cys_res_ids):
        for res_id2 in cys_res_ids[i + 1 :]:  # Avoid duplicates
            # Get SG atoms for both residues
            sg1 = peptide[(peptide.res_id == res_id1) & (peptide.atom_name == "SG")]
            sg2 = peptide[(peptide.res_id == res_id2) & (peptide.atom_name == "SG")]

            if len(sg1) > 0 and len(sg2) > 0:
                # Calculate distance
                p1 = sg1[0].coord
                p2 = sg2[0].coord
                distance = np.sqrt(np.sum((p1 - p2) ** 2))

                # Check if within disulfide bond range. The window is generous
                # on purpose: a minimized structure can be strained (small
                # cyclic rings above all), and annotating a pair the physics
                # engine is about to pull together is what gives minimization a
                # restraint to work on. The validator shares these bounds, so
                # the record it checks is the record generation meant to write.
                if SSBOND_MIN_SEPARATION <= distance <= SSBOND_ANNOTATION_MAX:
                    candidates.append((float(distance), int(res_id1), int(res_id2)))

    # EDUCATIONAL NOTE - Why proximity alone is not enough:
    # =====================================================
    # Cysteine's SG is divalent in a thiol or disulfide, and one of its two
    # bonds already goes to CB. The single remaining valence can reach exactly
    # one partner, which is why a cysteine forms at most one disulfide, and why
    # a given pair can be bonded only once rather than doubly.
    #
    # Proximity is symmetric and makes no such promise: in a compact
    # structure three or more sulfurs can all sit inside the capture window, and
    # reporting every close pair would claim two or three bonds from the same
    # atom. Divalent sulfur cannot do that, so the result would be a structure
    # no molecule could adopt.
    #
    # Resolving it is the assignment problem on a graph whose nodes are sulfurs
    # and whose edges are candidate bonds, with each node used at most once. We
    # take the greedy solution: sort by distance and accept a pair only if
    # neither sulfur is already bonded. Greedy is not guaranteed to minimise the
    # total distance, but it always yields a valid assignment, and the shortest
    # contact is the one most likely to be a genuine bond. It is also what the
    # physics engine does when it perceives bonds for minimization, so the
    # annotation written here agrees with the topology simulated there.
    candidates.sort()
    bonded: set[int] = set()
    for _distance, res_id1, res_id2 in candidates:
        if res_id1 in bonded or res_id2 in bonded:
            logger.debug(
                f"Skipping disulfide {res_id1}-{res_id2}: a closer partner is already bonded"
            )
            continue
        bonded.update((res_id1, res_id2))
        disulfides.append((res_id1, res_id2))

    # Report in residue order, which is what SSBOND records conventionally use,
    # rather than the distance order the pairs were chosen in.
    disulfides.sort()
    return disulfides


def _generate_ssbond_records(disulfides: list, chain_id: str = "A") -> str:
    """Generate SSBOND records for PDB header.

    EDUCATIONAL NOTE - PDB SSBOND Format:
    ====================================
    SSBOND records annotate disulfide bonds in PDB files.

    Format (PDB specification):
    SSBOND   1 CYS A    6    CYS A   11

    Columns:
    1-6:   "SSBOND"
    8-10:  Serial number (1, 2, 3, ...)
    12-14: Residue name 1 (always "CYS")
    16:    Chain ID 1
    18-21: Residue number 1 (right-justified)
    26-28: Residue name 2 (always "CYS")
    30:    Chain ID 2
    32-35: Residue number 2 (right-justified)

    Why This Matters:
    - Structure viewers use this to display bonds
    - Analysis tools use this for stability calculations
    - Essential for understanding protein structure
    - Part of standard PDB format

    Args:
        disulfides: List of (res_id1, res_id2) tuples
        chain_id: Chain identifier (default 'A')

    Returns:
        String containing SSBOND records (one per line)

    Example:
        >>> records = _generate_ssbond_records([(3, 8), (12, 20)], 'A')
        >>> print(records)
        SSBOND   1 CYS A    3    CYS A    8
        SSBOND   2 CYS A   12    CYS A   20

    """
    if not disulfides:
        return ""

    records = []
    for serial, (res_id1, res_id2) in enumerate(disulfides, 1):
        # Format according to PDB specification
        # SSBOND   1 CYS A    6    CYS A   11
        record = f"SSBOND{serial:4d} CYS {chain_id}{res_id1:5d}    CYS {chain_id}{res_id2:5d}"
        records.append(record)

    return "\n".join(records) + "\n" if records else ""


def _get_sequence(
    length: int | None,
    user_sequence_str: str | None = None,
    use_plausible_frequencies: bool = False,
    rng: random.Random | None = None,
) -> list[str]:
    """Resolve the amino acid sequence from user input or random generation.

    Args:
        length: Target length for random generation.
        user_sequence_str: Optional user-provided sequence (1-letter or 3-letter).
        use_plausible_frequencies: If True, uses biological frequencies for random.

    Returns:
        List of 3-letter amino acid codes.
    """
    if user_sequence_str:
        if isinstance(user_sequence_str, list):
            # EDUCATIONAL NOTE - Polyglot Input Handling:
            # We support both string-based (1-letter/3-letter) and list-based inputs.
            # Structured lists are typically produced by internal random walk generators.
            return [str(s).upper() for s in user_sequence_str]

        user_sequence_str_upper = user_sequence_str.upper()
        if "-" in user_sequence_str_upper:
            # Assume 3-letter code format like 'ALA-GLY-VAL' or 'D-ALA-GLY'
            # Note: We split by '-' but if somebody uses 'D-ALA', splitting by '-'
            # will give ['D', 'ALA']. This is ambiguous with 'ALA-GLY'.
            # Better logic: if there are any residues starting with 'D-',
            # we should preserve them.

            # Simple fix: join them back if they were part of a D- moiety
            raw_splits = [
                s.strip().upper() for s in user_sequence_str_upper.split("-") if s.strip()
            ]
            amino_acids = []
            skip_next = False
            for j, part in enumerate(raw_splits):
                if skip_next:
                    skip_next = False
                    continue

                # Normalize part
                p = part.upper()

                if p == "D" and j + 1 < len(raw_splits):
                    next_p = raw_splits[j + 1].upper()
                    if len(next_p) == 1:
                        next_p = ONE_TO_THREE_LETTER_CODE.get(next_p, next_p)
                    amino_acids.append(f"D-{next_p}")
                    skip_next = True
                elif p.startswith("D") and len(p) == 4:
                    # Handle shorthand like 'DALA' or 'dALA' -> 'D-ALA'
                    base = p[1:]
                    if base in ALL_VALID_AMINO_ACIDS:
                        amino_acids.append(f"D-{base}")
                    else:
                        amino_acids.append(p)
                elif p.startswith("D-"):
                    # Handle 'D-ALA'
                    amino_acids.append(p)
                else:
                    if len(p) == 1:
                        amino_acids.append(ONE_TO_THREE_LETTER_CODE.get(p, p))
                    else:
                        amino_acids.append(p)

            # Final validation and cleanup
            final_sequence = []
            for aa in amino_acids:
                # Normalize D- moieties to 'D-ALA' format
                if aa.startswith("D") and not aa.startswith("D-") and len(aa) == 4:
                    base_aa = aa[1:]
                    if base_aa in ALL_VALID_AMINO_ACIDS:
                        aa = f"D-{base_aa}"

                base_aa = aa[2:] if aa.startswith("D-") else aa
                if base_aa not in ALL_VALID_AMINO_ACIDS:
                    raise ValueError(f"Invalid 3-letter amino acid code: {aa}")
                final_sequence.append(aa)

            return final_sequence
        elif len(user_sequence_str_upper) == 3 and user_sequence_str_upper in ALL_VALID_AMINO_ACIDS:
            # It's a single 3-letter amino acid code
            return [user_sequence_str_upper]
        else:
            # Assume 1-letter code format format 'AGV'
            amino_acids = []
            for one_letter_code in user_sequence_str_upper:
                if one_letter_code not in ONE_TO_THREE_LETTER_CODE:
                    raise ValueError(f"Invalid 1-letter amino acid code: {one_letter_code}")
                amino_acids.append(ONE_TO_THREE_LETTER_CODE[one_letter_code])
            return amino_acids
    else:
        actual_length = length if length is not None else 20
        return _get_random_sequence(
            actual_length, use_plausible_frequencies=use_plausible_frequencies, rng=rng
        )


def _sample_ramachandran_angles(
    res_name: str, next_res_name: str | None = None, rng: random.Random | None = None
) -> tuple[float, float]:
    """Sample phi/psi angles from Ramachandran probability distribution.

    Uses residue-specific distributions for GLY and PRO, general distribution
    for all other amino acids. Samples from favored regions using weighted
    Gaussian distributions.

    New Feature: Pre-Proline Bias
    If next_res_name is 'PRO' and current residue is not GLY or PRO,
    uses a specific 'PRE_PRO' distribution (favors beta/extended).

    Args:
        res_name: Three-letter amino acid code
        next_res_name: (Optional) Code of the next residue
        rng: Optional local random generator.

    Returns:
        Tuple of (phi, psi) angles in degrees

    Reference:
        Lovell et al. (2003) Proteins: Structure, Function, and Bioinformatics

    """
    _rng: Any = rng if rng is not None else random

    # Get residue-specific or general distribution
    if res_name in RAMACHANDRAN_REGIONS:
        # GLY or PRO specific maps take precedence
        regions = RAMACHANDRAN_REGIONS[res_name]
    elif next_res_name == "PRO":
        # Pre-Proline effect!
        # Standard residues (ALA, VAL, etc) before Proline have restricted conformation.
        regions = RAMACHANDRAN_REGIONS.get("PRE_PRO", RAMACHANDRAN_REGIONS["general"])
    else:
        regions = RAMACHANDRAN_REGIONS["general"]

    # Get favored regions
    favored_regions = regions["favored"]
    weights = [r["weight"] for r in favored_regions]

    # Choose region based on weights
    chosen_region = _rng.choices(favored_regions, weights=weights, k=1)[0]

    # Sample angles from Gaussian around region center
    phi = _rng.normalvariate(chosen_region["phi"], chosen_region["std"])
    psi = _rng.normalvariate(chosen_region["psi"], chosen_region["std"])

    # Wrap to [-180, 180]
    phi = ((phi + 180) % 360) - 180
    psi = ((psi + 180) % 360) - 180

    return phi, psi


def _parse_structure_regions(structure_str: str, sequence_length: int) -> dict[int, str]:
    """Parse structure region specification into per-residue conformations.

    This function enables users to specify different secondary structure conformations
    for different regions of their peptide. This is crucial for creating realistic
    protein-like structures that have mixed secondary structures (e.g., helix-turn-sheet).

    EDUCATIONAL NOTE - Why This Matters:
    Real proteins don't have uniform secondary structure throughout. They typically
    have regions of alpha helices, beta sheets, turns, and loops. This function
    allows users to specify these regions explicitly, making the generated structures
    much more realistic and useful for educational demonstrations.

    Args:
        structure_str: Region specification string in format "start-end:conformation,..."
                      Example: "1-10:alpha,11-20:beta,21-30:random"
                      - Residue numbering is 1-indexed (first residue is 1)
                      - Conformations: alpha, beta, ppii, extended, random
                      - Multiple regions separated by commas
        sequence_length: Total number of residues in the sequence

    Returns:
        Dictionary mapping residue index (0-based) to conformation name.
        Only includes explicitly specified residues (gaps are allowed).

        EDUCATIONAL NOTE - Return Format:
        We use 0-based indexing internally (Python convention) even though
        the input uses 1-based indexing (PDB/biology convention). This is
        a common pattern in bioinformatics software.

    Raises:
        ValueError: If syntax is invalid, regions overlap, or ranges are out of bounds

    Examples:
        >>> _parse_structure_regions("1-10:alpha,11-20:beta", 20)
        {0: 'alpha', 1: 'alpha', ..., 9: 'alpha', 10: 'beta', ..., 19: 'beta'}

        >>> _parse_structure_regions("1-5:alpha,10-15:beta", 20)
        {0: 'alpha', ..., 4: 'alpha', 9: 'beta', ..., 14: 'beta'}
        # Note: Residues 6-9 and 16-20 are not in the dictionary (gaps allowed)

    EDUCATIONAL NOTE - Design Decisions:
    1. We allow gaps in coverage - unspecified residues will use the default conformation
    2. We strictly forbid overlaps - each residue can only have one conformation
    3. We validate all inputs before processing to give clear error messages

    """
    # Handle empty input - return empty dictionary (all residues will use default)
    if not structure_str:
        return {}

    # EDUCATIONAL NOTE - Data Structure Choice:
    # We use a dictionary to map residue indices to conformations because:
    # 1. Fast lookup: O(1) to check if a residue has a specified conformation
    # 2. Sparse representation: Only stores specified residues (memory efficient)
    # 3. Easy to check for overlaps: Just check if key already exists
    residue_conformations = {}

    # Split the input string by commas to get individual region specifications
    # Example: "1-10:alpha,11-20:beta" -> ["1-10:alpha", "11-20:beta"]
    regions = structure_str.split(",")

    # Process each region specification
    for region in regions:
        # Remove any leading/trailing whitespace for robustness
        # This allows users to write "1-10:alpha, 11-20:beta" (with spaces)
        region = region.strip()

        # VALIDATION STEP 1: Check for colon separator
        # Expected format: "start-end:conformation"
        if ":" not in region:
            raise ValueError(
                f"Invalid region syntax: '{region}'. "
                f"Expected format: 'start-end:conformation' (e.g., '1-10:alpha')"
            )

        # Split by colon to separate range from conformation
        # Example: "1-10:alpha" -> range_part="1-10", conformation="alpha"
        range_part, conformation = region.split(":", 1)

        # VALIDATION STEP 2: Check conformation name
        # Build list of valid conformations from presets plus 'random'
        valid_conformations = (
            list(RAMACHANDRAN_PRESETS.keys()) + ["random"] + list(BETA_TURN_TYPES.keys())
        )
        if conformation not in valid_conformations:
            raise ValueError(
                f"Invalid conformation '{conformation}'. "
                f"Valid options are: {', '.join(valid_conformations)}"
            )

        # VALIDATION STEP 3: Check for dash separator in range
        # Expected format: "start-end"
        if "-" not in range_part:
            raise ValueError(
                f"Invalid range syntax: '{range_part}'. Expected format: 'start-end' (e.g., '1-10')"
            )

        # Split range by dash to get start and end positions
        # Example: "1-10" -> start_str="1", end_str="10"
        start_str, end_str = range_part.split("-", 1)

        # VALIDATION STEP 4: Parse numbers
        # Try to convert strings to integers, give clear error if they're not numbers
        try:
            start = int(start_str)
            end = int(end_str)
        except ValueError as err:
            raise ValueError(
                f"Invalid range numbers: '{range_part}'. "
                f"Start and end must be integers (e.g., '1-10')"
            ) from err

        # Special Check for Beta-Turns
        if conformation in BETA_TURN_TYPES:
            if (end - start + 1) != 4:
                raise ValueError(
                    f"Beta-turn '{conformation}' region {start}-{end} must be exactly 4 residues long. "
                    f"Got {end - start + 1}."
                )

        # VALIDATION STEP 5: Check range bounds
        # EDUCATIONAL NOTE - Why These Checks Matter:
        # 1. start < 1: PDB/biology uses 1-based indexing, so 0 or negative makes no sense
        # 2. end > sequence_length: Can't specify residues that don't exist
        # 3. start > end: Range would be backwards (e.g., "10-5"), which is nonsensical
        if start < 1 or end > sequence_length:
            raise ValueError(
                f"Range {start}-{end} is out of bounds for sequence length {sequence_length}. "
                f"Valid range is 1 to {sequence_length}"
            )
        if start > end:
            raise ValueError(
                f"Invalid range: start ({start}) is greater than end ({end}). "
                f"Range must be in format 'smaller-larger' (e.g., '1-10', not '10-1')"
            )

        # VALIDATION STEP 6: Check for overlaps and assign conformations
        # EDUCATIONAL NOTE - Why We Forbid Overlaps:
        # If residue 5 is specified as both "alpha" and "beta", which should we use?
        # Rather than making an arbitrary choice (like "last one wins"), we require
        # the user to be explicit and not specify overlapping regions.
        for res_idx in range(start - 1, end):  # Convert to 0-based indexing
            # Check if this residue was already specified in a previous region
            if res_idx in residue_conformations:
                # EDUCATIONAL NOTE - Error Message Design:
                # We convert back to 1-based indexing in the error message because
                # that's what the user specified. This makes errors easier to understand.
                raise ValueError(
                    f"Overlapping regions detected: residue {res_idx + 1} is specified "
                    f"in multiple regions. Each residue can only have one conformation."
                )

            # Assign the conformation to this residue (using 0-based indexing internally)
            residue_conformations[res_idx] = conformation

    # Return the mapping of residue indices to conformations
    # EDUCATIONAL NOTE - What Happens to Gaps:
    # If a residue index is not in this dictionary, the calling code will use
    # the default conformation specified by the --conformation parameter.
    # This allows users to specify only the interesting regions and let the
    # rest use a sensible default.
    return residue_conformations


def _resolve_conformation_map(
    sequence: list[str],
    conformation: str,
    structure: str | None,
) -> dict[int, str]:
    """Build per-residue conformation map from default and optional structure spec.

    Validates the default conformation, expands the optional per-region structure
    string into a 0-based residue-index dict, and fills gaps with the default.

    Args:
        sequence: List of 3-letter amino acid codes.
        conformation: Default secondary structure for all residues.
        structure: Optional per-region spec (e.g. ``"1-10:alpha,11-20:beta"``).

    Returns:
        Dict mapping 0-based residue index to conformation name.

    """
    sequence_length = len(sequence)
    # EDUCATIONAL NOTE - Input Validation:
    # We validate the default conformation early to give clear error messages.
    # Even if structure parameter overrides it for some residues, we need to
    # ensure the default is valid for any gaps or when structure is not provided.
    valid_conformations = list(RAMACHANDRAN_PRESETS.keys()) + ["random"]
    if conformation not in valid_conformations:
        raise ValueError(
            f"Invalid conformation '{conformation}'. "
            f"Valid options are: {', '.join(valid_conformations)}"
        )
    # EDUCATIONAL NOTE - Per-Residue Conformation Assignment:
    # We now support two modes:
    # 1. Uniform conformation (old behavior): All residues use same conformation
    # 2. Per-region conformation (new!): Different regions can have different conformations

    # Parse per-residue conformations if structure parameter is provided
    if structure:
        residue_conformations = _parse_structure_regions(structure, sequence_length)
        # EDUCATIONAL NOTE - Gap Handling:
        # If a residue is not specified in the structure parameter,
        # we use the default conformation. This allows users to specify
        # only the interesting regions and let the rest use a sensible default.
        for i in range(sequence_length):
            if i not in residue_conformations:
                residue_conformations[i] = conformation
    else:
        residue_conformations = dict.fromkeys(range(sequence_length), conformation)
    # EDUCATIONAL NOTE - Why We Don't Validate Conformations Here:
    # We already validated conformations in _parse_structure_regions(),
    # so we don't need to re-validate them here. The default conformation
    # will be validated when we actually use it below.
    return residue_conformations


def _place_chain_peptide_plane_atoms(chain: struc.AtomArray, cyclic: bool = False) -> None:
    """Re-place O(i) and H(i+1) for every peptide bond of one chain, in place.

    Residues without an amide hydrogen (proline, or the free N-terminus) keep
    their existing atoms; only atoms that are present are moved.
    """
    res_ids = list(dict.fromkeys(chain.res_id.tolist()))
    pairs = list(zip(res_ids[:-1], res_ids[1:]))
    if cyclic and len(res_ids) > 2:
        pairs.append((res_ids[-1], res_ids[0]))

    def _index(res_id: int, name: str) -> int | None:
        hits = np.where((chain.res_id == res_id) & (chain.atom_name == name))[0]
        return int(hits[0]) if len(hits) else None

    for this_id, next_id in pairs:
        ca_i, c_i = _index(this_id, "CA"), _index(this_id, "C")
        n_next, ca_next = _index(next_id, "N"), _index(next_id, "CA")
        if None in (ca_i, c_i, n_next, ca_next):
            continue
        o_coord, h_coord = place_peptide_plane_atoms(
            chain.coord[ca_i],
            chain.coord[c_i],
            chain.coord[n_next],
            chain.coord[ca_next],
            bond_c_o=BOND_LENGTH_C_O,
            bond_n_h=BOND_LENGTH_N_H,
        )
        o_idx, h_idx = _index(this_id, "O"), _index(next_id, "H")
        if o_idx is not None:
            chain.coord[o_idx] = o_coord
        if h_idx is not None:
            chain.coord[h_idx] = h_coord


def _rotate_about_axis(
    points: np.ndarray, origin: np.ndarray, axis: np.ndarray, angle: float
) -> np.ndarray:
    """Rotate points by ``angle`` radians about the line through origin along axis.

    Uses Rodrigues' rotation formula. A rotation about a bond axis changes only
    the torsion angle of the moved atoms; their bond lengths and bond angles to
    the axis atoms stay exactly as they were.
    """
    k = axis / np.linalg.norm(axis)
    v = points - origin
    rotated = (
        v * np.cos(angle)
        + np.cross(k, v) * np.sin(angle)
        + np.outer(v @ k, k) * (1 - np.cos(angle))
    )
    out: np.ndarray = rotated + origin
    return out


# EDUCATIONAL NOTE - The C-terminal carboxyl group:
# The last residue of a linear chain ends in a carboxyl group, C(=O)-OXT. Its two
# oxygens sit on opposite sides of the CA-C bond, about 2.2 A apart (O-C-OXT about
# 125 degrees). The walk places O itself, while OXT (and its hydrogen HXT) came
# from the residue template in the template's own orientation, so in every
# structure OXT landed almost on top of O (0.6 A apart, O-C-OXT about 26 degrees).
# Both are now turned to match O: OXT opposite O about the CA-C bond, and HXT
# syn to O about the C-OXT bond, as in the template. Rotations keep the template's
# bond lengths and angles.
def _place_c_terminal_carboxyl(chain: struc.AtomArray) -> None:
    """Turn OXT/HXT of the chain's last residue to match its O, in place.

    Chains without OXT (capped or cyclic chains, whose last residue is not a free
    carboxyl) are left unchanged.
    """
    last = int(np.max(chain.res_id))

    def _index(name: str) -> int | None:
        hits = np.where((chain.res_id == last) & (chain.atom_name == name))[0]
        return int(hits[0]) if len(hits) else None

    found = [_index(x) for x in ("N", "CA", "C", "O", "OXT")]
    if any(k is None for k in found):
        return
    n, ca, c, o, oxt = (int(k) for k in found if k is not None)
    hxt = _index("HXT")
    xyz = chain.coord

    def _dihedral(a: int, b: int, d: int, e: int) -> float:
        return float(struc.dihedral(xyz[a], xyz[b], xyz[d], xyz[e]))

    # 1. OXT opposite O: rotate OXT (and HXT with it) about CA-C.
    turn = _dihedral(n, ca, c, o) + np.pi - _dihedral(n, ca, c, oxt)
    moving = [oxt] if hxt is None else [oxt, hxt]
    xyz[moving] = _rotate_about_axis(xyz[moving], xyz[c], xyz[c] - xyz[ca], turn)
    # 2. HXT syn to O: rotate HXT about C-OXT so that O-C-OXT-HXT = 0. The syn
    #    form is the usual one for a neutral carboxylic acid and matches the
    #    residue templates; it keeps HXT about 2.4 A from O.
    if hxt is not None:
        turn = -_dihedral(o, c, oxt, hxt)
        xyz[[hxt]] = _rotate_about_axis(xyz[[hxt]], xyz[oxt], xyz[oxt] - xyz[c], turn)


# EDUCATIONAL NOTE - Self-avoiding random coils:
# Each residue of a random coil draws its (phi, psi) independently, so after a
# few dozen residues the chain often turns back through itself: 48 of 60
# thirty-residue random coils failed the validator, mostly with distant backbone
# atoms on top of each other.
# Before keeping a residue's angles, the generator predicts where they put the
# residue's C, O and CB and the next residue's N and CA, and redraws if any of
# them would land on an earlier residue. CB stands in for the side chain, and
# the CA-CA limit leaves room for side chains to be placed. The first draw is
# kept whenever it is clear, so structures that never crossed themselves are
# unchanged. A chain that boxes itself in (no redraw clears it) is rebuilt from
# the start, continuing the seeded random stream.
CROSSING_MIN_HEAVY = 3.0  # A; closest allowed heavy-atom contact
CROSSING_MIN_HBOND = 2.6  # A; N-O pairs may be closer (backbone hydrogen bonds)
CROSSING_MIN_CA = 5.0  # A; closest allowed CA-CA distance, residues 4+ apart
CROSSING_MIN_CA_NEAR = 4.5  # A; residues 3 apart (5.0-5.4 A in an alpha helix)
CROSSING_MAX_ATTEMPTS = 50
CROSSING_MAX_RESTARTS = 5
# Ideal CB from N, CA, C: bond length, N-CA-CB angle and C-N-CA-CB dihedral
# (matches the generator's templates to within 0.1 A).
_CB_BOND, _CB_ANGLE, _CB_DIHEDRAL = 1.53, 110.5, -122.6


def _ideal_cb(c: np.ndarray, n: np.ndarray, ca: np.ndarray) -> np.ndarray:
    """Place an idealized CB from a residue's backbone N, CA and C.

    Every amino acid except glycine has a CB, and its position depends only on
    the backbone, so it can be predicted before the side chain is built. It marks
    where the side chain starts, which makes it a cheap stand-in for the side
    chain when checking whether a residue has room.
    """
    return _place_atom_with_dihedral(c, n, ca, _CB_BOND, _CB_ANGLE, _CB_DIHEDRAL)


def _draw_random_angles(
    res_name: str, next_res_name: str | None, is_d: bool, drift: float, rng: random.Random
) -> tuple[float, float]:
    """Draw a random-coil (phi, psi) the same way the main walk does."""
    phi, psi = _sample_ramachandran_angles(res_name, next_res_name, rng=rng)
    if is_d:
        phi, psi = -phi, -psi
    if drift > 0:
        phi += rng.uniform(-drift, drift)
        psi += rng.uniform(-drift, drift)
        phi = ((phi + 180) % 360) - 180
        psi = ((psi + 180) % 360) - 180
    return phi, psi


def _is_ramachandran_outlier(
    res_name: str, next_res_name: str | None, is_d: bool, phi: float, psi: float
) -> bool:
    """Whether the validator would call these angles a Ramachandran outlier.

    Uses the same Top8000 reference contours as the validator (see
    ``synth_pdb.top8000``); the peptide bond before the residue is assumed trans.
    D-amino acids are never reported as outliers here: their mirrored angles fall
    outside the L-residue contours.
    """
    from .top8000 import ramachandran_category, ramachandran_status

    if is_d:
        return False
    category = ramachandran_category(res_name, next_res_name, None)
    status, _ = ramachandran_status(category, phi, psi)
    return status == "Outlier"


def _avoid_backbone_crossing(
    prev_c: np.ndarray,
    n: np.ndarray,
    ca: np.ndarray,
    angles: tuple[float, float],
    residue_coordinates: dict[int, dict[str, np.ndarray]],
    index: int,
    redraw: Any,
    has_cb: list[bool],
    is_outlier: Any,
) -> tuple[tuple[float, float], bool]:
    """Return (phi, psi) for residue ``index`` that keeps the walk off itself.

    Args:
        prev_c: C of the previous residue.
        n: N of this residue.
        ca: CA of this residue.
        angles: The (phi, psi) already drawn for this residue.
        residue_coordinates: Backbone atoms of the residues built so far.
        index: This residue's position in the chain.
        redraw: Callable returning a fresh (phi, psi) from the seeded RNG.
        has_cb: Whether each residue of the chain has a CB (False for glycine).
        is_outlier: Callable telling whether (phi, psi) is a Ramachandran outlier.
            Redrawn angles that are outliers are skipped: escaping a crowded spot
            otherwise favors the tails of the sampling distribution.

    Returns:
        The first angles whose predicted atoms keep clear of residues at least two
        positions back, or after ``CROSSING_MAX_ATTEMPTS`` draws the clearest one;
        and whether those angles are clear.

    """
    earlier_ids = [j for j in range(index - 1) if j in residue_coordinates]
    if not earlier_ids:
        return angles, True
    earlier = [residue_coordinates[j] for j in earlier_ids]
    backbone = np.array([res[name] for res in earlier for name in ("N", "CA", "C", "O")])
    # CA limit for each earlier residue, measured from the next residue's CA: an
    # alpha helix puts residues three apart 5.0-5.4 A apart, which must stay allowed.
    alphas = backbone[1::4]
    ca_limits = np.full(len(alphas), CROSSING_MIN_CA)
    ca_limits[-1] = CROSSING_MIN_CA_NEAR  # residue index - 2, three before index + 1
    betas = [
        _ideal_cb(res["C"], res["N"], res["CA"])
        for j, res in zip(earlier_ids, earlier)
        if has_cb[j]
    ]
    heavy = np.vstack([backbone, *betas]) if betas else backbone
    # Allowed distance from each new atom (rows: C, O, CB, next N, next CA) to each
    # earlier atom (N, CA, C, O repeating, then CBs); N-O pairs may form
    # hydrogen bonds.
    limits = np.full((5, len(heavy)), CROSSING_MIN_HEAVY)
    limits[1, 0 : len(backbone) : 4] = CROSSING_MIN_HBOND  # new O to earlier N
    limits[3, 3 : len(backbone) : 4] = CROSSING_MIN_HBOND  # new N to earlier O
    own_cb = has_cb[index]

    def clearance(phi: float, psi: float) -> float:
        """Smallest margin, in A, by which these angles keep clear of the chain.

        Negative means some predicted atom is closer than its limit. The atoms are
        placed exactly as the walk will place them: C(i) from phi, O(i) in the
        peptide plane, N(i+1) from psi and CA(i+1) from a trans peptide bond.
        """
        c = _place_atom_with_dihedral(prev_c, n, ca, BOND_LENGTH_CA_C, ANGLE_N_CA_C, phi)
        o = _place_atom_with_dihedral(n, ca, c, BOND_LENGTH_C_O, ANGLE_CA_C_O, 180.0)
        next_n = _place_atom_with_dihedral(n, ca, c, BOND_LENGTH_C_N, ANGLE_CA_C_N, psi)
        next_ca = _place_atom_with_dihedral(
            ca, c, next_n, BOND_LENGTH_N_CA, ANGLE_C_N_CA, OMEGA_TRANS
        )
        cb = _ideal_cb(c, n, ca) if own_cb else ca
        new = np.array([c, o, cb, next_n, next_ca])
        gaps = np.linalg.norm(heavy[None] - new[:, None], axis=2) - limits
        if not own_cb:
            gaps[2] = np.inf
        heavy_gap = gaps.min()
        ca_gap = (np.linalg.norm(alphas - next_ca, axis=1) - ca_limits).min()
        return float(min(heavy_gap, ca_gap))

    # Keep the first draw if it is clear and not a Ramachandran outlier, so the
    # random stream is untouched for coils that never cross themselves. Otherwise
    # keep drawing, remembering the clearest candidate in case none is fully clear.
    best, best_clearance = angles, clearance(*angles)
    if is_outlier(*angles):
        best_clearance = -np.inf  # any non-outlier redraw is preferred
    attempts = 1
    while best_clearance < 0 and attempts < CROSSING_MAX_ATTEMPTS:
        candidate = redraw()
        attempts += 1
        if is_outlier(*candidate):
            continue
        gap = clearance(*candidate)
        if gap > best_clearance:
            best, best_clearance = candidate, gap
    return best, best_clearance >= 0


def _build_peptide_chains(
    chain_sequences: list[list[str]],
    conformation: str,
    structure: str | None,
    cyclic: bool,
    cis_proline_frequency: float,
    drift: float,
    phi_list: list[float] | None,
    psi_list: list[float] | None,
    omega_list: list[float] | None,
    rng: random.Random,
) -> struc.AtomArray:
    """Construct coordinates for one or more polypeptide chains using NeRF geometry.

    This function performs the step-by-step \"walk\" along the protein backbone for
    each chain, placing each atom relative to the previous ones and assigning
    unique chain identifiers.

    Args:
        chain_sequences: List of lists of 3-letter amino acid codes.
        conformation: Default conformation used as fallback in gap detection.
        structure: Original structure spec string.
        cyclic: Whether to suppress terminal atoms for head-to-tail ring closure.
        cis_proline_frequency: Probability that a PRO residue adopts cis-omega.
        drift: Max uniform drift (degrees) added to phi/psi for hard-decoy mode.
        phi_list: Explicit phi angles (threaded backbone); overrides sampling.
        psi_list: Explicit psi angles (threaded backbone); overrides sampling.
        omega_list: Explicit omega angles; overrides sampling.
        rng: Seeded random generator for reproducible drift.

    Returns:
        Complete :class:`biotite.structure.AtomArray` with multiple chains.

    """
    complex_array: struc.AtomArray = struc.AtomArray(0)
    chain_ids = [chr(65 + i) for i in range(len(chain_sequences))]  # A, B, C...

    # Spatial offset between chains to prevent overlap
    # We translate each subsequent chain by 20.0A in X, Y, and Z.
    offset_step = np.array([20.0, 20.0, 20.0])

    for chain_idx, sequence in enumerate(chain_sequences):
        chain_id = chain_ids[chain_idx]
        sequence_length = len(sequence)

        # Build the per-residue {index: conformation} map for this chain
        residue_conformations = _resolve_conformation_map(sequence, conformation, structure)
        has_cb = [name.replace("D-", "") != "GLY" for name in sequence]
        # Residues built as an alpha helix, used to kink the helix ahead of a proline.
        # Cyclic single chains without a structure spec are built "curved" instead.
        curved_default = cyclic and len(chain_sequences) == 1 and not structure
        helical = [
            residue_conformations.get(j, conformation) == "alpha" and not curved_default
            for j in range(sequence_length)
        ]

        # EDUCATIONAL NOTE - Restarting a trapped walk:
        # A random coil can box itself in, so that no choice of angles for the next
        # residue clears the chain. Redrawing one residue cannot escape that, and
        # backtracking residue by residue would complicate the walk. Instead the
        # whole chain is rebuilt from the start, continuing the seeded random
        # stream, so the result stays reproducible. After CROSSING_MAX_RESTARTS
        # rebuilds the last attempt is kept even if it is trapped.
        for restart in range(CROSSING_MAX_RESTARTS + 1):
            trapped = False
            current_chain_array: struc.AtomArray = struc.AtomArray(0)
            residue_coordinates: dict[int, dict[str, np.ndarray]] = {}
            # Psi actually chosen for each residue (after D-mirroring and drift). N(i+1)
            # must be placed with this same value; re-deriving it would re-sample
            # random angles and pair a phi from one Ramachandran basin with a psi
            # from another, producing outliers.
            chosen_psi: dict[int, float] = {}

            for i, full_res_name in enumerate(sequence):
                res_id = i + 1

                # EDUCATIONAL NOTE - D-Amino Acid Handling:
                # D-amino acids are the mirror images of the standard L-amino acids.
                is_d = full_res_name.startswith("D-")
                res_name = full_res_name[2:] if is_d else full_res_name

                # Determine conformation for this residue
                res_conformation = residue_conformations.get(i, conformation)
                if res_conformation == "alpha" and not structure:
                    # Cyclic single chains get curved defaults if not specified
                    if cyclic and len(chain_sequences) == 1:
                        res_conformation = "curved"

                # -- Backbone coordinate placement -----------------------------------
                if i == 0:
                    # First residue (N-terminus)
                    # Position N at origin, CA on X-axis, C in XY-plane
                    n_coord = np.array([0.0, 0.0, 0.0])
                    ca_coord = np.array([BOND_LENGTH_N_CA, 0.0, 0.0])

                    angle_with_x = np.pi - ANGLE_N_CA_C_RAD
                    c_x = ca_coord[0] + BOND_LENGTH_CA_C * np.cos(angle_with_x)
                    c_y = ca_coord[1] + BOND_LENGTH_CA_C * np.sin(angle_with_x)
                    c_coord = np.array([c_x, c_y, 0.0])

                    # Determine phi/psi for the FIRST residue
                    if (
                        phi_list is not None
                        and i < len(phi_list)
                        and psi_list is not None
                        and i < len(psi_list)
                    ):
                        current_phi = phi_list[i]
                        current_psi = psi_list[i]
                    elif res_conformation in RAMACHANDRAN_PRESETS:
                        current_phi = RAMACHANDRAN_PRESETS[res_conformation]["phi"]
                        current_psi = RAMACHANDRAN_PRESETS[res_conformation]["psi"]
                    elif res_conformation == "random":
                        next_res_name = sequence[i + 1] if i + 1 < sequence_length else None
                        current_phi, current_psi = _sample_ramachandran_angles(
                            res_name, next_res_name, rng=rng
                        )
                    elif res_conformation in BETA_TURN_TYPES:
                        current_phi = RAMACHANDRAN_PRESETS["extended"]["phi"]
                        current_psi = RAMACHANDRAN_PRESETS["extended"]["psi"]
                    else:
                        # Fallback to Alpha Helix
                        current_phi = -60.0
                        current_psi = -47.0

                    if psi_list is None or i >= len(psi_list):
                        # Loosen the helix ahead of a mid-helix proline (see data.py).
                        kink_psi = proline_kink_psi(i, sequence, helical)
                        if kink_psi is not None:
                            current_psi = kink_psi

                    if (
                        res_name == "PRO"
                        and res_conformation != "random"
                        and (phi_list is None or i >= len(phi_list))
                    ):
                        # Proline's ring cannot reach beta/extended preset phi values.
                        current_phi = proline_compatible_phi(current_phi)

                    if is_d:
                        # Flip chirality for D-amino acids only for presets/sampling.
                        # Threaded angles are assumed to be absolute.
                        if phi_list is None or i >= len(phi_list):
                            current_phi = -current_phi
                        if psi_list is None or i >= len(psi_list):
                            current_psi = -current_psi

                else:
                    # Subsequent residues use internal-coordinate (NeRF) placement
                    prev_res_idx = i - 1
                    prev_coords = residue_coordinates[prev_res_idx]
                    prev_n_coord = prev_coords["N"]
                    prev_ca_coord = prev_coords["CA"]
                    prev_c_coord = prev_coords["C"]

                    next_full_res_name = sequence[i + 1] if i + 1 < sequence_length else None
                    next_res_name = (
                        next_full_res_name[2:]
                        if next_full_res_name and next_full_res_name.startswith("D-")
                        else next_full_res_name
                    )

                    prev_conformation = residue_conformations.get(prev_res_idx, conformation)
                    prev_is_d = sequence[prev_res_idx].startswith("D-")

                    # 1. Determine PSI from the PREVIOUS residue
                    # This places the Nitrogen of the current residue
                    psi_from_previous_step = prev_res_idx in chosen_psi
                    if psi_from_previous_step:
                        prev_psi = chosen_psi[prev_res_idx]
                    elif psi_list is not None and prev_res_idx < len(psi_list):
                        prev_psi = psi_list[prev_res_idx]
                    elif prev_conformation in RAMACHANDRAN_PRESETS:
                        prev_psi = RAMACHANDRAN_PRESETS[prev_conformation]["psi"]
                    elif prev_conformation in BETA_TURN_TYPES:
                        c_prev = prev_conformation
                        if residue_conformations.get(prev_res_idx - 1) != c_prev:
                            turn_pos = 1
                        elif residue_conformations.get(prev_res_idx - 2) != c_prev:
                            turn_pos = 2
                        elif residue_conformations.get(prev_res_idx - 3) != c_prev:
                            turn_pos = 3
                        else:
                            turn_pos = 4

                        turn_angles = BETA_TURN_TYPES[prev_conformation]
                        if turn_pos == 1:
                            prev_psi = RAMACHANDRAN_PRESETS["extended"]["psi"]
                        elif turn_pos == 2:
                            prev_psi = turn_angles[0][1]
                        elif turn_pos == 3:
                            prev_psi = turn_angles[1][1]
                        else:
                            prev_psi = RAMACHANDRAN_PRESETS["extended"]["psi"]
                    elif prev_conformation == "random":
                        prev_base_res_name = sequence[prev_res_idx].replace("D-", "")
                        _, prev_psi = _sample_ramachandran_angles(
                            prev_base_res_name, res_name, rng=rng
                        )
                    else:
                        prev_psi = RAMACHANDRAN_PRESETS["alpha"]["psi"]

                    if prev_is_d and not psi_from_previous_step:
                        # Flip chirality for D-amino acids only for presets/sampling.
                        # Threaded angles are assumed to be absolute.
                        if psi_list is None or prev_res_idx >= len(psi_list):
                            prev_psi = -prev_psi

                    # Place N(i)
                    n_coord = _place_atom_with_dihedral(
                        prev_n_coord,
                        prev_ca_coord,
                        prev_c_coord,
                        BOND_LENGTH_C_N,
                        ANGLE_CA_C_N,
                        prev_psi,
                    )

                    # 2. Determine OMEGA from the PREVIOUS-CURRENT bond
                    # This places the Alpha Carbon of the current residue
                    omega_mean = OMEGA_TRANS
                    # Cis-prolines occur in loops and turns, never inside a helix: a cis
                    # peptide bond reverses the chain, so helical residues on both sides
                    # of it fold back through each other (CA-CA ~2 A). Only a proline
                    # with at least three helical residues on each side of the bond is
                    # kept trans. The draw is still made, so other structures keep the
                    # same random stream.
                    if res_name == "PRO" and rng.random() < cis_proline_frequency:
                        window = range(i - 3, i + 3)
                        inside_helix = (
                            window.start >= 0
                            and window.stop <= len(sequence)
                            and res_conformation == "alpha"
                            and all(
                                residue_conformations.get(j, conformation) == "alpha"
                                for j in window
                            )
                        )
                        if not inside_helix:
                            omega_mean = 0.0

                    if omega_list is not None and i > 0 and (i - 1) < len(omega_list):
                        omega = omega_list[i - 1]
                    else:
                        omega = rng.normalvariate(omega_mean, OMEGA_VARIATION)

                    ca_coord = _place_atom_with_dihedral(
                        prev_ca_coord, prev_c_coord, n_coord, BOND_LENGTH_N_CA, ANGLE_C_N_CA, omega
                    )

                    # 3. Determine PHI/PSI for the CURRENT residue
                    if (
                        phi_list is not None
                        and i < len(phi_list)
                        and psi_list is not None
                        and i < len(psi_list)
                    ):
                        current_phi = phi_list[i]
                        current_psi = psi_list[i]
                    elif res_conformation in RAMACHANDRAN_PRESETS:
                        current_phi = RAMACHANDRAN_PRESETS[res_conformation]["phi"]
                        current_psi = RAMACHANDRAN_PRESETS[res_conformation]["psi"]
                    elif res_conformation in BETA_TURN_TYPES:
                        c_curr = res_conformation
                        if residue_conformations.get(i - 1) != c_curr:
                            turn_pos = 1
                        elif residue_conformations.get(i - 2) != c_curr:
                            turn_pos = 2
                        elif residue_conformations.get(i - 3) != c_curr:
                            turn_pos = 3
                        else:
                            turn_pos = 4
                        turn_angles = BETA_TURN_TYPES[res_conformation]
                        if turn_pos == 1:
                            current_phi = RAMACHANDRAN_PRESETS["extended"]["phi"]
                            current_psi = RAMACHANDRAN_PRESETS["extended"]["psi"]
                        elif turn_pos == 2:
                            current_phi = turn_angles[0][0]
                            current_psi = turn_angles[0][1]
                        elif turn_pos == 3:
                            current_phi = turn_angles[1][0]
                            current_psi = turn_angles[1][1]
                        else:
                            current_phi = RAMACHANDRAN_PRESETS["extended"]["phi"]
                            current_psi = RAMACHANDRAN_PRESETS["extended"]["psi"]
                    elif res_conformation == "random":
                        current_phi, current_psi = _sample_ramachandran_angles(
                            res_name, next_res_name, rng=rng
                        )
                    else:
                        current_phi = RAMACHANDRAN_PRESETS["alpha"]["phi"]
                        current_psi = RAMACHANDRAN_PRESETS["alpha"]["psi"]

                    if psi_list is None or i >= len(psi_list):
                        # Loosen the helix ahead of a mid-helix proline (see data.py).
                        kink_psi = proline_kink_psi(i, sequence, helical)
                        if kink_psi is not None:
                            current_psi = kink_psi

                    if (
                        res_name == "PRO"
                        and res_conformation != "random"
                        and (phi_list is None or i >= len(phi_list))
                    ):
                        # Proline's ring cannot reach beta/extended preset phi values.
                        current_phi = proline_compatible_phi(current_phi)

                    if is_d:
                        # Threaded angles already handle chirality; flip only presets/sampling
                        if phi_list is None or i >= len(phi_list):
                            current_phi = -current_phi
                        if psi_list is None or i >= len(psi_list):
                            current_psi = -current_psi

                    # Apply drift if requested (simulates conformational noise)
                    if drift > 0:
                        current_phi += rng.uniform(-drift, drift)
                        current_psi += rng.uniform(-drift, drift)
                        # Normalize angles to [-180, 180]
                        current_phi = ((current_phi + 180) % 360) - 180
                        current_psi = ((current_psi + 180) % 360) - 180

                    if res_conformation == "random" and (phi_list is None or i >= len(phi_list)):
                        # A random walk can run back into itself. Redraw angles that
                        # would put this residue's backbone or CB onto the chain.
                        (current_phi, current_psi), clear = _avoid_backbone_crossing(
                            prev_c_coord,
                            n_coord,
                            ca_coord,
                            (current_phi, current_psi),
                            residue_coordinates,
                            i,
                            functools.partial(
                                _draw_random_angles, res_name, next_res_name, is_d, drift, rng
                            ),
                            has_cb,
                            functools.partial(
                                _is_ramachandran_outlier, res_name, next_res_name, is_d
                            ),
                        )
                        if not clear and restart < CROSSING_MAX_RESTARTS:
                            trapped = True
                            break

                    # Place C(i) using PHI
                    c_coord = _place_atom_with_dihedral(
                        prev_c_coord, n_coord, ca_coord, BOND_LENGTH_CA_C, ANGLE_N_CA_C, current_phi
                    )

                chosen_psi[i] = current_psi

                # -- Place Oxygen (O) explicitly --
                # The O atom is placed relative to N, CA, C.
                # Rationale: In the legacy implementation and for parity with the
                # BatchedGenerator, we use a fixed 180.0 degree dihedral.
                o_dihedral = 180.0
                o_coord = _place_atom_with_dihedral(
                    n_coord, ca_coord, c_coord, BOND_LENGTH_C_O, ANGLE_CA_C_O, o_dihedral
                )

                # -- Store coordinates for next iteration ----------------------------
                residue_coordinates[i] = {
                    "N": n_coord,
                    "CA": ca_coord,
                    "C": c_coord,
                    "O": o_coord,
                }

                # -- Biotite reference template ---------------------------------------
                template_res_name = res_name
                if res_name in ["HID", "HIE", "HIP"]:
                    template_res_name = "HIS"
                elif res_name in L_TO_D_MAPPING.values():
                    d_to_l = {v: k for k, v in L_TO_D_MAPPING.items()}
                    template_res_name = d_to_l[res_name]

                # DATA INTEGRITY - Template Caching:
                # Fetching residue templates via struc.info.residue() is expensive.
                # We use a global cache to avoid parsing Biotite's internal databases
                # for every residue in every chain.
                if template_res_name in _RESIDUE_TEMPLATE_CACHE:
                    ref_res_template = _RESIDUE_TEMPLATE_CACHE[template_res_name].copy()
                else:
                    try:
                        # Parse once and cache
                        fresh_template = struc.info.residue(template_res_name)
                        _RESIDUE_TEMPLATE_CACHE[template_res_name] = fresh_template
                        ref_res_template = fresh_template.copy()
                    except KeyError:
                        logger.warning(f"Residue {res_name} not found in Biotite info, skipping.")
                        continue

                # Remove terminal atoms
                if i < sequence_length - 1 or (cyclic and len(chain_sequences) == 1):
                    ref_res_template = ref_res_template[ref_res_template.atom_name != "OXT"]
                    ref_res_template = ref_res_template[ref_res_template.atom_name != "HXT"]

                if i > 0 or (cyclic and len(chain_sequences) == 1):
                    ref_res_template = ref_res_template[ref_res_template.atom_name != "H2"]
                    ref_res_template = ref_res_template[ref_res_template.atom_name != "H3"]
                    if res_name == "PRO":
                        ref_res_template = ref_res_template[ref_res_template.atom_name != "H"]

                # Rotamer selection
                # The rotamer set is chosen from the residue's actual phi (not the
                # requested conformation label) using the same rule as the validator,
                # so random/PPII/turn residues also get backbone-appropriate rotamers.
                rotamers = None
                backbone_class = rotamer_backbone_class(current_phi) or res_conformation
                if res_name in BACKBONE_DEPENDENT_ROTAMER_LIBRARY:
                    if backbone_class in BACKBONE_DEPENDENT_ROTAMER_LIBRARY[res_name]:
                        rotamers = BACKBONE_DEPENDENT_ROTAMER_LIBRARY[res_name][backbone_class]
                if rotamers is None and res_name in ROTAMER_LIBRARY:
                    rotamers = ROTAMER_LIBRARY[res_name]

                if rotamers:
                    weights = [float(r.get("prob", 0.0)) for r in rotamers]  # type: ignore[arg-type]
                    selected_rotamer = rng.choices(rotamers, weights=weights, k=1)[0]

                    # Apply every chi angle of the chosen rotamer (chi1..chi4), not just
                    # chi1, so the side chain actually matches a library rotamer. The
                    # validator checks all chi angles against the same library.
                    apply_rotamer_chis(ref_res_template, selected_rotamer, res_name)

                # -- Superimpose template onto constructed backbone frame -------------
                template_backbone_n = ref_res_template[ref_res_template.atom_name == "N"]
                template_backbone_ca = ref_res_template[ref_res_template.atom_name == "CA"]
                template_backbone_c = ref_res_template[ref_res_template.atom_name == "C"]
                mobile_backbone_from_template = (
                    template_backbone_n + template_backbone_ca + template_backbone_c
                )

                if len(mobile_backbone_from_template) != 3:
                    raise ValueError(
                        f"Reference residue template for {res_name} is missing required "
                        f"backbone atoms (N, CA, C) for superimposition. "
                        f"Found atoms: {list(mobile_backbone_from_template.atom_name)}"
                    )

                target_backbone_constructed = struc.array(
                    [
                        struc.Atom(
                            n_coord,
                            atom_name="N",
                            res_id=res_id,
                            res_name=res_name,
                            element="N",
                            hetero=False,
                        ),
                        struc.Atom(
                            ca_coord,
                            atom_name="CA",
                            res_id=res_id,
                            res_name=res_name,
                            element="C",
                            hetero=False,
                        ),
                        struc.Atom(
                            c_coord,
                            atom_name="C",
                            res_id=res_id,
                            res_name=res_name,
                            element="C",
                            hetero=False,
                        ),
                    ]
                )

                _, transformation = superimpose_biotite(
                    target_backbone_constructed, mobile_backbone_from_template
                )
                transformed_res = ref_res_template
                transformed_res.coord = transformation.apply(transformed_res.coord)
                transformed_res.hetero[:] = False

                o_mask = transformed_res.atom_name == "O"
                if o_mask.any():
                    transformed_res.coord[o_mask] = o_coord

                # D-amino acid chiral mirroring
                if is_d and res_name != "GLY":
                    vec1 = c_coord - ca_coord
                    vec2 = n_coord - ca_coord
                    normal = np.cross(vec1, vec2)
                    normal /= np.linalg.norm(normal)
                    backbone_names = {"N", "CA", "C"}
                    for atom_idx in range(len(transformed_res)):
                        if transformed_res.atom_name[atom_idx] not in backbone_names:
                            p = transformed_res.coord[atom_idx]
                            w = p - ca_coord
                            dist_to_plane = np.dot(w, normal)
                            transformed_res.coord[atom_idx] = p - 2 * dist_to_plane * normal

                # -- Assign residue metadata ------------------------------------------
                transformed_res.res_id[:] = res_id
                if is_d:
                    transformed_res.res_name[:] = L_TO_D_MAPPING.get(res_name, res_name)
                else:
                    transformed_res.res_name[:] = res_name
                transformed_res.chain_id[:] = chain_id

                # Add intent annotation for metadata generation
                if "conformation_intent" not in transformed_res.get_annotation_categories():
                    transformed_res.set_annotation(
                        "conformation_intent", np.array([res_conformation] * len(transformed_res))
                    )
                else:
                    transformed_res.conformation_intent[:] = res_conformation

                if i == 0:
                    current_chain_array = transformed_res.copy()
                else:
                    current_chain_array += transformed_res

            if not trapped:
                break

        # Put every carbonyl O(i) and amide H(i+1) in its peptide plane now that
        # all backbone atoms are known (psi for residue i is only fixed once
        # N(i+1) has been placed).
        if current_chain_array.array_length() > 0:
            _place_chain_peptide_plane_atoms(
                current_chain_array, cyclic=cyclic and len(chain_sequences) == 1
            )
            _place_c_terminal_carboxyl(current_chain_array)

        # Center the chain at its own origin before applying offset
        # This ensures offset_step correctly separates the mass centers.
        # Only do this if the chain itself is large enough to risk overflow.
        if current_chain_array.array_length() > 0:
            if np.any(np.abs(current_chain_array.coord) > 500.0):
                logger.info(f"Chain {chain_id} coordinates approach PDB limits. Centering.")
                chain_centroid = np.mean(current_chain_array.coord, axis=0)
                current_chain_array.coord -= chain_centroid

        # Apply spatial offset to the whole chain
        current_chain_array.coord += chain_idx * offset_step

        if chain_idx == 0:
            complex_array = current_chain_array.copy()
        else:
            complex_array += current_chain_array

    # EDUCATIONAL NOTE - PDB Coordinate Range Limits:
    # Standard PDB format uses F8.3 for coordinates, which means they must fit
    # within (-1000.0, 9999.9). For very large structures (e.g., 1000+ residues),
    # accumulated geometry can easily exceed -1000.0. We center the structure
    # at the origin if it approaches these limits (>500.0A in any dimension).
    #
    # CRITICAL MAINTENANCE NOTE:
    # -------------------------
    # Only center if absolutely necessary (overflow risk). Many tests (parity,
    # structural invariants) rely on the structure starting at [0,0,0].
    # DO NOT remove the conditional check or center by default, as this will
    # break the internal consistency between serial and batched generators.
    if complex_array.array_length() > 0:
        if np.any(np.abs(complex_array.coord) > 500.0):
            logger.info("Structure coordinates approach PDB limits (>500A). Centering at origin.")
            centroid = np.mean(complex_array.coord, axis=0)
            complex_array.coord -= centroid

    # Each rotamer was drawn before the residues after it existed, so re-draw any
    # side chain that ended up overlapping another residue (see clash_repair).
    if complex_array.array_length() > 0:
        resolve_sidechain_clashes(complex_array, rng)

    return complex_array


def _apply_biophysical_mods(
    peptide: struc.AtomArray,
    optimize_sidechains: bool,
    cap_termini: bool,
    cyclic: bool,
    ph: float,
    metal_ions: str,
    rng: random.Random | None = None,
) -> tuple[struc.AtomArray, list[dict]]:
    """Apply post-construction biophysical modifications in-place on a copy.

    Order of application matches the original generator logic:
    1. Monte Carlo sidechain optimization (if requested)
    2. ACE/NME terminal capping (disabled for cyclic peptides)
    3. pH-dependent protonation state titration
    4. Automatic metal-ion injection (Zn coordination motifs)

    Args:
        peptide: Input AtomArray.
        optimize_sidechains: Run Monte Carlo rotamer packing.
        cap_termini: Add ACE/NME caps (ignored when ``cyclic=True``).
        cyclic: Skip capping for cyclic peptides.
        ph: Solution pH for histidine protonation state assignment.
        metal_ions: ``'auto'`` detects Zn coordination sites; any other value skips.

    Returns:
        Tuple[struc.AtomArray, List[Dict]]: Modified AtomArray and coordination sites.

    """
    # EDUCATIONAL NOTE - Biophysical Realism (Phase 2):
    # We apply chemical modifications after geometric construction/packing but BEFORE
    # energy minimization. Correct protonation states (pH) are critical for
    # correct electrostatics in the forcefield.

    # EDUCATIONAL NOTE - Side-Chain Optimization:
    # If requested, run Monte Carlo optimization to fix steric clashes.
    # This is "Phase 1" of biophysical realism.
    if optimize_sidechains:
        logger.info("Running side-chain optimization...")
        peptide = run_optimization(peptide)

    # 1. Terminal Capping (ACE/NME) - cyclic peptides are naturally capped.
    if cap_termini and not cyclic:
        peptide = biophysics.cap_termini(peptide)

    # 2. pH Titration (Protonation States)
    peptide = biophysics.apply_ph_titration(peptide, ph=ph, rng=rng)

    # EDUCATIONAL NOTE - Metal Ion Coordination (Phase 15):
    # Inorganic cofactors like Zinc (Zn2+) are automatically detected.
    # If a coordination motif is found (Cys/His clusters), the ion is
    # injected and harmonic constraints are applied in the physics module.
    #
    # TECHNICAL NOTE - Detection Threshold:
    # During initial generation, we use a lenient threshold (40.0 Angstroms)
    # to catch potential clusters even in extended random-coil conformations.
    # The physics module will later regularize these distances.
    sites: list[dict] = []
    if metal_ions == "auto":
        from .cofactors import add_metal_ion, find_metal_binding_sites

        sites = find_metal_binding_sites(peptide, distance_threshold=40.0)
        for site in sites:
            peptide = add_metal_ion(peptide, site)

    return peptide, sites


def _do_energy_minimization(
    peptide: struc.AtomArray,
    sequence: list[str],
    forcefield: str,
    minimization_k: float,
    minimization_max_iter: int,
    cyclic: bool,
    equilibrate: bool,
    equilibrate_steps: int,
    solvent_model: str,
    solvent_padding: float,
    keep_solvent: bool,
    coordination: list[dict] | None = None,
    platform: str | None = None,
    precision: str | None = None,
    seed: int | None = None,
    disulfides: list[tuple[int, int]] | None = None,
) -> tuple[str | None, struc.AtomArray, bool]:
    """Perform OpenMM energy minimization and optional MD equilibration.

    This function orchestrates the physical refinement of the geometric
    structure. It handles format switching for massive proteins,
    coordinate transfer, and metadata restoration.

    Args:
        peptide: Initial geometric AtomArray.
        sequence: List of residue names (intent).
        forcefield: OpenMM forcefield file.
        minimization_k: Convergence tolerance.
        minimization_max_iter: Iteration limit.
        cyclic: Head-to-tail closure.
        equilibrate: Run MD simulation.
        equilibrate_steps: MD step count.
        solvent_model: implicit vs explicit.
        solvent_padding: Box size (nm).
        keep_solvent: Preserved HOH atoms.
        coordination: Metal binding sites.
        platform: OpenMM platform.
        precision: OpenMM precision.
        seed: If given, physics is run reproducibly (see EnergyMinimizer).
        disulfides: Named cysteine pairs to bond, as residue numbers. None
            keeps automatic detection by sulfur proximity during
            minimization. An empty list bonds nothing and suppresses
            that automatic detection.

    Returns:
        Tuple of (PDB atomic content string or None, final AtomArray,
        whether minimization succeeded). The content is also None for a
        successful massive-structure run, which bridges through CIF, so
        callers that care about failure must use the success flag.
    """

    logger.info("Running energy minimization (OpenMM)...")

    # EDUCATIONAL NOTE - Energy Minimization (Phase 2):
    # Even with high-quality rotamers, the initial assembly may contain subtle
    # steric clashes. We use the OpenMM physics engine to perform a local
    # energy minimization, "relaxing" the structure into a physically plausible
    # state. This is required for NMR simulation and CD prediction.

    # Named pairs go to the physics engine as they are. With none named,
    # pass None so minimization keeps detecting pairs by sulfur proximity.
    current_disulfides = disulfides

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            # TECHNICAL NOTE - Format Selection for Minimization Bridge:
            # Standard PDB format fails at 100,000 atoms or +/-1000 A coordinates.
            # We automatically switch to mmCIF (.cif) for the internal bridge
            # between our generator and the OpenMM physics engine if the structure
            # is too large for the legacy PDB format.
            is_massive = peptide.array_length() > 90000 or np.any(np.abs(peptide.coord) > 900.0)
            bridge_ext = ".cif" if is_massive else ".pdb"

            input_path = os.path.join(tmpdir, f"pre_min{bridge_ext}")
            output_path = os.path.join(tmpdir, f"post_min{bridge_ext}")

            # Prepare bridge file
            # EDUCATIONAL NOTE - Hydrogen Stripping:
            # We strip existing hydrogens before minimization to allow OpenMM
            # to place them according to the forcefield's ideal geometry.
            # This prevents clashes between NeRF-placed and OpenMM-placed hydrogens.
            peptide_to_save = peptide[peptide.element != "H"]

            if is_massive:
                from biotite.structure.io.pdbx import CIFFile, set_structure

                cif_tmp = CIFFile()
                set_structure(cif_tmp, peptide_to_save)
                cif_tmp.write(input_path)
            else:
                pdb_file_out = pdb.PDBFile()
                pdb_file_out.set_structure(peptide_to_save)
                pdb_file_out.write(input_path)

            minimizer = EnergyMinimizer(
                forcefield_name=forcefield,
                solvent_model=solvent_model,
                box_size=solvent_padding,
                platform_name=platform,
                precision=precision,
                seed=seed,
            )

            if equilibrate:
                logger.info(
                    f"Running MD Equilibration ({equilibrate_steps} steps). "
                    "This includes minimization."
                )
                success = minimizer.equilibrate(
                    input_path,
                    output_path,
                    steps=equilibrate_steps,
                    cyclic=cyclic,
                    disulfides=current_disulfides,
                    coordination=coordination,
                )
            else:
                success = minimizer.add_hydrogens_and_minimize(
                    input_path,
                    output_path,
                    max_iterations=minimization_max_iter,
                    tolerance=minimization_k,
                    cyclic=cyclic,
                    disulfides=current_disulfides,
                    coordination=coordination,
                    structure=peptide,
                )

            if not success:
                logger.error("Minimization failed. Returning un-minimized structure.")
                return None, peptide, False

            logger.info("Minimization/Equilibration successful.")

            # Read back minimized structure
            atomic_and_ter_content: str | None = None
            if is_massive:
                from biotite.structure.io.pdbx import CIFFile, get_structure

                cif_read = CIFFile.read(output_path)
                peptide = get_structure(cif_read, model=1, extra_fields=["b_factor", "occupancy"])
                # CIF files don't have the same "atomic content block" as PDB
                atomic_and_ter_content = None
            else:
                with open(output_path) as f:
                    atomic_and_ter_content = f.read()
                pdb_file_read = pdb.PDBFile.read(output_path)
                peptide = pdb_file_read.get_structure(model=1)

            # EDUCATIONAL NOTE - Explicit Solvent Pruning:
            # When researchers request explicit solvent (TIP3P), OpenMM simulates the peptide
            # floating in a dense box of thousands of water molecules.
            # While this is biophysically accurate during minimization, leaving 10,000+
            # waters in a structure makes it difficult to parse or feed into AI models.
            #
            # Thus, if the user did not specify --keep-solvent, we strip HOH residues here.
            if solvent_model == "explicit" and not keep_solvent:
                logger.info(
                    "Stripping thousands of explicit water molecules (HOH) from the final structure..."
                )
                peptide = peptide[peptide.res_name != "HOH"]

                # Regenerate PDB content string if needed (for PDB output only)
                if not is_massive:
                    peptide.atom_id = np.arange(1, peptide.array_length() + 1)
                    pdb_file_out = pdb.PDBFile()
                    pdb_file_out.set_structure(peptide)
                    string_io = io.StringIO()
                    pdb_file_out.write(string_io)
                    atomic_and_ter_content = string_io.getvalue()

            # RESTORE PTM AND D-AMINO ACID NAMES:
            # OpenMM reverts SEP->SER and DAL->ALA; restore for consistency.
            # We map names from the original 'flat_sequence' (generated intent)
            # back to the physics-refined coordinates.
            try:
                unique_res_ids = np.unique(peptide.res_id)
                n_seq = len(sequence)
                n_min = len(unique_res_ids)
                start_offset = 0
                if n_min > 0:
                    mask_first = peptide.res_id == unique_res_ids[0]
                    if np.any(mask_first) and peptide.res_name[mask_first][0] == "ACE":
                        start_offset = 1

                # Build a mapping: PDB residue-number -> target name (intent)
                ptm_rename_map: dict = {}
                if n_min >= n_seq + start_offset:
                    for idx, res_name_target in enumerate(sequence):
                        rid = unique_res_ids[idx + start_offset]

                        # Normalize intent: D-ALA -> DAL for lookup in NON_STANDARD_RESIDUES
                        intent_name = res_name_target
                        if intent_name.startswith("D-") and intent_name[2:] in L_TO_D_MAPPING:
                            intent_name = L_TO_D_MAPPING[intent_name[2:]]

                        if intent_name in NON_STANDARD_RESIDUES:
                            mask = peptide.res_id == rid
                            peptide.res_name[mask] = intent_name
                            ptm_rename_map[int(rid)] = intent_name

                # Patch the PDB string if we are in legacy mode
                if ptm_rename_map and not is_massive and atomic_and_ter_content:
                    patched_lines = []
                    for line in atomic_and_ter_content.splitlines():
                        if line.startswith(("ATOM", "HETATM")) and len(line) >= 26:
                            try:
                                line_res_id = int(line[22:26].strip())
                                if line_res_id in ptm_rename_map:
                                    new_name = f"{ptm_rename_map[line_res_id]:>3}"
                                    line = line[:17] + new_name + line[20:]
                            except (ValueError, IndexError):
                                pass
                        patched_lines.append(line)
                    atomic_and_ter_content = "\n".join(patched_lines) + "\n"

            except Exception as ptm_err:
                logger.warning(f"Failed to restore non-standard names: {ptm_err}")

            return atomic_and_ter_content, peptide, True

    except InvalidDisulfideError:
        # A named pair that cannot be bonded is the caller's error. It
        # must reach the caller, not turn into an un-minimized structure
        # that still carries SSBOND records for the pair.
        raise
    except Exception as e:
        logger.error(f"Error during minimization workflow: {e}")
        return None, peptide, False


def _assemble_output(
    peptide: struc.AtomArray,
    atomic_and_ter_content: str | None,
    sequence_length: int,
    cyclic: bool,
    rng: random.Random | None = None,
    output_format: str = "pdb",
    disulfides: list[tuple[int, int]] | None = None,
) -> str | bytes:
    """Assemble the final structure string or bytes with realistic metadata.

    This function is the final stage of the generation pipeline. It takes
    the geometric coordinates (AtomArray) and the optional physical
    refinement output (PDB string), and merges them with biophysical
    metadata like B-factors and occupancies.

    TECHNICAL ARCHITECTURE:
    The assembly process is 'polyglot', meaning it can output multiple
    formats from the same in-memory representation. For modern formats
    (CIF/BCIF), it operates directly on the AtomArray to avoid PDB field
    width limitations. For legacy PDB, it performs a line-by-line patching
    operation to ensure high-fidelity metadata insertion.

    Args:
        peptide: Final AtomArray (minimized or raw).
        atomic_and_ter_content: Raw ATOM-block PDB string from OpenMM, or ``None``.
        sequence_length: Number of residues (used for PDB header metadata).
        cyclic: Whether to add a head-to-tail CONECT record.
        output_format: "pdb", "cif", or "bcif".
        disulfides: Named pairs as structure residue IDs. When given, the
            SSBOND and CONECT records list the named pairs whose final
            SG-SG distance is a bond distance. An empty list bonds
            nothing and suppresses detection. When None, pairs are
            detected from sulfur distances as before.

    Returns:
        Complete structure file as a string (pdb/cif) or bytes (bcif).
    """
    # -- Step 1: Initialize Metadata & Atom IDs ------------------------------
    # BIOPHYSICAL ANALYSIS: Identifying protein atoms for ATOM vs HETATM tagging.
    # SEC/PTM Fix: Treat SEC and common PTMs as part of the protein chain (ATOM)
    is_protein = ~peptide.hetero | np.isin(peptide.res_name, ["SEC", "SEP", "TPO", "PTR"])
    protein_res_ids = peptide.res_id[is_protein]
    protein_res_ids_set = set(protein_res_ids)
    max_protein_res_id = np.max(protein_res_ids) if len(protein_res_ids) > 0 else 0
    total_residues = np.max(peptide.res_id) if len(peptide.res_id) > 0 else 0

    # DATA INTEGRITY: Ensure peptide has all required annotation categories.
    # These are required for modern formats like CIF and BCIF where annotations
    # are stored as explicit columns rather than fixed-width text fields.
    if "b_factor" not in peptide.get_annotation_categories():
        peptide.set_annotation("b_factor", np.zeros(peptide.array_length()))
    if "occupancy" not in peptide.get_annotation_categories():
        peptide.set_annotation("occupancy", np.ones(peptide.array_length()))
    if "atom_id" not in peptide.get_annotation_categories():
        peptide.set_annotation("atom_id", np.arange(1, peptide.array_length() + 1))

    # EDUCATIONAL NOTE - Adding Realistic B-factors:
    # Biotite sets all B-factors to 0.00 by default. We post-process the PDB string
    # (or the AtomArray for CIF) to replace these with realistic values based on
    # atom type, position, and residue type. This makes the output look more professional.

    # EDUCATIONAL NOTE - Adding Realistic Occupancy:
    # Similarly, biotite sets all occupancy values to 1.00. We calculate realistic
    # occupancy values (0.85-1.00) that correlate with B-factors and reflect disorder.

    # -- Step 2: Biophysical Calculations (AtomArray level) -------------------
    # GEOMETRIC FLEXIBILITY: Predict Order Parameters (S2) to derive B-factors.
    # The S2 parameter (0.0 to 1.0) represents the degree of spatial restriction
    # of a chemical bond. We use it here to simulate realistic thermal motion.
    sec_mask = peptide.res_name == "SEC"
    se_mask = (peptide.atom_name == "SE") & sec_mask

    if sec_mask.any():
        # Temporary renaming for compatibility with SASA-based S2 predictors.
        peptide.res_name[sec_mask] = "CYS"
        if se_mask.any():
            peptide.atom_name[se_mask] = "SG"
            peptide.element[se_mask] = "S"

    s2_map = predict_order_parameters(peptide)

    # RESTORATION: Revert temporary SEC names back to their chemical identity.
    if sec_mask.any():
        peptide.res_name[sec_mask] = "SEC"
        if se_mask.any():
            peptide.atom_name[se_mask] = "SE"
            peptide.element[se_mask] = "SE"

    # PERFORMANCE OPTIMIZATION - Vectorized Metadata Calculation:
    # Instead of a Python loop over every atom, we use NumPy vectorized
    # operations to calculate B-factors and occupancies.
    backbone_atoms = {"N", "CA", "C", "O", "H", "HA"}
    backbone_mask = np.isin(peptide.atom_name, list(backbone_atoms))

    # 1. Map S2 values to all atoms
    unique_res_ids = np.unique(peptide.res_id)
    max_res_id = int(np.max(unique_res_ids))
    s2_lookup = np.full(max_res_id + 1, 0.85)
    for rid, val in s2_map.items():
        if rid <= max_res_id:
            s2_lookup[int(rid)] = val

    s2_values = s2_lookup[peptide.res_id.astype(int)]

    # Calculate distance from termini for biased metadata (B-factors and occupancy)
    norm_res_id = (peptide.res_id.astype(float) - 1.0) / max(total_residues - 1, 1)
    dist_from_term = np.minimum(
        norm_res_id, (total_residues - peptide.res_id.astype(float)) / max(total_residues - 1, 1)
    )

    # 2. Vectorized B-factor calculation
    b_factors = 100.0 * (1.0 - s2_values) + 5.0
    b_factors[~backbone_mask] *= 1.5
    b_factors[peptide.res_name == "GLY"] += 5.0
    b_factors[peptide.res_name == "PRO"] -= 3.0

    # SCIENTIFIC ENHANCEMENT: Secondary Structure Bias
    # We use the explicit conformational intent (stored during construction)
    # to ensure B-factors reflect the intended biophysical properties.
    if "conformation_intent" in peptide.get_annotation_categories():
        intent = cast(np.ndarray, peptide.get_annotation("conformation_intent"))
        is_loop = np.isin(intent, ["random", "coil", "turn"])
        is_helix = np.isin(intent, ["alpha", "310", "pi"])
        is_sheet = np.isin(intent, ["beta", "extended"])

        # Explicitly boost loop B-factors to reflect higher flexibility
        b_factors[is_loop] += 12.0
        # Dampen structured regions
        b_factors[is_helix] -= 3.0
        b_factors[is_sheet] -= 1.0
    else:
        # Fallback to SSE annotation if intent is missing (e.g. externally loaded PDB)
        try:
            sse: np.ndarray = struc.annotate_sse(peptide)
            if sse is not None and len(sse) > 0:
                unique_ids = np.unique(peptide.res_id)
                sse_lookup = dict(zip(unique_ids, sse))
                atom_sse = np.array([sse_lookup.get(rid, "C") for rid in peptide.res_id])
                b_factors[atom_sse == "C"] += 10.0
                b_factors[atom_sse == "H"] -= 2.0
        except Exception:
            pass

    # Termini bias (Universal pattern: ends are more flexible)
    # We use a very localized bias (power of 4) and a smaller magnitude (5.0)
    # to ensure it only affects the first/last few residues and doesn't
    # overshadow the secondary structure contrast.
    b_factors += 5.0 * (1.0 - dist_from_term * 2.0) ** 4

    # Use localized rng if provided, otherwise numpy's global random
    if rng:
        noise_bf = np.array([rng.uniform(-2.0, 2.0) for _ in range(len(b_factors))])
    else:
        noise_bf = np.random.uniform(-2.0, 2.0, len(b_factors))
    b_factors += noise_bf
    b_factors = np.clip(b_factors, 5.0, 99.0)
    peptide.b_factor = np.round(b_factors, 2)

    # 3. Vectorized Occupancy calculation
    occupancies = np.where(backbone_mask, 0.98, 0.95)
    occupancies -= 0.10 * (1.0 - dist_from_term)

    res_mask_1 = np.isin(peptide.res_name, ["GLY", "SER", "ASN", "GLN"])
    res_mask_2 = np.isin(peptide.res_name, ["PRO", "TRP", "PHE"])
    occupancies[res_mask_1] -= 0.03
    occupancies[res_mask_2] += 0.02

    norm_bf = (b_factors - 5.0) / 55.0
    occupancies -= 0.08 * norm_bf
    if rng:
        noise_occ = np.array([rng.uniform(-0.01, 0.01) for _ in range(len(occupancies))])
    else:
        noise_occ = np.random.uniform(-0.01, 0.01, len(occupancies))
    occupancies += noise_occ
    occupancies = np.clip(occupancies, 0.85, 1.00)
    peptide.occupancy = np.round(occupancies, 2)

    # -- Step 3: Format-Specific Export -------------------------------------
    if output_format in ["cif", "bcif"]:
        if output_format == "bcif":
            # BinaryCIF export for high-performance AI and web visualization.
            bcif_file = BinaryCIFFile()
            set_structure(bcif_file, peptide)
            out_bytes = io.BytesIO()
            bcif_file.write(out_bytes)
            return out_bytes.getvalue()
        else:
            # Standard mmCIF (PDBx) export for modern structural biology databases.
            cif_file = CIFFile()
            set_structure(cif_file, peptide)
            out_str = io.StringIO()
            cif_file.write(out_str)
            return out_str.getvalue()

    # -- Step 4: PDB Standard Assembly --------------------------------------
    # If no minimization was performed, we convert the AtomArray to PDB format.
    if atomic_and_ter_content is None:
        pdb_file_out = pdb.PDBFile()
        # This call can fail if coordinates exceed +/-1000A, but that is handled
        # at the CLI level by recommending CIF format for massive proteins.
        pdb_file_out.set_structure(peptide)
        string_io = io.StringIO()
        pdb_file_out.write(string_io)
        atomic_and_ter_content = string_io.getvalue()
    else:
        # Patch the existing PDB string from OpenMM with updated B-factors/Occupancies.
        # This ensures consistency even if OpenMM provided its own PDB output.
        atomic_and_ter_content = extract_atomic_content(atomic_and_ter_content)
        processed_lines = []
        atom_id_to_idx = {int(aid): i for i, aid in enumerate(peptide.atom_id)}

        for line in atomic_and_ter_content.splitlines():
            if line.startswith("ATOM") or line.startswith("HETATM"):
                # Always pad to 80 chars for standard compatibility
                line = line.ljust(80)

                # DATA INTEGRITY: Ensure occupancy (54-60) and B-factor (60-66) columns are not empty.
                # This is critical for Biotite 1.5.0 and other strict PDB parsers.
                if not line[54:60].strip():
                    line = line[:54] + "  1.00" + line[60:]
                if not line[60:66].strip():
                    line = line[:60] + "  0.00" + line[66:]

                serial_str = line[6:11].strip()
                if serial_str:
                    serial = int(serial_str)
                    if serial in atom_id_to_idx:
                        idx = atom_id_to_idx[serial]
                        bf = peptide.b_factor[idx]
                        occ = peptide.occupancy[idx]
                        # Patch with realistic metadata
                        line = line[:54] + f"{occ:6.2f}{bf:6.2f}" + line[66:]

                        # EDUCATIONAL NOTE - HETATM vs ATOM:
                        # OpenMM's PDB writer may output non-standard amino acids (like PTMs)
                        # as HETATM. We forcefully convert them back to ATOM if they are part
                        # of the main polymer chain to ensure compatibility with standard viewers.
                        res_num_str = line[22:26].strip()
                        if res_num_str:
                            res_num = int(res_num_str)
                            if res_num in protein_res_ids_set and line.startswith("HETATM"):
                                line = "ATOM  " + line[6:]

            processed_lines.append(line)
        atomic_and_ter_content = "\n".join(processed_lines) + "\n"

    # Sanitize and add PDB markers (TER, CONECT)
    lines = atomic_and_ter_content.strip().splitlines()
    if not lines:
        return atomic_and_ter_content

    # EDUCATIONAL NOTE - PDB Termination (TER):
    # Ensure a proper TER record exists to separate polymer from ligands/solvent.
    # PDB standard: TER follows the last atom of the polymer chain.
    # Find the last protein atom to insert TER
    last_atom_serial = 0
    last_protein_atom_line: str | None = None
    for line in lines:
        if line.startswith("ATOM"):
            serial_str = line[6:11].strip()
            try:
                serial = int(serial_str)
                if serial > last_atom_serial:
                    last_atom_serial = serial
                    last_protein_atom_line = line
            except ValueError:
                continue

    has_ter = any(line_str.startswith("TER") for line_str in lines)
    if not has_ter and last_protein_atom_line is not None:
        ter_atom_num = last_atom_serial + 1
        ter_res_name = last_protein_atom_line[17:20].strip()
        ter_chain_id = last_protein_atom_line[21].strip()
        ter_res_num = int(last_protein_atom_line[22:26].strip())

        ter_record = (
            f"TER   {ter_atom_num: >5}      {ter_res_name: >3} {ter_chain_id: <1}{ter_res_num: >4}"
        ).ljust(80)

        # Standard insertion after last ATOM
        last_atom_idx = -1
        for idx, line_str in enumerate(lines):
            if line_str.startswith("ATOM"):
                last_atom_idx = idx

        if last_atom_idx != -1:
            lines.insert(last_atom_idx + 1, ter_record)
            atomic_and_ter_content = "\n".join(lines) + "\n"

    padded_lines = [line.ljust(80) for line in atomic_and_ter_content.splitlines()]
    final_atomic_content_block = "\n".join(padded_lines).strip()

    # EDUCATIONAL NOTE - Connectivity (CONECT & SSBOND):
    # Generate records for cyclic peptides and disulfide bonds.
    # SSBOND records specifically annotate covalent sulfur-sulfur bridges.
    n_term_serial = None
    c_term_serial = None
    sg_serials: dict[int, int] = {}
    for i in range(peptide.array_length()):
        res_num = peptide.res_id[i]
        atom_name = peptide.atom_name[i]
        serial = peptide.atom_id[i]
        if cyclic:
            if res_num == 1 and atom_name == "N":
                n_term_serial = serial
            if res_num == max_protein_res_id and atom_name == "C":
                c_term_serial = serial
        if peptide.res_name[i] in ("CYS", "CYX", "DCY") and atom_name == "SG":
            sg_serials[res_num] = serial

    conect_records = []
    if cyclic and n_term_serial and c_term_serial:
        conect_records.append(f"CONECT{n_term_serial:5d}{c_term_serial:5d}".ljust(80))

    if disulfides is None:
        disulfides = _detect_disulfide_bonds(peptide)
    else:
        # Named pairs are not re-detected from sulfur distances, which
        # would add records for any other sulfurs that happen to end up
        # close and can put one cysteine in several SSBOND records. They
        # are still checked against the final coordinates: a pair whose
        # sulfurs never came together, for example because minimization
        # failed, gets no SSBOND or CONECT record claiming a bond the
        # structure does not have. generate_pdb_content turns that case
        # into a visible error for the caller.
        disulfides = _formed_named_disulfides(peptide, disulfides)
    ssbond_records = _generate_ssbond_records(disulfides, chain_id="A")

    if disulfides:
        for r1, r2 in disulfides:
            s1 = sg_serials.get(r1)
            s2 = sg_serials.get(r2)
            if s1 and s2:
                conect_records.append(f"CONECT{s1:5d}{s2:5d}".ljust(80))
                conect_records.append(f"CONECT{s2:5d}{s1:5d}".ljust(80))

    conect_block = "\n".join(conect_records)
    if conect_block:
        conect_block += "\n"

    return assemble_pdb_content(
        final_atomic_content_block,
        sequence_length,
        command_args=None,
        extra_records=ssbond_records if ssbond_records else None,
        conect_records=conect_block if conect_block else None,
    )


def _assemble_pdb_output(
    peptide: struc.AtomArray,
    atomic_and_ter_content: str | None,
    sequence_length: int,
    cyclic: bool,
    rng: random.Random | None = None,
) -> str:
    """Backward compatibility wrapper for _assemble_output."""
    return cast(
        str,
        _assemble_output(
            peptide, atomic_and_ter_content, sequence_length, cyclic, rng, output_format="pdb"
        ),
    )


def generate_pdb_content(
    length: int | None = None,
    sequence_str: str | None = None,
    use_plausible_frequencies: bool = False,
    conformation: str = "alpha",
    structure: str | None = None,
    optimize_sidechains: bool = False,
    minimize_energy: bool = False,
    forcefield: str = "amber14-all.xml",
    solvent_model: str = "obc2",
    solvent_padding: float = 1.0,
    keep_solvent: bool = False,
    seed: int | None = None,
    ph: float = 7.4,
    cap_termini: bool = False,
    equilibrate: bool = False,
    equilibrate_steps: int = 1000,
    metal_ions: str = "auto",
    minimization_k: float = 10.0,  # Tolerance
    minimization_max_iter: int = 0,  # 0 = unlimited
    cis_proline_frequency: float = 0.05,  # Probability of Cis-Proline (0.05 = 5%)
    phosphorylation_rate: float = 0.0,  # Probability of S/T/Y phosphorylation
    cyclic: bool = False,  # Head-to-Tail cyclization
    drift: float = 0.0,  # Torsion angle perturbation in degrees
    phi_list: list[float] | None = None,  # Explicit Phi angles
    psi_list: list[float] | None = None,  # Explicit Psi angles
    omega_list: list[float] | None = None,  # Explicit Omega angles
    platform: str | None = None,  # OpenMM platform override
    precision: str | None = None,  # OpenMM precision override
    output_format: str = "pdb",  # Output format: pdb, cif, bcif
    disulfides: list[tuple[int, int]] | None = None,
) -> str | bytes:
    r"""Generates a realistic protein structure in PDB, mmCIF, or BinaryCIF format.

    EDUCATIONAL NOTE - New Feature: Cyclic Peptides
    Cyclic peptides have their N-terminus bonded to their C-terminus.
    This modification increases metabolic stability and is common in
    therapeutic peptides (e.g., Cyclosporin).

    Args:
        length: Number of residues (ignored if sequence_str provided)
        sequence_str: Explicit amino acid sequence (1-letter or 3-letter codes)
        use_plausible_frequencies: Use biologically realistic amino acid frequencies
        conformation: Default secondary structure conformation.
                     Options: 'alpha', 'beta', 'ppii', 'extended', 'random'
                     Default: 'alpha' (alpha helix)
                     Used for all residues if structure is not provided,
                     or for residues not specified in structure parameter.
        structure: Per-region conformation specification (NEW!)
                  Format: "start-end:conformation,start-end:conformation,..."
                  Example: "1-10:alpha,11-15:random,16-30:beta"
                  If provided, overrides conformation for specified regions.
                  Unspecified residues use the default conformation parameter.
        drift: Maximum random perturbation applied to phi/psi angles (degrees).
               Used for "hard decoy" generation to create near-native conformations.
        optimize_sidechains: Run Monte Carlo side-chain optimization
        minimize_energy: Run OpenMM energy minimization (REQUIRED for cyclic closure)
        forcefield: Forcefield to use for minimization
        seed: Random seed for reproducible generation
        ph: pH for titration
        cap_termini: Add ACE/NME caps (Disabled if cyclic=True)
        equilibrate: Run MD equilibration
        equilibrate_steps: Number of MD steps
        metal_ions: Handle metal ions
        minimization_k: Tolerance
        minimization_max_iter: Max iterations
        cis_proline_frequency: Frequency of cis-proline
        phosphorylation_rate: Frequency of phosphorylation
        cyclic: Whether to generate a cyclic peptide (Head-to-Tail)
        disulfides: Cysteine pairs to bond during minimization, as 1-based
            residue numbers, for example [(6, 20), (14, 31)]. Named pairs
            get the bonding restraint whatever their starting distance,
            and require minimize_energy=True. If minimization fails or a
            named pair does not end at a bond distance, this raises
            RuntimeError naming the pair instead of returning a structure
            without the requested bond. None, the default, detects pairs
            automatically by sulfur proximity. An empty list bonds
            nothing and suppresses that automatic detection, with or
            without minimization.

    Returns:
        str: Complete PDB file content

    Raises:
        ValueError: If invalid conformation name or structure syntax provided,
            or a named disulfide pair is invalid (InvalidDisulfideError)
        RuntimeError: If a named disulfide pair was not bonded because
            minimization failed or the pair did not close

    EDUCATIONAL NOTE - Why Per-Region Conformations Matter:
    Real proteins have mixed secondary structures. For example:
    - Zinc fingers: beta sheets + alpha helices
    - Immunoglobulins: multiple beta sheets connected by loops
    - Helix-turn-helix motifs: two alpha helices connected by a turn
    This feature allows users to create these realistic structures.

    EDUCATIONAL NOTE - Macrocyclization (Cyclic Peptides):
    -----------------------------------------------------
    Cyclic peptides (macrocycles) are chains where the N-terminus and C-terminus
    are covalently linked. This has profound biological implications:
    1. Metabolic Stability: Resistance to exopeptidases that chew protein ends.
    2. Binding Affinity: By "locking" the molecule into a specific shape,
       the entropic penalty of binding to a target is greatly reduced.
    3. Bioavailability: Many legendary drugs (like Cyclosporine A) are macrocycles.

    EDUCATIONAL NOTE - Multi-Chain Complex Generation (Phase 16):
    ----------------------------------------------------------
    A major frontier in structural biology is the study of the "Interactome"-how
    individual proteins assemble into complexes. This generator supports the creation
    of dimers, trimers, and larger multimers by accepting multiple sequences
    separated by a colon (':').

    Spatial Rationale:
    When generating complexes, each chain is placed in its own coordinate frame.
    We apply a deterministic spatial offset to each chain based on its index
    to ensure that they do not overlap initially. This allows users to then
    perform energy minimization or manual docking to find the native interface.

    EDUCATIONAL NOTE - Hard Decoy Support (AI Training):
    ---------------------------------------------------
    This generator includes specialized parameters for "Hard Decoy" generation:
    1. **Torsion Drift (`drift`)**: Adds controlled Gaussian noise to ideal $\\phi/\\psi$
       angles. This simulates "near-native" local structural errors that
       challenge the resolution of AI scoring functions.
    2. **Threading (`phi_list`, `psi_list`, `omega_list`)**: Allows constructing
       one sequence using the backbone torsion angles of another. This maps a
       "wrong" sequence to a "right" fold, a key test for discriminative models.

    """
    if disulfides and not minimize_energy:
        raise InvalidDisulfideError(
            "Named disulfide pairs are bonded during minimization, so "
            "disulfides requires minimize_energy=True."
        )

    if seed is not None and str(seed) != "<no value>":
        logger.info(f"Setting random seed to {seed} for reproducibility.")
        random.seed(seed)
        np.random.seed(seed)

    # Use localized random generator for better control and thread-safety
    # Ensure seed is None if it's <no value> for random.Random initialization
    actual_seed = seed if str(seed) != "<no value>" else None
    rng = random.Random(actual_seed)

    # 1. Resolve sequences for one or more chains
    chain_sequences = []
    if sequence_str and ":" in sequence_str:
        # Multichain sequence string: "ALA:GLY"
        chain_strs = sequence_str.split(":")
        for c_str in chain_strs:
            if not c_str.strip():
                continue
            chain_sequences.append(
                _get_sequence(
                    length=None,
                    user_sequence_str=c_str,
                    use_plausible_frequencies=use_plausible_frequencies,
                    rng=rng,
                )
            )
    else:
        # Single chain
        chain_sequences = [
            _get_sequence(
                length=length,
                user_sequence_str=sequence_str,
                use_plausible_frequencies=use_plausible_frequencies,
                rng=rng,
            )
        ]

    # EDUCATIONAL NOTE - Post-Translational Modifications (PTMs):
    # Phosphorylation converts SER/THR/TYR to SEP/TPO/PTR before geometry build.
    if phosphorylation_rate > 0:
        for chain_idx, sequence in enumerate(chain_sequences):
            modified_sequence = []
            for aa in sequence:
                if aa == "SER" and rng.random() < phosphorylation_rate:
                    modified_sequence.append("SEP")
                elif aa == "THR" and rng.random() < phosphorylation_rate:
                    modified_sequence.append("TPO")
                elif aa == "TYR" and rng.random() < phosphorylation_rate:
                    modified_sequence.append("PTR")
                else:
                    modified_sequence.append(aa)
            chain_sequences[chain_idx] = modified_sequence

    if not any(chain_sequences):
        if sequence_str is not None and len(sequence_str) == 0:
            raise ValueError("Provided sequence string cannot be empty.")
        raise ValueError(
            "Length must be a positive integer when no sequence is provided "
            "and no valid sequence string is given."
        )

    named_disulfides: list[tuple[int, int]] | None = None
    if disulfides is not None:
        if disulfides and len(chain_sequences) > 1:
            raise InvalidDisulfideError(
                "Named disulfide pairs use residue numbers from one sequence, "
                "so they cannot be combined with a multi-chain sequence."
            )
        named_disulfides = _validate_disulfide_pairs(chain_sequences[0], disulfides)

    if minimize_energy or equilibrate:
        from . import physics

        if not physics.HAS_OPENMM:
            # Fail loudly: silently returning an un-minimized structure would leave
            # a file whose provenance claims a minimization that never happened.
            raise ImportError(
                "Energy minimization/equilibration requires OpenMM, which is not "
                'installed. Install it with: python -m pip install "synth-pdb[physics]"'
            )

    # Build backbone + sidechains for all chains via NeRF geometry
    peptide = _build_peptide_chains(
        chain_sequences,
        conformation,
        structure,
        cyclic,
        cis_proline_frequency,
        drift,
        phi_list,
        psi_list,
        omega_list,
        rng,
    )

    # Sidechain optimization, terminal capping, pH titration, metal ions
    peptide, sites = _apply_biophysical_mods(
        peptide,
        optimize_sidechains,
        cap_termini,
        cyclic,
        ph,
        metal_ions,
        rng=rng,
    )

    # Named pairs are sequence positions. Translate them to structure
    # residue IDs now that capping has settled the numbering, and use the
    # translated pairs for both bonding and the SSBOND records.
    structure_disulfides: list[tuple[int, int]] | None = None
    if named_disulfides is not None:
        if named_disulfides:
            structure_disulfides = _translate_disulfide_pairs(
                peptide, chain_sequences[0], named_disulfides
            )
        else:
            # Bond nothing: the empty list reaches assembly as-is, where
            # it suppresses distance-based detection of SSBOND records.
            structure_disulfides = []

    # Optional energy minimization / MD equilibration via OpenMM
    atomic_and_ter_content: str | None = None
    if minimize_energy:
        # We pass a flattened sequence for energy minimization (topology)
        flat_sequence = []
        for seq in chain_sequences:
            flat_sequence.extend(seq)

        atomic_and_ter_content, peptide, minimization_succeeded = _do_energy_minimization(
            peptide,
            flat_sequence,
            forcefield,
            minimization_k,
            minimization_max_iter,
            cyclic,
            equilibrate,
            equilibrate_steps,
            solvent_model,
            solvent_padding,
            keep_solvent,
            coordination=sites,
            platform=platform,
            precision=precision,
            seed=actual_seed,
            disulfides=structure_disulfides,
        )
        if structure_disulfides:
            # Named pairs are an explicit request. A failed minimization
            # or a pair that never closed is an error the caller sees,
            # not a returned structure silently missing the bond or
            # carrying SSBOND records for a bond that never formed.
            _require_named_disulfides_formed(peptide, structure_disulfides, minimization_succeeded)

    # Assemble final structure with B-factors, occupancy, and metadata
    total_res_count = sum(len(s) for s in chain_sequences)
    return _assemble_output(
        peptide,
        atomic_and_ter_content,
        total_res_count,
        cyclic,
        rng=rng,
        output_format=output_format,
        disulfides=structure_disulfides,
    )


class PeptideGenerator:
    """Object-oriented wrapper for protein structure generation.

    This class provides a stateful interface for generating synthetic
    protein structures. It allows users to pre-configure generation
    parameters (like forcefields or PTM rates) and then generate
    multiple structures from the same configuration.

    EDUCATIONAL RATIONALE:
    Encapsulating the generation logic in a class makes it easier
    to manage complex experiments, such as generating an ensemble
    of decoys with varying levels of torsion drift.
    """

    def __init__(self, sequence: str = "ALA-GLY-SER", **kwargs: Any) -> None:
        """Initialize the generator with a target sequence and config."""
        self.sequence = sequence
        self.config = kwargs
        self._last_result: PeptideResult | None = None

    def generate(self, **overrides: Any) -> "PeptideResult":
        """Generates the protein structure and returns a Result object.

        Supports on-the-fly overrides for any configuration parameter.
        """
        # Merge init config with call-time overrides
        call_config = {**self.config, **overrides}
        output_format = call_config.get("output_format", "pdb")

        # Call the functional generator which handles multichain splitting
        content = generate_pdb_content(sequence_str=self.sequence, **call_config)

        # Package into a Result object for easy access to structures
        self._last_result = PeptideResult(content, format=output_format)
        return self._last_result

    def generate_ensemble(self, n_models: int = 10, as_stack: bool = True, **overrides: Any) -> Any:
        """Generates a structural ensemble using the high-performance BatchedGenerator.

        Args:
            n_models: Number of models to generate.
            as_stack: If True, returns a Biotite AtomArrayStack. If False,
                      returns a list of PeptideResult objects.
            **overrides: On-the-fly configuration overrides.

        Returns:
            biotite.structure.AtomArrayStack or List[PeptideResult].
        """
        config = {**self.config, **overrides}
        conformation = config.get("conformation", "alpha")
        drift = config.get("drift", 0.0)
        seed = config.get("seed")

        # BatchedGenerator is 10-100x faster for ensembles than looping generate()
        bg = BatchedGenerator(self.sequence, n_batch=n_models, full_atom=True)
        batch = bg.generate_batch(seed=seed, conformation=conformation, drift=drift)

        if as_stack:
            stack = batch.to_stack()
            # Explicitly clear templates to free memory
            bg.clear_cache()
            import gc

            gc.collect()
            return stack

        # Fallback to list of results for backward compatibility or unique formatting
        results = []
        for i in range(n_models):
            results.append(PeptideResult(batch.to_pdb(i)))

        # Explicitly clear templates to free memory
        bg.clear_cache()
        import gc

        gc.collect()
        return results


class PeptideResult:
    """Container for generation outputs, providing easy access to
    PDB/mmCIF strings, Biotite structures, and metadata.

    BIOPHYSICAL SIGNIFICANCE:
    Storing the result in a structured container allows for seamless
    integration with downstream analysis modules like NMR predictors
    or interface validators. It acts as a bridge between the raw
    text/binary file formats and the high-level geometric objects
    needed for structural biology.

    STRUCTURAL INTEGRITY:
    The container lazily parses the content only when needed, which
    saves memory during large-scale data generation (ensembles).
    It also preserves the 'format' metadata, ensuring that re-parsing
    always uses the correct engine (e.g., PDB vs PDBx).
    """

    def __init__(self, content: str | bytes, format: str = "pdb") -> None:
        """Initialize the result container with generated content."""
        self.content = content
        self.format = format
        self._structure: struc.AtomArray | None = None
        self._structure = None

    @property
    def pdb(self) -> str:
        """Compatibility property for legacy PDB access.

        If the content is in BinaryCIF format, it is first decoded.
        Note that this returns the RAW content; if you need a PDB
        representation of a CIF-originated structure, use
        `get_content('pdb')`.
        """
        if isinstance(self.content, bytes):
            return self.content.decode("utf-8")
        return str(self.content)

    @property
    def structure(self) -> struc.AtomArray:
        """Returns the structure as a Biotite AtomArray (cached).

        This property lazily parses the content into a high-level
        biotite structure object for geometric analysis. It includes
        metadata retrieval for B-factors and occupancies which are
        critical for realistic structural modeling.
        """
        if self._structure is None:
            if self.format == "bcif":
                import io

                # BinaryCIF requires a byte-stream for parsing.
                f = BinaryCIFFile.read(io.BytesIO(cast(bytes, self.content)))
                # We explicitly request b_factor and occupancy to maintain
                # biophysical fidelity during the transition from binary to memory.
                self._structure = get_structure(f, model=1, extra_fields=["b_factor", "occupancy"])
                return self._structure

            # Text formats (PDB, CIF)
            content_str = self.pdb

            # Defensive check for empty or invalid content
            if not content_str or ("ATOM" not in content_str and "HETATM" not in content_str):
                logger.error(f"PeptideResult ({self.format}) contains no atomic data.")
                self._structure = struc.AtomArray(0)
                return self._structure

            import io

            if self.format == "cif":
                # mmCIF (PDBx) parsing using the modern CIFFile API.
                f_cif = CIFFile.read(io.StringIO(content_str))
                self._structure = get_structure(
                    f_cif, model=1, extra_fields=["b_factor", "occupancy"]
                )
            else:
                # Legacy PDB format handling.
                from biotite.structure.io.pdb import PDBFile

                # DATA INTEGRITY: Ensure all lines are padded to 80 chars.
                # Many mocks in tests provide short lines, which cause Biotite
                # to raise ValueError during occupancy/B-factor parsing.
                # Padding here ensures robust parsing across all input sources.
                lines = content_str.splitlines()
                padded_lines = []
                for line in lines:
                    if line.startswith("ATOM") or line.startswith("HETATM"):
                        line = line.ljust(80)
                        # DATA INTEGRITY: Ensure occupancy (54-60) and B-factor (60-66) columns are not empty.
                        if not line[54:60].strip():
                            line = line[:54] + "  1.00" + line[60:]
                        if not line[60:66].strip():
                            line = line[:60] + "  0.00" + line[66:]
                    padded_lines.append(line)

                # Re-assemble and read to ensure Biotite internal state is correctly initialized
                f = PDBFile.read(io.StringIO("\n".join(padded_lines)))

                if f.get_model_count() == 0:
                    logger.error("PDB content has 0 models. Returning empty AtomArray.")
                    self._structure = struc.AtomArray(0)
                else:
                    self._structure = f.get_structure(model=1)

        return self._structure

    def save(self, path: str) -> None:
        """Saves the generated content to a permanent file on disk.

        Automatically handles text (w) vs binary (wb) modes based on
        the content type.
        """
        mode = "wb" if isinstance(self.content, bytes) else "w"
        with open(path, mode) as f:
            f.write(self.content)

    def get_content(self, target_format: str) -> str | bytes:
        """Returns the structure content in the requested format.

        This method enables on-the-fly format conversion (e.g., PDB to CIF).
        It leverages the cached AtomArray to ensure that all biophysical
        annotations (B-factors, order parameters) are preserved in the
        target format.

        EDUCATIONAL RATIONALE - Polyglot Export Architecture:
        In modern structural biology, tools must be "polyglot"-able to speak
        multiple file formats fluently. By using a high-level AtomArray as
        the intermediate representation, we ensure that converting a PDB to
        an mmCIF does not lose scientific metadata (like occupancies or
        residue numbering) which often happens with simple text-to-text
        converters. This architecture is future-proofed for the PDBx transition
        by maintaining scientific fidelity at the AtomArray level, preserving
        all biophysical annotations during format translation.

        """
        if target_format == self.format:
            return self.content

        # Convert via _assemble_output (using cached structure)
        # We need sequence length for PDB header metadata.
        sequence_length = len(set(self.structure.res_id))
        content = _assemble_output(
            self.structure,
            None,  # No raw PDB block needed, will generate from structure
            sequence_length,
            cyclic=False,  # Default to False for generic conversion
            output_format=target_format,
        )
        return content

    def __repr__(self) -> str:
        """Structured representation of the peptide result."""
        return f"<PeptideResult: {self.format.upper()}, {self.structure.array_length()} atoms>"


# Re-export for backward compatibility with tests
_position_atom_3d_from_internal_coords = position_atom_3d_from_internal_coords
_resolve_sequence = _get_sequence
_generate_random_amino_acid_sequence = _get_random_sequence
