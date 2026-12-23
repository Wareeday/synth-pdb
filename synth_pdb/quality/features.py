import logging

import numpy as np

from synth_pdb.orientogram import compute_6d_orientations
from synth_pdb.validator import PDBValidator

logger = logging.getLogger(__name__)

# Re-export core function for Latent Space Explorer
__all__ = ["compute_6d_orientations", "extract_quality_features", "get_feature_names"]


def get_feature_names() -> list[str]:
    """Returns the list of feature names in the order they appear in the feature vector."""
    return [
        "ramachandran_favored_pct",
        "ramachandran_outliers_pct",
        "clash_count",
        "bond_length_violation_count",
        "bond_angle_violation_count",
        "peptide_bond_violation_count",
        "radius_of_gyration",
        "mean_b_factor",
    ]


def extract_quality_features(pdb_content: str) -> np.ndarray:
    """Extracts a feature vector for the Protein Structure Quality Classifier.

    Features:
    0. Ramachandran Favored %
    1. Ramachandran Outliers %
    2. Steric Clash Count
    3. Bond Length Violation Count
    4. Bond Angle Violation Count
    5. Peptide Bond Planarity Violation Count
    6. Radius of Gyration (Compactness)
    7. Mean B-factor (Flexibility)

    Returns:
        np.ndarray: A 1D array of floats (shape: 8,)

    """
    try:
        # Use PDBValidator for geometric violations; intercept counts, not strings.
        validator = PDBValidator(pdb_content)

        # Use the same residue-specific contours and chain-break handling as validation.
        rama = validator.get_ramachandran_statistics()
        rama_favored_pct = rama["favored_pct"]
        rama_outliers_pct = rama["outlier_pct"]

        # --- Steric Clashes ---
        # backbone_only=True reduces noise from sidechain generation artefacts.
        initial_violations = len(validator.violations)
        validator.validate_steric_clashes(
            min_atom_distance=0.5, min_ca_distance=3.0, backbone_only=True
        )
        clash_count = len(validator.violations) - initial_violations

        # --- Bond Lengths (0.1 A tolerance) ---
        initial_violations = len(validator.violations)
        validator.validate_bond_lengths(tolerance=0.1)
        bond_len_count = len(validator.violations) - initial_violations

        # --- Bond Angles (10deg tolerance) ---
        initial_violations = len(validator.violations)
        validator.validate_bond_angles(tolerance=10.0)
        bond_ang_count = len(validator.violations) - initial_violations

        # --- Peptide Bond Planarity ---
        initial_violations = len(validator.violations)
        validator.validate_peptide_plane(tolerance_deg=30.0)
        peptide_plane_count = len(validator.violations) - initial_violations

        # --- Global Properties ---
        coords = np.array([atom["coords"] for atom in validator.atoms])
        b_factors = np.array([atom["temp_factor"] for atom in validator.atoms])

        # Number of residues used for per-residue normalisation of violation counts.
        num_residues: float = float(
            max(1, sum(len(res_dict) for res_dict in validator.grouped_atoms.values()))
        )

        # Radius of Gyration
        rg = 0.0
        if len(coords) > 0:
            center_of_mass = np.mean(coords, axis=0)
            rg = np.sqrt(np.sum(np.linalg.norm(coords - center_of_mass, axis=1) ** 2) / len(coords))

        mean_b_factor = np.mean(b_factors) if len(b_factors) > 0 else 0.0

        return np.array(
            [
                rama_favored_pct,
                rama_outliers_pct,
                float(clash_count) / num_residues,
                float(bond_len_count) / num_residues,
                float(bond_ang_count) / num_residues,
                float(peptide_plane_count) / num_residues,
                rg,
                mean_b_factor,
            ]
        )

    except Exception as e:
        logger.error(
            "extract_quality_features failed: %s. "
            "The caller is responsible for handling this exception.",
            e,
            exc_info=True,
        )
        raise
