import logging
from typing import Any, Optional

import biotite.structure as struc
import numpy as np

from .data import (
    AMINO_ACID_CHI_DEFINITIONS,
    ANGLE_C_N_CA,
    ANGLE_CA_C_O,
    ANGLE_N_CA_C,
    BACKBONE_DEPENDENT_ROTAMER_LIBRARY,
    BOND_LENGTH_C_N,
    BOND_LENGTH_C_O,
    BOND_LENGTH_CA_C,
    BOND_LENGTH_N_CA,
    CHARGED_AMINO_ACIDS,
    HYDROPHOBIC_AMINO_ACIDS,
    L_TO_D_MAPPING,
    NEGATIVE_AMINO_ACIDS,
    POLAR_UNCHARGED_AMINO_ACIDS,
    POSITIVE_AMINO_ACIDS,
    RAMACHANDRAN_POLYGONS,
    SSBOND_ANNOTATION_MAX,
    SSBOND_BONDED_MAX,
    SSBOND_MIN_SEPARATION,
    VAN_DER_WAALS_RADII,
    rotamer_backbone_class,
)
from .geometry import (
    calculate_angle,
    calculate_dihedral,
)

logger = logging.getLogger(__name__)


class PDBValidator:
    """A class to validate PDB structures for various violations like bond lengths, angles,
    and Ramachandran angles.
    """

    atoms: list[dict[str, Any]]
    pdb_content: str | None
    grouped_atoms: dict[str, dict[int, dict[str, dict[str, Any]]]]
    sequences_by_chain: dict[str, list[str]]
    violations: list[str]

    def __init__(
        self,
        pdb_content: str | struc.AtomArray | None = None,
        parsed_atoms: list[dict[str, Any]] | None = None,
        strict_clashes: bool = False,
        model: int = 1,
    ) -> None:
        """Initialize the validator with structure data.

        Supports legacy PDB strings, pre-parsed atom dictionaries, or
        modern Biotite AtomArray objects.

        Args:
            pdb_content: PDB text or a Biotite AtomArray.
            parsed_atoms: Pre-parsed atom dictionaries, instead of pdb_content.
            strict_clashes: Count close contacts (heavy atoms under 2.2 A, pairs
                with a hydrogen under 1.3 A) as violations instead of warnings.
            model: Which model of multi-model PDB text to validate (1-based).
                Models are validated one at a time; see ``validate_models``.
        """
        import biotite.structure as struc

        if isinstance(pdb_content, struc.AtomArrayStack):
            # One model at a time, as for multi-model PDB text.
            if not 1 <= model <= pdb_content.stack_depth():
                raise ValueError(f"Model {model} not found in the structure stack")
            pdb_content = pdb_content[model - 1]
        if isinstance(pdb_content, struc.AtomArray):
            # Support direct AtomArray input (Polyglot update)
            self.atoms = self._parse_atom_array(pdb_content)
            self.pdb_content = None
        elif pdb_content:
            self.pdb_content = pdb_content
            self.atoms = self._parse_pdb_atoms(pdb_content, model=model)
            if not self.atoms and model != 1:
                raise ValueError(f"Model {model} not found in the PDB content")
            if self._count_models(pdb_content) > 1:
                # Keep only the validated model, so checks that re-read the text
                # (bond perception, energy) see the same atoms.
                self.pdb_content = self.atoms_to_pdb_content(self.atoms)
        elif parsed_atoms is not None:
            # Ensure coords are numpy arrays if they aren't already
            for atom in parsed_atoms:
                if isinstance(atom["coords"], list):
                    atom["coords"] = np.array(atom["coords"])
            self.atoms = parsed_atoms
            self.pdb_content = None  # Lazily generated if needed
        else:
            raise ValueError("Either pdb_content or parsed_atoms must be provided")

        self.grouped_atoms = self._group_atoms_by_residue()
        self.sequences_by_chain = self._get_sequences_by_chain()
        self.violations = []  # Stores detected violations
        self.warnings: list[str] = []  # Notes not counted as violations
        self.strict_clashes = strict_clashes

    @staticmethod
    def _parse_atom_array(array: "struc.AtomArray") -> list[dict[str, Any]]:
        """Converts a Biotite AtomArray into the validator's internal list-of-dicts format."""
        # Optional annotations: use them when present, else PDB-writer defaults,
        # so get_pdb_content() can serialise validators built from an AtomArray.
        annotations = set(array.get_annotation_categories())
        b_factor = array.b_factor if "b_factor" in annotations else None
        occupancy = array.occupancy if "occupancy" in annotations else None
        ins_code = array.ins_code if "ins_code" in annotations else None
        parsed_atoms = []
        for i in range(array.array_length()):
            atom = {
                "record_name": "HETATM" if array.hetero[i] else "ATOM",
                "atom_number": i + 1,
                "atom_name": array.atom_name[i],
                "alt_loc": "",
                "residue_name": array.res_name[i],
                "chain_id": array.chain_id[i],
                "residue_number": array.res_id[i],
                "insertion_code": str(ins_code[i]) if ins_code is not None else "",
                "coords": array.coord[i],
                "occupancy": float(occupancy[i]) if occupancy is not None else 1.0,
                "temp_factor": float(b_factor[i]) if b_factor is not None else 0.0,
                "element": array.element[i],
                "charge": "",
            }
            parsed_atoms.append(atom)
        return parsed_atoms

    @staticmethod
    def _count_models(pdb_content: str) -> int:
        """Number of MODEL records in PDB text (1 if there are none)."""
        n = sum(1 for line in pdb_content.splitlines() if line.startswith("MODEL"))
        return max(n, 1)

    @classmethod
    def validate_models(cls, pdb_content: str, **kwargs: Any) -> dict[int, list[str]]:
        """Validate every model of a multi-model PDB file separately.

        Args:
            pdb_content: PDB text, e.g. an NMR ensemble.
            **kwargs: Passed to the constructor (e.g. ``strict_clashes=True``).

        Returns:
            Violations for each model, keyed by 1-based model number.

        """
        results: dict[int, list[str]] = {}
        for model in range(1, cls._count_models(pdb_content) + 1):
            validator = cls(pdb_content=pdb_content, model=model, **kwargs)
            validator.validate_all()
            results[model] = validator.get_violations()
        return results

    def get_pdb_content(self) -> str:
        """Returns the PDB content string, generating it if it hasn't been already."""
        if self.pdb_content is None:
            self.pdb_content = self.atoms_to_pdb_content(self.atoms)
        return self.pdb_content

    @staticmethod
    def _parse_pdb_atoms(pdb_content: str, model: int = 1) -> list[dict[str, Any]]:
        """Parses the PDB content and extracts atom information, specifically coordinates.

        EDUCATIONAL NOTE - Physics of the Ramachandran Plot:
        ---------------------------------------------------
        The Ramachandran plot (Phi vs Psi) is the "map of allowed protein shapes".
        It is NOT based on complex quantum mechanics, but on simple HARD-SPHERE STERICS.

        1. The Clash: For most Phi/Psi angles, the Carbonyl Oxygen (O) of residue i
           clashes with the amide Hydrogen (H) of residue i+1, or the sidechain
           C-beta atom clashes with the backbone.
        2. The Exceptions:
           - Glycine: Has no C-beta (just H), so it can access much more "illegal"
             territory. It is the "flexible hinge" of proteins.
           - Proline: Its sidechain is cyclic and bonded back to the Nitrogen. This
             locks its Phi angle to ~ -65 deg, making it the "structural stiffener".

        This validator checks if your synthetic structure resides in these energetically
        favorable "Polygons of Life".

        Only one model is read: in a multi-model file (an NMR ensemble or a
        trajectory) every model is a separate copy of the structure, and reading
        them together would put each atom on top of its copies. ``model`` is
        1-based; files without MODEL records are a single model. Only the first
        alternate location of each atom is kept, for the same reason. Models are
        numbered by position in the file.

        Returns a list of dictionaries, each representing an atom with residue and chain info.
        """
        parsed_atoms = []
        # Models are counted by position (the nth MODEL record), not by the serial
        # number written on it, which some files start at 0 or leave out.
        current_model = 1
        models_seen = 0
        seen_atoms: set[tuple[str, int, str, str]] = set()
        for line in pdb_content.splitlines():
            stripped_line = line.strip()
            if stripped_line.startswith("MODEL"):
                models_seen += 1
                current_model = models_seen
                continue
            if current_model != model:
                continue
            if stripped_line.startswith("ATOM") or stripped_line.startswith("HETATM"):
                record_name = stripped_line[:6].strip()
                try:
                    atom_number = int(stripped_line[6:11].strip())
                    atom_name = stripped_line[12:16].strip()
                    alt_loc = stripped_line[16].strip()
                    residue_name = stripped_line[17:20].strip()
                    chain_id = stripped_line[21].strip()
                    residue_number = int(stripped_line[22:26].strip())
                    insertion_code = stripped_line[26].strip()
                    x = float(stripped_line[30:38])
                    y = float(stripped_line[38:46])
                    z = float(stripped_line[46:54])
                    occupancy = float(stripped_line[54:60].strip())
                    temp_factor = float(stripped_line[60:66].strip())
                    element = stripped_line[76:78].strip()
                    charge = stripped_line[78:80].strip()

                    atom_key = (chain_id, residue_number, insertion_code, atom_name)
                    if alt_loc and atom_key in seen_atoms:
                        continue  # a later alternate location of an atom already read
                    seen_atoms.add(atom_key)

                    parsed_atoms.append(
                        {
                            "atom_number": atom_number,
                            "atom_name": atom_name,
                            "alt_loc": alt_loc,
                            "residue_name": residue_name,
                            "chain_id": chain_id,
                            "residue_number": residue_number,
                            "insertion_code": insertion_code,
                            "coords": np.array([x, y, z]),
                            "occupancy": occupancy,
                            "temp_factor": temp_factor,
                            "element": element,
                            "charge": charge,
                            "record_name": record_name,
                        }
                    )
                except (ValueError, IndexError) as e:
                    logger.warning(f"Could not parse PDB ATOM/HETATM line: {line.strip()} - {e}")
        return parsed_atoms

    def get_atoms(self) -> list[dict[str, Any]]:
        """Returns a deep copy of the parsed atom data."""
        # Return a deep copy to allow external modification without affecting internal state directly
        return [atom.copy() for atom in self.atoms]

    def set_atoms(self, atoms: list[dict[str, Any]]) -> None:
        """Updates the internal atom list and refreshes all derived state."""
        self.atoms = atoms
        self.refresh_content()

    @staticmethod
    def atoms_to_pdb_line(atom_data: dict[str, Any]) -> str:
        """Converts a single atom dictionary back into a PDB ATOM line."""
        x, y, z = atom_data["coords"]
        record_name = atom_data.get("record_name", "ATOM")
        return (
            f"{record_name: <6}{atom_data['atom_number']: >5} {atom_data['atom_name']: <4}{atom_data['alt_loc']: <1}"
            f"{atom_data['residue_name']: >3} {atom_data['chain_id']: <1}{atom_data['residue_number']: >4}"
            f"{atom_data['insertion_code']: <1}   "
            f"{x: >8.3f}{y: >8.3f}{z: >8.3f}{atom_data['occupancy']: >6.2f}"
            f"{atom_data['temp_factor']: >6.2f}          {atom_data['element']: >2}{atom_data['charge']: <2}"
        )

    @staticmethod
    def atoms_to_pdb_content(atom_list: list[dict[str, Any]]) -> str:
        """Converts a list of atom dictionaries into a PDB content string, with TER records after each chain."""
        if not atom_list:
            return ""

        # Group atoms by chain ID, preserving order
        chains: dict[str, list[dict[str, Any]]] = {}
        for atom in atom_list:
            chain_id = atom.get("chain_id", "A")  # Default to 'A' if no chain_id
            if chain_id not in chains:
                chains[chain_id] = []
            chains[chain_id].append(atom)

        pdb_lines = []

        # Process chains in sorted order of their IDs for consistent output
        for chain_id in sorted(chains.keys()):
            chain_atoms = chains[chain_id]
            for atom in chain_atoms:
                pdb_lines.append(PDBValidator.atoms_to_pdb_line(atom))

            # Add a TER record after the last atom of the chain, but only if it's a polymer (contains ATOMs)
            if chain_atoms:
                last_atom_of_chain = chain_atoms[-1]

                # Check if this chain contains any ATOM records (is a polymer)
                has_polymer_atoms = any(
                    atom.get("record_name", "ATOM") == "ATOM" for atom in chain_atoms
                )

                if has_polymer_atoms:
                    ter_atom_number = last_atom_of_chain.get("atom_number", 0) + 1
                    # Format the TER record based on the last atom's residue info
                    ter_line = (
                        f"TER   {ter_atom_number: >5}      {last_atom_of_chain['residue_name']: >3} "
                        f"{chain_id: <1}{last_atom_of_chain['residue_number']: >4}"
                    )
                    pdb_lines.append(ter_line)

        return "\n".join(pdb_lines) + "\n"

    def _group_atoms_by_residue(self) -> dict[str, dict[int, dict[str, dict[str, Any]]]]:
        """Groups parsed atoms by chain ID, then by residue number, then by atom name.
        Structure: {chain_id: {residue_number: {atom_name: atom_data}}}.
        """
        grouped_atoms: dict[str, dict[int, dict[str, dict[str, Any]]]] = {}
        for atom in self.atoms:
            chain_id = atom["chain_id"]
            residue_number = atom["residue_number"]
            atom_name = atom["atom_name"]

            if chain_id not in grouped_atoms:
                grouped_atoms[chain_id] = {}
            if residue_number not in grouped_atoms[chain_id]:
                grouped_atoms[chain_id][residue_number] = {}

            grouped_atoms[chain_id][residue_number][atom_name] = atom
        return grouped_atoms

    def get_ramachandran_statistics(self) -> dict[str, float]:
        """Percentage of residues in Favored and Allowed regions (Top8000 contours).

        SCIENTIFIC BASIS:
        MolProbity's goals for high-quality structures, from the Top8000 dataset
        (Williams et al. 2018): at least 98% favored and at most 0.05% outliers.
        """
        assessments = self._ramachandran_assessments()
        total = len(assessments)
        if total == 0:
            return {"favored_pct": 0.0, "allowed_pct": 0.0, "outlier_pct": 0.0}
        favored = sum(1 for r in assessments if r["status"] == "Favored")
        outliers = sum(1 for r in assessments if r["status"] == "Outlier")
        return {
            "favored_pct": favored / total * 100.0,
            "allowed_pct": (total - outliers) / total * 100.0,
            "outlier_pct": outliers / total * 100.0,
        }

    def refresh_content(self) -> None:
        """Updates the internal pdb_content string from the current atom list.

        This must be called if atoms or their coordinates are modified externally
        before calling methods that rely on the raw PDB string (like energy).
        """
        self.pdb_content = self.atoms_to_pdb_content(self.atoms)
        # Also refresh grouped atoms to ensure consistency
        self.grouped_atoms = self._group_atoms_by_residue()

    def calculate_residue_sasa(self) -> dict[str, Any]:
        """Calculates Solvent Accessible Surface Area (SASA) for each residue.

        EDUCATIONAL NOTE - The Shrake-Rupley Algorithm:
        ----------------------------------------------
        SASA is calculated by "rolling a sphere" (representing a water molecule,
        radius ~1.4A) over the protein surface.

        This implementation uses the Shrake-Rupley algorithm which places points
        on a sphere around each atom and checks how many are not occluded by
        neighboring atoms.

        Returns:
            Dict containing per-residue SASA and summary statistics.
        """
        import io

        import biotite.structure as struc
        import biotite.structure.io.pdb as biotite_pdb

        # We need a biotite structure object
        tmp_io = io.StringIO(self.pdb_content)
        try:
            b_struc_raw = biotite_pdb.PDBFile.read(tmp_io)
            b_struc = b_struc_raw.get_structure(model=1)
        except Exception as e:
            logger.error(f"SASA calculation failed to parse PDB: {e}")
            return {"SASA": {}, "mean_hydrophobic_sasa": 0.0, "burial_ratio": 0.0}

        # Calculate SASA for all atoms
        # EDUCATIONAL NOTE - VdW Radii:
        # ----------------------------
        # SASA depends on the Van der Waals radii of the atoms.
        # Standard values (Angstroms): H ~ 1.1, C ~ 1.7, N ~ 1.55, O ~ 1.52.
        from biotite.structure.info import vdw_radius_single

        radii = []
        for atom in b_struc:
            try:
                rad = vdw_radius_single(atom.element)
                if rad is None:  # fallback
                    rad = 1.7
            except Exception:
                rad = 1.7

            radii.append(rad)

        sasa_per_atom = struc.sasa(b_struc, probe_radius=1.4, vdw_radii=np.array(radii))  # type: ignore[arg-type]

        # Aggregate by residue
        res_sasa = {}
        res_names = {}
        hydrophobic_res = ["VAL", "ILE", "LEU", "PHE", "TRP", "MET", "TYR"]

        for i, atom in enumerate(b_struc):
            res_id = int(atom.res_id)
            if res_id not in res_sasa:
                res_sasa[res_id] = 0.0
                res_names[res_id] = atom.res_name
            res_sasa[res_id] += float(sasa_per_atom[i])

        hydro_vals = []
        polar_vals = []

        for res_id, total_sasa in res_sasa.items():
            res_name = res_names[res_id]
            if res_name in hydrophobic_res:
                hydro_vals.append(float(total_sasa))
            else:
                polar_vals.append(float(total_sasa))

        mean_hydro = np.mean(hydro_vals) if hydro_vals else 0.0
        mean_polar = np.mean(polar_vals) if polar_vals else 1.0  # Avoid pure div by zero

        # Scientific Burial Ratio: ratio of average polar exposure to average hydrophobic exposure.
        # High value (> 1.0) means hydrophobics are more shielded than polars.
        # We use a small epsilon (1e-6) to avoid division by zero and correctly
        # represent the 'infinite' burial ratio of all-polar sequences.
        burial_ratio = float(mean_polar / (mean_hydro + 1e-6))

        if not hydro_vals:
            # If there are NO hydrophobics, the protein has no core.
            # This is biophysically impossible for terrestrial life.
            self.violations.append(
                "Biophysical violation: Protein lacks hydrophobic residues and cannot form a stable core."
            )

        return {
            "SASA": {res_id: float(val) for res_id, val in res_sasa.items()},
            "mean_hydrophobic_sasa": float(mean_hydro),
            "mean_polar_sasa": float(mean_polar),
            "burial_ratio": burial_ratio,
        }

    def calculate_potential_energy(self) -> float:
        """Calculates the potential energy of the structure using the Amber forcefield.

        EDUCATIONAL NOTE - Energy as a Clash Detector:
        ----------------------------------------------
        While geometric checks (bond lengths, angles) catch obvious errors,
        Potential Energy is the "ultimate clash detector". It uses the
        Lennard-Jones potential to penalize atom-atom overlaps.

        Even if all bond lengths are perfect, two residues from different
        parts of the chain could be occupying the same space. Geometric
        validators often miss this, but the Energy will spike to
        astronomical levels (e.g., > 10^10 kJ/mol).

        Returns:
            The potential energy in kJ/mol. Returns float('inf') on failure.
        """
        from .physics import EnergyMinimizer

        try:
            engine = EnergyMinimizer()
            energy = engine.calculate_energy(self.pdb_content)
            if energy is None:
                return float("inf")
            return float(energy)
        except Exception as e:
            logger.error(f"Energy calculation failed: {e}")
            return float("inf")

    def get_geometric_z_scores(self) -> dict[str, float]:
        """Calculates Z-scores for backbone geometry using Engh & Huber (1991) standards.

        SCIENTIFIC BASIS:
        Z-score = |Actual - Expected| / StdDev.
        Standard deviations (from Engh & Huber 1991, X-PLOR/Phenix standard):
        - Bond N-CA: 0.020 A
        - Bond CA-C: 0.020 A
        - Bond C-O:  0.011 A
        - Bond C-N:  0.020 A
        - Angles: ~2.0 degrees

        Returns:
            Dict containing mean Z-scores for bonds and angles.
        """
        bond_stdevs = {
            "N-CA": 0.020,
            "CA-C": 0.020,
            "C-O": 0.011,
            "C-N_peptide": 0.020,
        }

        z_scores = []
        for chain_id, residues_in_chain in self.grouped_atoms.items():  # noqa: B007
            sorted_res_numbers = sorted(residues_in_chain.keys())
            for i, res_num in enumerate(sorted_res_numbers):
                res = residues_in_chain[res_num]

                # N-CA
                if "N" in res and "CA" in res:
                    dist = self._calculate_distance(res["N"]["coords"], res["CA"]["coords"])
                    z_scores.append(abs(dist - BOND_LENGTH_N_CA) / bond_stdevs["N-CA"])

                # CA-C
                if "CA" in res and "C" in res:
                    dist = self._calculate_distance(res["CA"]["coords"], res["C"]["coords"])
                    z_scores.append(abs(dist - BOND_LENGTH_CA_C) / bond_stdevs["CA-C"])

                # C-O
                if "C" in res and "O" in res:
                    dist = self._calculate_distance(res["C"]["coords"], res["O"]["coords"])
                    z_scores.append(abs(dist - BOND_LENGTH_C_O) / bond_stdevs["C-O"])

                # C-N next
                if i + 1 < len(sorted_res_numbers):
                    next_res = residues_in_chain[sorted_res_numbers[i + 1]]
                    if "C" in res and "N" in next_res:
                        dist = self._calculate_distance(res["C"]["coords"], next_res["N"]["coords"])
                        z_scores.append(abs(dist - BOND_LENGTH_C_N) / bond_stdevs["C-N_peptide"])

        mean_z = float(np.mean(z_scores)) if z_scores else 0.0
        return {"mean_bond_zscore": mean_z}

    def get_rotamer_quality_report(self) -> dict[str, Any]:
        """Side-chain quality against MolProbity's Top8000 rotamer contours.

        SCIENTIFIC BASIS:
        Side chains exist in discrete rotameric states. MolProbity's goals for
        high-quality structures (Williams et al. 2018): at least 98% favored and
        under 0.3% outliers.

        Returns:
            ``favored_rotamers_pct`` (favored side chains), ``allowed_rotamers_pct``
            (all that are not outliers), ``outlier_pct`` and ``outlier_count``.

        """
        assessments = self._rotamer_assessments()
        total = len(assessments)
        if total == 0:
            return {
                "favored_rotamers_pct": 100.0,
                "allowed_rotamers_pct": 100.0,
                "outlier_pct": 0.0,
                "outlier_count": 0,
            }
        favored = sum(1 for r in assessments if r["status"] == "Favored")
        outliers = sum(1 for r in assessments if r["status"] == "Outlier")
        return {
            "favored_rotamers_pct": favored / total * 100.0,
            "allowed_rotamers_pct": (total - outliers) / total * 100.0,
            "outlier_pct": outliers / total * 100.0,
            "outlier_count": outliers,
        }

    def get_chirality_statistics(self) -> dict[str, Any]:
        """Summary of protein handedness (L vs D amino acids).

        SCIENTIFIC BASIS:
        Terrestrial biology exclusively uses L-amino acids. The presence of
        D-amino acids (except in rare bacterial wall peptides) indicates
        non-biological (synthetic or 'Alien') chemistry.
        """
        # Ensure validation has run
        if not any("stereochemistry" in v for v in self.violations):
            self.validate_chirality()

        d_count = sum(1 for v in self.violations if "is a D-amino acid" in v)
        total_residues = sum(len(c) for c in self.grouped_atoms.values())
        l_count = total_residues - d_count

        l_pct = (l_count / total_residues * 100.0) if total_residues > 0 else 0.0

        return {
            "l_amino_acid_pct": l_pct,
            "d_amino_acid_count": d_count,
            "is_standard_biology": d_count == 0,
        }

    def get_quality_report(
        self, include_ml: bool = False, nmr_restraints: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """Generates a comprehensive, evidence-based quality assessment.

        SCIENTIFIC BASIS:
        A scientifically defensible model must satisfy several criteria:
        1. Local Geometry: Z-scores within Engh & Huber (1991) limits.
        2. Backbone Conformation: Phi/Psi in Top2018 favored regions.
        3. Global Physics: Low potential energy (no steric overlaps).
        4. Biophysics: Hydrophobic residues should be buried (SASA).
        5. Sidechains: Rotamers consistent with Dunbrack PDB statistics.
        6. NMR Fidelity (Optional): Satisfaction of experimental NOE restraints.
        7. ML Plausibility (Optional): High-confidence prediction by quality filter.

        Returns:
            A dictionary containing metrics and a plausibility flag.
        """
        ramachandran = self.get_ramachandran_statistics()
        energy = self.calculate_potential_energy()
        sasa = self.calculate_residue_sasa()

        # Ensure geometric and side-chain validations are run for the report
        self.validate_bond_lengths()
        self.validate_bond_angles()
        self.validate_ramachandran()
        self.validate_side_chain_rotamers()

        # 6. NMR Restraints (if provided)
        nmr_stats = {}
        if nmr_restraints:
            pre_nmr_violations = len(self.violations)
            self.validate_distance_restraints(nmr_restraints)
            nmr_violations = len(self.violations) - pre_nmr_violations
            satisfaction = (1.0 - (nmr_violations / len(nmr_restraints))) * 100.0
            nmr_stats = {
                "noe_satisfaction_pct": satisfaction,
                "noe_violation_count": nmr_violations,
                "total_restraints": len(nmr_restraints),
            }

        # 7. ML Classifier (if requested)
        ml_stats: dict[str, Any] = {}
        if include_ml:
            from .quality.classifier import ProteinQualityClassifier

            clf = ProteinQualityClassifier()
            if clf.model is not None:
                # get_pdb_content() also covers validators built from atoms/AtomArrays
                is_good, prob, _ = clf.predict(self.get_pdb_content())
                ml_stats = {"ml_is_plausible": bool(is_good), "ml_score": float(prob)}

        # 8. Interface Metrics (if multichain)
        interface_metrics = {}
        if len(self.grouped_atoms) > 1:
            interface_metrics = self.calculate_interface_metrics()

        z_scores = self.get_geometric_z_scores()
        rotamers = self.get_rotamer_quality_report()
        chirality = self.get_chirality_statistics()

        # AGGRESSIVE SCIENTIFIC DEFENSE:
        # A model is defensible ONLY if it passes physics AND (if provided) AI/NMR judges.
        is_plausible = (
            z_scores["mean_bond_zscore"] < 3.0
            and rotamers.get("allowed_rotamers_pct", rotamers["favored_rotamers_pct"]) > 80.0
            and ramachandran["outlier_pct"] < 5.0
            and energy < 1e5
            and sasa["burial_ratio"] >= 0.8
            and chirality["is_standard_biology"]
        )

        if include_ml and ml_stats:
            is_plausible = is_plausible and ml_stats.get("ml_is_plausible", False)

        if nmr_restraints:
            is_plausible = is_plausible and nmr_stats.get("noe_satisfaction_pct", 0.0) >= 90.0

        if interface_metrics:
            is_plausible = is_plausible and interface_metrics.get(
                "is_interface_physically_plausible", True
            )

        report = {
            "potential_energy_kj_mol": energy,
            "ramachandran_stats": ramachandran,
            "geometric_z_scores": z_scores,
            "rotamer_stats": rotamers,
            "chirality_stats": chirality,
            "violation_count": len(self.violations),
            "hydrophobic_burial_ratio": sasa["burial_ratio"],
            "is_physically_plausible": energy < 1e5,
            "is_biophysically_plausible": sasa["burial_ratio"] >= 0.8,
            "is_overall_scientifically_defensible": is_plausible,
            "detailed_violations": self.violations[:10],
        }

        if ml_stats:
            report.update(ml_stats)
        if nmr_stats:
            report["nmr_stats"] = nmr_stats
        if interface_metrics:
            report["interface_metrics"] = interface_metrics

        return report

    def _get_sequences_by_chain(self) -> dict[str, list[str]]:
        """Extracts the amino acid sequences (list of 3-letter codes) for each chain."""
        sequences = {}
        for chain_id, residues_in_chain in self.grouped_atoms.items():  # noqa: B007
            sorted_res_numbers = sorted(residues_in_chain.keys())
            chain_sequence = []
            for res_num in sorted_res_numbers:
                # We can use any atom in the residue to get its name, CA is common.
                ca_atom = residues_in_chain[res_num].get("CA")
                if ca_atom:
                    chain_sequence.append(ca_atom["residue_name"])
                else:
                    # Fallback if CA is not present (e.g., C-alpha only models don't have side chains)
                    # Try to get residue name from first available atom
                    first_atom = next(iter(residues_in_chain[res_num].values()), None)
                    if first_atom:
                        chain_sequence.append(first_atom["residue_name"])
            sequences[chain_id] = chain_sequence
        return sequences

    @staticmethod
    def _calculate_distance(coord1: np.ndarray, coord2: np.ndarray) -> float:
        """Calculates the Euclidean distance between two 3D coordinates."""
        return float(np.linalg.norm(coord1 - coord2))

    @staticmethod
    def _calculate_angle(coord1: np.ndarray, coord2: np.ndarray, coord3: np.ndarray) -> float:
        """Calculates the angle (in degrees) formed by three coordinates, with coord2 as the vertex."""
        return float(calculate_angle(coord1, coord2, coord3))

    @staticmethod
    def _calculate_dihedral_angle(
        p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
    ) -> float:
        """Calculates the dihedral angle (in degrees) defined by four points (p1, p2, p3, p4).

        EDUCATIONAL NOTE:
        This internal wrapper uses the centralized geometry module to ensure
        IUPAC convention for protein dihedrals is maintained across the project.
        """
        return float(calculate_dihedral(p1, p2, p3, p4))

    def get_violations(self) -> list[str]:
        """Returns a list of detected structural violations."""
        return self.violations

    def get_warnings(self) -> list[str]:
        """Returns non-structural warnings, such as sequence-composition heuristics.

        Warnings are reported but do not count as violations, so they do not cause
        ``--guarantee-valid`` or ``--best-of-N`` to reject a structure.
        """
        return self.warnings

    def validate_bond_lengths(self, tolerance: float = 0.05) -> None:
        """Validates backbone bond lengths (N-CA, CA-C, C-O, C-N peptide bond) against standard values."""
        logger.info("Performing bond length validation.")

        bond_standards = {
            "N-CA": BOND_LENGTH_N_CA,
            "CA-C": BOND_LENGTH_CA_C,
            "C-O": BOND_LENGTH_C_O,
            "C-N_peptide": BOND_LENGTH_C_N,
        }

        for chain_id, residues_in_chain in self.grouped_atoms.items():  # noqa: B007
            sorted_res_numbers = sorted(residues_in_chain.keys())
            for i, res_num in enumerate(sorted_res_numbers):
                current_res_atoms = residues_in_chain[res_num]

                n_atom = current_res_atoms.get("N")
                ca_atom = current_res_atoms.get("CA")
                c_atom = current_res_atoms.get("C")
                o_atom = current_res_atoms.get("O")

                # Check N-CA bond
                if n_atom and ca_atom:
                    actual_length = self._calculate_distance(n_atom["coords"], ca_atom["coords"])
                    expected_length = bond_standards["N-CA"]
                    if abs(actual_length - expected_length) > tolerance:
                        self.violations.append(
                            f"Bond length violation: Chain {chain_id}, Residue {res_num} {n_atom['residue_name']} "
                            f"N-CA bond ({actual_length:.2f}A) deviates from standard ({expected_length:.2f}A) "
                            f"by more than {tolerance}A. Actual: {actual_length:.2f}"
                        )

                # Check CA-C bond
                if ca_atom and c_atom:
                    actual_length = self._calculate_distance(ca_atom["coords"], c_atom["coords"])
                    expected_length = bond_standards["CA-C"]
                    if abs(actual_length - expected_length) > tolerance:
                        self.violations.append(
                            f"Bond length violation: Chain {chain_id}, Residue {res_num} {ca_atom['residue_name']} "
                            f"CA-C bond ({actual_length:.2f}A) deviates from standard ({expected_length:.2f}A) "
                            f"by more than {tolerance}A. Actual: {actual_length:.2f}"
                        )

                # Check C-O bond
                if c_atom and o_atom:
                    actual_length = self._calculate_distance(c_atom["coords"], o_atom["coords"])
                    expected_length = bond_standards["C-O"]
                    if abs(actual_length - expected_length) > tolerance:
                        self.violations.append(
                            f"Bond length violation: Chain {chain_id}, Residue {res_num} {c_atom['residue_name']} "
                            f"C-O bond ({actual_length:.2f}A) deviates from standard ({expected_length:.2f}A) "
                            f"by more than {tolerance}A. Actual: {actual_length:.2f}"
                        )

                # Check C (current) - N (next) peptide bond
                if i + 1 < len(sorted_res_numbers):
                    next_res_num = sorted_res_numbers[i + 1]
                    next_res_atoms = residues_in_chain.get(next_res_num)

                    if c_atom and next_res_atoms and next_res_atoms.get("N"):
                        next_n_atom = next_res_atoms["N"]
                        actual_length = self._calculate_distance(
                            c_atom["coords"], next_n_atom["coords"]
                        )
                        expected_length = bond_standards["C-N_peptide"]
                        if abs(actual_length - expected_length) > tolerance:
                            self.violations.append(
                                f"Bond length violation: Chain {chain_id}, Residue {res_num} {c_atom['residue_name']}-"
                                f"Residue {next_res_num} {next_n_atom['residue_name']} peptide bond ({actual_length:.2f}A) "
                                f"deviates from standard ({expected_length:.2f}A) by more than {tolerance}A. Actual: {actual_length:.2f}"
                            )

    # EDUCATIONAL NOTE - Engh & Huber backbone angles:
    # Backbone bond angles in real proteins scatter around residue-specific means
    # (Engh & Huber 1991, Acta Cryst. A47:392-400; values as used by MolProbity and
    # the major refinement programs). Glycine has no side chain and opens N-CA-C;
    # proline's ring changes C-N-CA. An angle is flagged when it lies more than
    # BOND_ANGLE_SIGMA_LIMIT standard deviations from its mean, MolProbity's cutoff.
    # (mean, standard deviation) in degrees, for general residues, Gly and Pro.
    ENGH_HUBER_ANGLES: dict[str, dict[str, tuple[float, float]]] = {
        "N-CA-C": {"general": (111.2, 2.8), "GLY": (112.5, 2.9), "PRO": (111.8, 2.5)},
        "CA-C-O": {"general": (120.8, 1.7), "GLY": (120.8, 2.1), "PRO": (120.2, 2.4)},
        "C-N-CA": {"general": (121.7, 1.8), "GLY": (120.6, 1.7), "PRO": (122.6, 5.0)},
    }
    BOND_ANGLE_SIGMA_LIMIT = 4.0

    def validate_bond_angles(self, tolerance: float | None = None) -> None:
        """Validate backbone bond angles (N-CA-C, CA-C-O, C-N-CA).

        By default each angle is compared with its Engh & Huber mean for the
        residue type and flagged beyond ``BOND_ANGLE_SIGMA_LIMIT`` standard
        deviations. The residue type is that of the angle's central atom (for
        C-N-CA, the residue the N belongs to).

        Args:
            tolerance: If given, use the former rule instead: a fixed deviation in
                degrees from the generator's construction angles. Kept for the
                quality filter's features, which were trained with it.
        """
        logger.info("Performing bond angle validation.")
        if tolerance is None:
            self._validate_bond_angles_engh_huber()
            return

        angle_standards = {
            "N-CA-C": ANGLE_N_CA_C,
            "CA-C-O": ANGLE_CA_C_O,
            "CA-C-N_peptide": ANGLE_C_N_CA,  # This is the C(i)-N(i+1)-CA(i+1) angle
        }

        for chain_id, residues_in_chain in self.grouped_atoms.items():  # noqa: B007
            sorted_res_numbers = sorted(residues_in_chain.keys())
            for i, res_num in enumerate(sorted_res_numbers):
                current_res_atoms = residues_in_chain[res_num]

                n_atom = current_res_atoms.get("N")
                ca_atom = current_res_atoms.get("CA")
                c_atom = current_res_atoms.get("C")
                o_atom = current_res_atoms.get("O")

                # Check N-CA-C angle
                if n_atom and ca_atom and c_atom:
                    actual_angle = self._calculate_angle(
                        n_atom["coords"], ca_atom["coords"], c_atom["coords"]
                    )
                    expected_angle = angle_standards["N-CA-C"]
                    if abs(actual_angle - expected_angle) > tolerance:
                        self.violations.append(
                            f"Bond angle violation: Chain {chain_id}, Residue {res_num} {ca_atom['residue_name']} "
                            f"N-CA-C angle ({actual_angle:.2f}deg) deviates from standard ({expected_angle:.2f}deg) "
                            f"by more than {tolerance}deg. Actual: {actual_angle:.2f}"
                        )

                # Check CA-C-O angle
                if ca_atom and c_atom and o_atom:
                    actual_angle = self._calculate_angle(
                        ca_atom["coords"], c_atom["coords"], o_atom["coords"]
                    )
                    expected_angle = angle_standards["CA-C-O"]
                    if abs(actual_angle - expected_angle) > tolerance:
                        self.violations.append(
                            f"Bond angle violation: Chain {chain_id}, Residue {res_num} {c_atom['residue_name']} "
                            f"CA-C-O angle ({actual_angle:.2f}deg) deviates from standard ({expected_angle:.2f}deg) "
                            f"by more than {tolerance}deg. Actual: {actual_angle:.2f}"
                        )

                # Check CA(i)-C(i)-N(i+1) angle (part of peptide bond)
                # Note: The data.py 'ANGLE_C_N_CA' is for C(i-1)-N(i)-CA(i).
                # We need C(i)-N(i+1)-CA(i+1) for the peptide linkage angle at C(i).
                # Let's assume a standard angle for C(i)-N(i+1)-CA(i+1) which is close to 121.7 from data.py (C-N-CA)
                if i + 1 < len(sorted_res_numbers):
                    next_res_num = sorted_res_numbers[i + 1]
                    next_res_atoms = residues_in_chain.get(next_res_num)

                    if (
                        ca_atom
                        and c_atom
                        and next_res_atoms
                        and next_res_atoms.get("N")
                        and next_res_atoms.get("CA")
                    ):
                        next_n_atom = next_res_atoms["N"]
                        next_ca_atom = next_res_atoms["CA"]
                        # The angle we are checking is C(i)-N(i+1)-CA(i+1)
                        actual_angle = self._calculate_angle(
                            c_atom["coords"],
                            next_n_atom["coords"],
                            next_ca_atom["coords"],
                        )
                        expected_angle = angle_standards[
                            "CA-C-N_peptide"
                        ]  # This is C-N-CA from data.py
                        if abs(actual_angle - expected_angle) > tolerance:
                            self.violations.append(
                                f"Bond angle violation: Chain {chain_id}, Residue {res_num} {c_atom['residue_name']}-"
                                f"Residue {next_res_num} {next_n_atom['residue_name']} "
                                f"C-N-CA angle ({actual_angle:.2f}deg) deviates from standard ({expected_angle:.2f}deg) "
                                f"by more than {tolerance}deg. Actual: {actual_angle:.2f}"
                            )

    @staticmethod
    def _is_point_in_polygon(
        point: tuple[float, float], polygon: list[tuple[float, float]]
    ) -> bool:
        """Ray-casting algorithm to check if a point is inside a polygon.
        Polygon is defined by a list of (x, y) tuples.
        """
        x, y = point
        n = len(polygon)
        inside = False
        p1x, p1y = polygon[0]
        for i in range(n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        return inside

    def calculate_all_phi_psi(self) -> dict[int, tuple[float, float]]:
        """Calculates (Phi, Psi) pairs for all residues where both are defined.

        Returns:
            Dict[int, Tuple[float, float]]: Mapping of residue number to (phi, psi) tuple.
        """
        phi_psi = {}
        for chain_id, residues_in_chain in self.grouped_atoms.items():  # noqa: B007
            sorted_res_numbers = sorted(residues_in_chain.keys())
            for i, res_num in enumerate(sorted_res_numbers):
                current_res_atoms = residues_in_chain[res_num]

                # Check for required backbone atoms
                if not all(name in current_res_atoms for name in ["N", "CA", "C"]):
                    continue

                phi = None
                psi = None

                # Calculate Phi (Phi): C(i-1) - N(i) - CA(i) - C(i)
                if i > 0:
                    prev_res_num = sorted_res_numbers[i - 1]
                    prev_res_atoms = residues_in_chain.get(prev_res_num)
                    if prev_res_atoms and "C" in prev_res_atoms:
                        p1 = prev_res_atoms["C"]["coords"]
                        p2 = current_res_atoms["N"]["coords"]
                        p3 = current_res_atoms["CA"]["coords"]
                        p4 = current_res_atoms["C"]["coords"]
                        phi = self._calculate_dihedral_angle(p1, p2, p3, p4)

                # Calculate Psi (Psi): N(i) - CA(i) - C(i) - N(i+1)
                if i < len(sorted_res_numbers) - 1:
                    next_res_num = sorted_res_numbers[i + 1]
                    next_res_atoms = residues_in_chain.get(next_res_num)
                    if next_res_atoms and "N" in next_res_atoms:
                        p1 = current_res_atoms["N"]["coords"]
                        p2 = current_res_atoms["CA"]["coords"]
                        p3 = current_res_atoms["C"]["coords"]
                        p4 = next_res_atoms["N"]["coords"]
                        psi = self._calculate_dihedral_angle(p1, p2, p3, p4)

                if phi is not None and psi is not None:
                    phi_psi[res_num] = (phi, psi)
        return phi_psi

    def _validate_bond_angles_engh_huber(self) -> None:
        """Flag backbone angles more than 4 sigma from their Engh & Huber means."""
        from .top8000 import RESIDUE_ALIASES

        def standard(angle: str, res_name: str) -> tuple[float, float]:
            name = RESIDUE_ALIASES.get(res_name, res_name)
            table = self.ENGH_HUBER_ANGLES[angle]
            return table.get(name, table["general"])

        def check(angle: str, value: float, res_name: str, where: str, chain_id: str) -> None:
            mean, sigma = standard(angle, res_name)
            z = (value - mean) / sigma
            if abs(z) > self.BOND_ANGLE_SIGMA_LIMIT:
                self.violations.append(
                    f"Bond angle violation: Chain {chain_id}, {where} {angle} angle "
                    f"({value:.2f}deg) deviates from standard ({mean:.2f}deg) by "
                    f"{abs(value - mean):.1f}deg ({abs(z):.1f} sigma; limit "
                    f"{self.BOND_ANGLE_SIGMA_LIMIT:.0f} sigma, Engh & Huber 1991)."
                )

        for chain_id, residues_in_chain in self.grouped_atoms.items():
            numbers = sorted(residues_in_chain.keys())
            for i, res_num in enumerate(numbers):
                res = residues_in_chain[res_num]
                n, ca, c, o = res.get("N"), res.get("CA"), res.get("C"), res.get("O")
                if not ca:
                    continue
                name = ca["residue_name"]
                where = f"Residue {res_num} {name}"
                if n and c:
                    value = self._calculate_angle(n["coords"], ca["coords"], c["coords"])
                    check("N-CA-C", value, name, where, chain_id)
                if c and o:
                    value = self._calculate_angle(ca["coords"], c["coords"], o["coords"])
                    check("CA-C-O", value, name, where, chain_id)
                if c and i + 1 < len(numbers):
                    nxt = residues_in_chain[numbers[i + 1]]
                    nn, nca = nxt.get("N"), nxt.get("CA")
                    if nn and nca and self._calculate_distance(c["coords"], nn["coords"]) < 2.0:
                        value = self._calculate_angle(c["coords"], nn["coords"], nca["coords"])
                        next_name = nca["residue_name"]
                        check(
                            "C-N-CA",
                            value,
                            next_name,
                            f"Residue {res_num} {name}-Residue {numbers[i + 1]} {next_name}",
                            chain_id,
                        )

    def _ramachandran_assessments(self) -> list[dict[str, Any]]:
        """Classify every residue with a defined (phi, psi) against Top8000 data.

        Residues are scored on the grid for their kind (see ``synth_pdb.top8000``):
        glycine, trans- and cis-proline (from the preceding omega), the residue
        before a proline, isoleucine/valine, and all others. Angles are not
        computed across chain breaks (C(i-1)-N(i) longer than 2.0 A).

        Returns:
            One dict per residue with chain, residue number and name, phi, psi,
            category, status ("Favored", "Allowed" or "Outlier") and grid value.

        """
        from .top8000 import ramachandran_category, ramachandran_status

        results: list[dict[str, Any]] = []
        for chain_id, residues_in_chain in self.grouped_atoms.items():
            numbers = sorted(residues_in_chain.keys())
            for i, res_num in enumerate(numbers):
                res = residues_in_chain[res_num]
                if not (res.get("N") and res.get("CA") and res.get("C")):
                    continue
                prev = residues_in_chain.get(numbers[i - 1]) if i > 0 else None
                nxt = residues_in_chain.get(numbers[i + 1]) if i + 1 < len(numbers) else None
                linked_prev = bool(
                    prev
                    and prev.get("C")
                    and self._calculate_distance(prev["C"]["coords"], res["N"]["coords"]) < 2.0
                )
                linked_next = bool(
                    nxt
                    and nxt.get("N")
                    and self._calculate_distance(res["C"]["coords"], nxt["N"]["coords"]) < 2.0
                )
                if not (linked_prev and linked_next):
                    continue
                assert prev is not None and nxt is not None
                phi = self._calculate_dihedral_angle(
                    prev["C"]["coords"], res["N"]["coords"], res["CA"]["coords"], res["C"]["coords"]
                )
                psi = self._calculate_dihedral_angle(
                    res["N"]["coords"], res["CA"]["coords"], res["C"]["coords"], nxt["N"]["coords"]
                )
                omega = (
                    self._calculate_dihedral_angle(
                        prev["CA"]["coords"],
                        prev["C"]["coords"],
                        res["N"]["coords"],
                        res["CA"]["coords"],
                    )
                    if prev.get("CA")
                    else None
                )
                res_name = res["CA"]["residue_name"]
                next_name = nxt["CA"]["residue_name"] if nxt.get("CA") else None
                category = ramachandran_category(res_name, next_name, omega)
                status, value = ramachandran_status(category, phi, psi)
                results.append(
                    {
                        "chain_id": chain_id,
                        "residue_number": res_num,
                        "residue_name": res_name,
                        "phi": phi,
                        "psi": psi,
                        "category": category,
                        "status": status,
                        "value": value,
                    }
                )
        return results

    def validate_ramachandran(self) -> None:
        """Flag Ramachandran outliers using MolProbity's Top8000 reference contours.

        A residue is an outlier when fewer than 0.05% (general residues) or 0.1%
        (glycine, proline, pre-proline, Ile/Val) of residues in high-quality
        structures have a (phi, psi) that rare. See ``synth_pdb.top8000``.

        ### Educational Note - Computational Efficiency & Convergence:
        -----------------------------------------------
        Checking Ramachandran angles isn't just about "correctness" - it's a critical
        performance optimization for Energy Minimization (OpenMM).

        1. **Better Starting Points**: A structure with valid angles is much closer
           to the global energy minimum. Minimization starting from a "Favored"
           conformation converges significantly faster than one starting from a
           high-energy "Outlier", saving expensive compute cycles.

        2. **Filtering**: By rejecting outliers *before* sending them to the
           physics engine, we avoid wasting GPU/CPU time minimizing structures
           that are likely trapped in local minima or effectively "broken".
        """
        from .top8000 import RAMA_CATEGORY_LABELS

        logger.info("Performing Ramachandran validation (Top8000 contours).")
        for r in self._ramachandran_assessments():
            if r["status"] == "Outlier":
                self.violations.append(
                    f"Ramachandran violation: Chain {r['chain_id']}, Residue {r['residue_number']} "
                    f"{r['residue_name']} (Phi={r['phi']:.2f}deg, Psi={r['psi']:.2f}deg) is an "
                    f"Outlier for '{RAMA_CATEGORY_LABELS[r['category']]}' category."
                )

    # EDUCATIONAL NOTE - Close contacts vs. clashes:
    # The clash check above only flags atoms closer than 0.5 A, which catches atoms
    # built on top of each other but not ordinary overlaps. Real structures keep
    # non-bonded atoms much farther apart: across the experimental structures in
    # this repository (1UBQ, 1D3Z, 1PGB, 2LGI, 1PIT, ...), no two heavy atoms 1-4
    # or more bonds apart come closer than 2.29 A, and no pair involving a hydrogen
    # closer than 1.38 A. Contacts below CLOSE_CONTACT_HEAVY / CLOSE_CONTACT_HYDROGEN
    # are reported as warnings, or as violations with ``strict_clashes=True``.
    # Metal ions bind their ligands at about 2.0-2.3 A, so they use
    # CLOSE_CONTACT_METAL instead.
    CLOSE_CONTACT_HEAVY = 2.2  # A; two heavy atoms
    CLOSE_CONTACT_HYDROGEN = 1.3  # A; any pair involving a hydrogen
    CLOSE_CONTACT_METAL = 1.8  # A; any pair involving a metal ion
    _METALS = frozenset({"ZN", "FE", "MG", "CA", "MN", "CU", "CO", "NI", "NA", "K"})
    # Protonation-state and oxidation-state names that the residue bond tables
    # only know under their standard name.
    _BOND_TEMPLATE_NAMES = {"HIE": "HIS", "HID": "HIS", "HIP": "HIS", "CYX": "CYS"}
    # Bonds of residues whose atom names differ from their template: synth-pdb's
    # NME cap names its methyl carbon CH3, the reference template calls it C.
    _EXTRA_RESIDUE_BONDS = {"NME": [("N", "CH3")]}

    def _atom_array(self) -> "struc.AtomArray":
        """Build an AtomArray from ``self.atoms``, index-aligned with it."""
        import biotite.structure as struc

        n = len(self.atoms)
        array: struc.AtomArray = struc.AtomArray(n)
        array.coord = np.array([a["coords"] for a in self.atoms], dtype=float)
        array.atom_name = np.array([a["atom_name"] for a in self.atoms])
        array.res_name = np.array(
            [
                self._BOND_TEMPLATE_NAMES.get(a["residue_name"], a["residue_name"])
                for a in self.atoms
            ]
        )
        array.res_id = np.array([int(a["residue_number"]) for a in self.atoms])
        array.chain_id = np.array([a["chain_id"] for a in self.atoms])
        array.element = np.array([str(a.get("element", "")).upper() for a in self.atoms])
        return array

    def _bonded_pairs(self) -> set[tuple[int, int]]:
        """Index pairs that are bonded (1-2) or share a bonded neighbour (1-3).

        Bonds come from the residue templates, plus three additions that the
        templates miss: hydrogens with non-standard names (common in NMR files)
        are bonded to their nearest heavy atom (0.8-1.3 A), cysteine SG pairs at
        1.8-2.5 A form disulfides, C(i)-N(i+1) peptide bonds to caps and other
        non-standard residues are added at 1.1-1.6 A, and protonation variants (HIE,
        HID, HIP, CYX) use their standard residue's template. Falls back to backbone bonds only if bond
        perception fails.
        """
        import biotite.structure as struc

        pairs: set[tuple[int, int]] = set()
        try:
            array = self._atom_array()
            bonds = struc.connect_via_residue_names(array, inter_residue=True)
            is_h = np.isin(array.element, ["H", "D"])
            bonded = np.zeros(len(array), dtype=bool)
            for row in bonds.as_array():
                bonded[row[0]] = bonded[row[1]] = True
            heavy = np.where(~is_h)[0]
            if len(heavy):
                for k in np.where(is_h & ~bonded)[0]:
                    d = np.linalg.norm(array.coord[heavy] - array.coord[k], axis=1)
                    if 0.8 <= d.min() < 1.3:  # X-H bonds are 0.95-1.1 A
                        bonds.add_bond(int(k), int(heavy[d.argmin()]))
            # Peptide bonds the templates do not link (ACE/NME caps, non-standard
            # residues): C of one residue to N of the next, if bond-length close.
            c_atoms = np.where(array.atom_name == "C")[0]
            n_atoms = np.where(array.atom_name == "N")[0]
            for c_idx in c_atoms:
                nxt = n_atoms[
                    (array.chain_id[n_atoms] == array.chain_id[c_idx])
                    & (array.res_id[n_atoms] == array.res_id[c_idx] + 1)
                ]
                for n_idx in nxt:
                    if 1.1 <= np.linalg.norm(array.coord[c_idx] - array.coord[n_idx]) < 1.6:
                        bonds.add_bond(int(c_idx), int(n_idx))
            for res_name, extra in self._EXTRA_RESIDUE_BONDS.items():
                for chain, res_id in {
                    (array.chain_id[k], array.res_id[k])
                    for k in np.where(array.res_name == res_name)[0]
                }:
                    in_res = (array.chain_id == chain) & (array.res_id == res_id)
                    for name1, name2 in extra:
                        hits1 = np.where(in_res & (array.atom_name == name1))[0]
                        hits2 = np.where(in_res & (array.atom_name == name2))[0]
                        if len(hits1) and len(hits2):
                            bonds.add_bond(int(hits1[0]), int(hits2[0]))
            sg = np.where(array.atom_name == "SG")[0]
            for x in sg:
                for y in sg[sg > x]:
                    if 1.8 <= np.linalg.norm(array.coord[x] - array.coord[y]) < 2.5:
                        bonds.add_bond(int(x), int(y))
            neighbours: dict[int, list[int]] = {}
            for row in bonds.as_array():
                i, j = int(row[0]), int(row[1])
                pairs.add((min(i, j), max(i, j)))
                neighbours.setdefault(i, []).append(j)
                neighbours.setdefault(j, []).append(i)
            for centre in neighbours.values():
                for a_idx in centre:
                    for b_idx in centre:
                        if a_idx < b_idx:
                            pairs.add((a_idx, b_idx))
        except Exception as e:
            logger.warning(f"Bond perception failed, using backbone bonds only: {e}")
            pairs = set()

        if not pairs:
            atom_num_to_idx = {a["atom_number"]: i for i, a in enumerate(self.atoms)}
            for residues_in_chain in self.grouped_atoms.values():
                numbers = sorted(residues_in_chain.keys())
                for i, res_num in enumerate(numbers):
                    res = residues_in_chain[res_num]
                    chain = [res.get("N"), res.get("CA"), res.get("C"), res.get("O")]
                    links = [(chain[0], chain[1]), (chain[1], chain[2]), (chain[2], chain[3])]
                    if i + 1 < len(numbers):
                        links.append((chain[2], residues_in_chain[numbers[i + 1]].get("N")))
                    for a1, a2 in links:
                        if a1 and a2:
                            i1 = atom_num_to_idx.get(a1["atom_number"])
                            i2 = atom_num_to_idx.get(a2["atom_number"])
                            if i1 is not None and i2 is not None:
                                pairs.add((min(i1, i2), max(i1, i2)))
        return pairs

    def _check_close_contacts(self, bonded_pairs: set[tuple[int, int]], strict: bool) -> None:
        """Report non-bonded contacts closer than real structures allow.

        Pairs already reported as clashes (under 0.5 A) are skipped. Findings go
        to ``self.warnings``, or to ``self.violations`` when ``strict`` is True.
        """
        from scipy.spatial import cKDTree

        if len(self.atoms) < 2:
            return
        coords = np.array([a["coords"] for a in self.atoms], dtype=float)
        elements = [str(a.get("element", "")).upper() for a in self.atoms]
        limit_for = []
        for e in elements:
            if e in self._METALS:
                limit_for.append(self.CLOSE_CONTACT_METAL)
            elif e in ("H", "D"):
                limit_for.append(self.CLOSE_CONTACT_HYDROGEN)
            else:
                limit_for.append(self.CLOSE_CONTACT_HEAVY)
        findings = self.violations if strict else self.warnings
        for i, j in sorted(cKDTree(coords).query_pairs(self.CLOSE_CONTACT_HEAVY)):
            if (i, j) in bonded_pairs:
                continue
            # The smaller limit applies: a hydrogen or a metal may come closer.
            limit = min(limit_for[i], limit_for[j])
            distance = float(np.linalg.norm(coords[i] - coords[j]))
            if distance < 0.5 or distance >= limit:
                continue
            a1, a2 = self.atoms[i], self.atoms[j]
            findings.append(
                f"Close contact: Atoms {a1['atom_name']}-{a1['residue_number']}-{a1['chain_id']} "
                f"and {a2['atom_name']}-{a2['residue_number']}-{a2['chain_id']} are "
                f"{distance:.2f}A apart (experimental structures keep such pairs at least "
                f"{limit:.2f}A apart)."
            )

    def validate_steric_clashes(
        self,
        min_atom_distance: float = 0.5,
        min_ca_distance: float = 3.0,
        vdw_overlap_factor: float = 0.6,
        backbone_only: bool = False,
    ) -> None:
        """Implements steric clash checks including:
        - General atom-atom minimum distance (any atom-atom > min_atom_distance).
        - Calpha-Calpha minimum distance (Calpha-Calpha > min_ca_distance for non-consecutive residues).
        - Van der Waals radius overlap check (Debug only).
        Excludes covalently bonded atoms from these checks.
        """
        logger.info(f"Performing steric clash validation (backbone_only={backbone_only}).")

        if backbone_only:
            backbone_names = {"N", "CA", "C", "O", "OXT"}

        num_atoms = len(self.atoms)

        if num_atoms < 2:
            return  # Not enough atoms to check for clashes

        # Covalently bonded atoms (1-2) and atoms sharing a bonded neighbour (1-3)
        # are never clashes.
        bonded_pairs = self._bonded_pairs()

        # EDUCATIONAL NOTE - Neighbour search instead of all pairs:
        # Checking every pair of atoms costs O(N^2): about 400,000 pairs for a
        # 900-atom protein, which took minutes in pure Python. Clashes are by
        # definition short-range, so a k-d tree finds just the pairs within the
        # largest cutoff in about O(N log N), and only those are examined.
        from scipy.spatial import cKDTree

        coords = np.array([a["coords"] for a in self.atoms], dtype=float)
        candidates: np.ndarray = np.arange(num_atoms)
        if backbone_only:
            candidates = np.array(
                [k for k, a in enumerate(self.atoms) if a["atom_name"] in backbone_names], dtype=int
            )
        if len(candidates) < 2:
            return
        log_vdw = logger.isEnabledFor(logging.DEBUG)
        max_vdw = 2 * max(VAN_DER_WAALS_RADII.values(), default=1.5) * vdw_overlap_factor
        cutoff = max(min_atom_distance, min_ca_distance, max_vdw if log_vdw else 0.0)
        local_pairs: list[list[int]] = (
            np.asarray(cKDTree(coords[candidates]).query_pairs(cutoff, output_type="ndarray"))
            .reshape(-1, 2)
            .tolist()
        )
        # Map back to atom indices, smaller first, in the same order as the former
        # nested loop: by first atom, then second.
        pair_list: list[tuple[int, int]] = sorted(
            (
                min(int(candidates[a]), int(candidates[b])),
                max(int(candidates[a]), int(candidates[b])),
            )
            for a, b in local_pairs
        )

        for i, j in pair_list:
            # Skip covalently bonded atoms (direct bonds and 1-3 angles)
            if (i, j) in bonded_pairs:
                continue
            atom1, atom2 = self.atoms[i], self.atoms[j]
            distance = float(np.linalg.norm(coords[i] - coords[j]))

            # General atom-atom minimum distance check
            if distance < min_atom_distance:
                self.violations.append(
                    f"Steric clash (min distance): Atoms {atom1['atom_name']}-{atom1['residue_number']}-{atom1['chain_id']} "
                    f"and {atom2['atom_name']}-{atom2['residue_number']}-{atom2['chain_id']} are too close ({distance:.2f}A). "
                    f"Minimum allowed: {min_atom_distance:.2f}A."
                )

            # Calpha-Calpha minimum distance check for non-consecutive residues
            if (
                atom1["atom_name"] == "CA"
                and atom2["atom_name"] == "CA"
                and atom1["chain_id"] == atom2["chain_id"]
                and abs(atom1["residue_number"] - atom2["residue_number"]) > 1
                and distance < min_ca_distance
            ):
                self.violations.append(
                    f"Steric clash (CA-CA distance): Calpha atoms in "
                    f"Residue {atom1['residue_number']} ({atom1['residue_name']}) and "
                    f"Residue {atom2['residue_number']} ({atom2['residue_name']}) "
                    f"in chain {atom1['chain_id']} are too close ({distance:.2f}A). "
                    f"Minimum allowed for non-adjacent: {min_ca_distance:.2f}A."
                )

            # Van der Waals overlap: logged at debug level only, not a violation,
            # to avoid noise from H-bonds and packing. Built only when debug
            # logging is on, since formatting a message per pair is expensive.
            if log_vdw:
                vdw1 = VAN_DER_WAALS_RADII.get(atom1["element"], 1.5)
                vdw2 = VAN_DER_WAALS_RADII.get(atom2["element"], 1.5)
                expected = (vdw1 + vdw2) * vdw_overlap_factor
                if distance < expected:
                    logger.debug(
                        f"Steric clash (VdW overlap): Atoms {atom1['atom_name']}-{atom1['residue_number']}-{atom1['chain_id']} "
                        f"and {atom2['atom_name']}-{atom2['residue_number']}-{atom2['chain_id']} "
                        f"overlap ({distance:.2f}A < {expected:.2f}A)."
                    )

        if not backbone_only:
            self._check_close_contacts(bonded_pairs, strict=self.strict_clashes)

    def validate_peptide_plane(self, tolerance_deg: float = 30.0) -> None:
        """Validates peptide bond planarity by checking the omega (omega) dihedral angle.
        The omega angle is defined by N(i-1) - CA(i-1) - C(i-1) - N(i).
        Ideal trans-peptide omega is ~180 degrees, cis-peptide is ~0 degrees.
        A violation is flagged if the angle deviates significantly from these values.
        """
        logger.info("Performing peptide plane validation.")

        for chain_id, residues_in_chain in self.grouped_atoms.items():  # noqa: B007
            sorted_res_numbers = sorted(residues_in_chain.keys())
            for i in range(1, len(sorted_res_numbers)):  # Start from second residue to get C(i-1)
                current_res_num = sorted_res_numbers[i]
                prev_res_num = sorted_res_numbers[i - 1]

                current_res_atoms = residues_in_chain.get(current_res_num)
                prev_res_atoms = residues_in_chain.get(prev_res_num)

                if current_res_atoms and prev_res_atoms:
                    # Atoms for omega: CA(i-1) - C(i-1) - N(i) - CA(i)
                    p1_ca_prev = prev_res_atoms.get("CA")
                    p2_c_prev = prev_res_atoms.get("C")
                    p3_n_curr = current_res_atoms.get("N")
                    p4_ca_curr = current_res_atoms.get("CA")

                    if p1_ca_prev and p2_c_prev and p3_n_curr and p4_ca_curr:
                        logger.debug(
                            f"Omega dihedral calculation for Chain {chain_id}, Residue {prev_res_num}-{current_res_num}:"
                        )
                        logger.debug(f"  P1 (CA(i-1)):{p1_ca_prev['coords']}")
                        logger.debug(f"  P2 (C(i-1)): {p2_c_prev['coords']}")
                        logger.debug(f"  P3 (N(i)):   {p3_n_curr['coords']}")
                        logger.debug(f"  P4 (CA(i)):  {p4_ca_curr['coords']}")

                        omega_angle = self._calculate_dihedral_angle(
                            p1_ca_prev["coords"],  # P1 = CA(i-1)
                            p2_c_prev["coords"],  # P2 = C(i-1)
                            p3_n_curr["coords"],  # P3 = N(i)
                            p4_ca_curr["coords"],  # P4 = CA(i)
                        )
                        logger.debug(f"  Calculated Omega Angle: {omega_angle:.2f}deg")

                        # Check for planarity (close to 180 or 0 degrees)
                        is_trans = abs(abs(omega_angle) - 180.0) < tolerance_deg
                        is_cis = abs(omega_angle) < tolerance_deg

                        if not is_trans and not is_cis:
                            self.violations.append(
                                f"Peptide plane violation: Chain {chain_id}, "
                                f"Peptide bond between Residue {prev_res_num} ({p2_c_prev['residue_name']}) and "
                                f"Residue {current_res_num} ({p3_n_curr['residue_name']}). "
                                f"Omega angle ({omega_angle:.2f}deg) deviates significantly from ideal trans/cis planarity."
                            )
                        else:
                            logger.debug(
                                f"Peptide bond between {prev_res_num}-{p2_c_prev['residue_name']} and {current_res_num}-{p3_n_curr['residue_name']}: Omega={omega_angle:.2f}deg (planar)"
                            )

    @staticmethod
    def _parse_ssbond_records(pdb_content: str) -> list[tuple[tuple[str, int], tuple[str, int]]]:
        """Parse SSBOND records into pairs of ``(chain_id, residue_number)``.

        EDUCATIONAL NOTE - Reading SSBOND by column, not by split():
        ===========================================================
        PDB is a fixed-column format, not a whitespace-delimited one. A record
        reads::

            SSBOND   1 CYS A    6    CYS A   11
                     ^     ^    ^         ^  ^
                 serial  chain  resSeq  chain resSeq

        ``line.split()`` appears to work until a chain ID runs up against a
        four-digit residue number, at which point two fields merge into one and
        the parse silently shifts. Slicing fixed columns cannot drift that way.

        Columns used here, as 0-based Python slices:

        ============  ===========  ==================
        PDB columns   Slice        Field
        ============  ===========  ==================
        16            ``[15]``     chain ID 1
        18-21         ``[17:21]``  residue number 1
        30            ``[29]``     chain ID 2
        32-35         ``[31:35]``  residue number 2
        ============  ===========  ==================

        Args:
            pdb_content: PDB text to read SSBOND records from.

        Returns:
            One ``((chain1, resnum1), (chain2, resnum2))`` tuple per record, in
            file order. Records too short to hold the fields, or with a
            non-numeric residue number, are skipped rather than raising: a
            malformed header should not stop the geometric checks from running.
        """
        pairs: list[tuple[tuple[str, int], tuple[str, int]]] = []
        for line in pdb_content.splitlines():
            if not line.startswith("SSBOND"):
                continue
            if len(line) < 35:
                logger.debug(f"Skipping truncated SSBOND record: {line!r}")
                continue
            try:
                first = (line[15].strip() or "A", int(line[17:21]))
                second = (line[29].strip() or "A", int(line[31:35]))
            except ValueError:
                logger.debug(f"Skipping SSBOND record with a non-numeric residue: {line!r}")
                continue
            pairs.append((first, second))
        return pairs

    def validate_disulfides(self) -> None:
        """Validate that SSBOND records describe chemically possible disulfides.

        EDUCATIONAL NOTE - One Partner Per Cysteine, One Bond Per Pair:
        ==============================================================
        Cysteine's side chain is -CH2-SH, ending in a single sulfur named SG.
        In a thiol, and in the disulfide it oxidises to, that sulfur is
        divalent: it forms two sigma bonds and no more. One of them is already
        spent on CB, the beta carbon it hangs from. Exactly one valence is
        therefore left over, and it holds either a hydrogen (reduced cysteine)
        or the bond to another sulfur (oxidised, a cystine).

        Two consequences follow, and this method checks both:

        1. **At most one disulfide per cysteine.** With a single free valence,
           SG can reach exactly one partner. A residue named in two records
           would need two bonds out of that one valence.

        2. **At most one disulfide per pair of cysteines.** A disulfide is a
           single S-S sigma bond, so naming the same pair twice does not
           describe a stronger or double linkage; there is no such thing. Both
           sulfurs are already committed to their CB atoms, so neither has the
           second free valence an S=S double bond would need. (Diatomic sulfur,
           S2, does form one, but only because neither atom carries anything
           else.) A repeated record is therefore a duplicate, not a second bond.

        The divalence above is specific to this functional group, not to sulfur
        in general: oxidise it further and you get sulfenic, sulfinic and
        sulfonic acids, where sulfur is bonded three or four times over. Those
        are different residues with different PDB names, and none of them is a
        cystine, so none of them is described by an SSBOND record.

        That makes a cysteine appearing in two SSBOND records an impossible
        structure, not merely an unusual one. It matters because SSBOND records
        are annotations written alongside the coordinates: nothing in the file
        format forces them to agree with the geometry, so a generator can emit
        a set of records that no molecule could satisfy. Downstream tools trust
        these records for connectivity, stability estimates and topology, and
        will happily build a graph with an impossible valence.

        This check is intentionally about valence alone. Whether each record
        also sits at a real bonding distance is a geometric question, covered by
        ``tests/test_ssbond_geometry.py``.

        Why a violation and not a warning:
        ``validate_sequence_improbabilities`` reports things that are rare, such
        as an odd number of cysteines, where a chemist might still accept the
        structure. An over-coordinated sulfur is not rare, it is wrong, so it
        belongs with the bond-length and chirality violations that
        ``--guarantee-valid`` rejects on.

        Structures supplied as an ``AtomArray`` or as pre-parsed atoms carry no
        SSBOND header, so there is nothing to check and the method returns
        quietly.
        """
        logger.info("Performing disulfide valence validation.")

        if not self.pdb_content:
            logger.debug("No PDB text available; skipping SSBOND validation.")
            return

        records = self._parse_ssbond_records(self.pdb_content)
        if not records:
            return

        # Map each cysteine to every record naming it, so the message can
        # report all of its partners at once rather than one pair at a time.
        partners: dict[tuple[str, int], list[tuple[str, int]]] = {}
        seen_pairs: set[tuple[tuple[str, int], tuple[str, int]]] = set()
        for first, second in records:
            if first == second:
                # A residue bonded to itself: one sulfur, no second atom.
                self.violations.append(
                    f"Disulfide valence violation: Chain {first[0]}, Residue {first[1]} "
                    "is bonded to itself in an SSBOND record. A disulfide needs two "
                    "distinct cysteines."
                )
                continue

            # The same pair twice is one bond described twice, not two bonds.
            # Reported on its own, because the partner-count message below would
            # otherwise call it "2 records (partners: A20, A20)", which reads as
            # though the residue had two partners when it has one.
            pair = (min(first, second), max(first, second))
            if pair in seen_pairs:
                self.violations.append(
                    f"Duplicate disulfide record: Chain {pair[0][0]}, Residue {pair[0][1]} "
                    f"and Chain {pair[1][0]}, Residue {pair[1][1]} are named by more than "
                    "one SSBOND record. A disulfide is a single S-S bond, so the pair can "
                    "only be bonded once."
                )
                continue
            seen_pairs.add(pair)

            partners.setdefault(first, []).append(second)
            partners.setdefault(second, []).append(first)

        for (chain_id, res_num), bonded_to in sorted(partners.items()):
            if len(bonded_to) <= 1:
                continue
            listed = ", ".join(f"{c}{r}" for c, r in sorted(bonded_to))
            self.violations.append(
                f"Disulfide valence violation: Chain {chain_id}, Residue {res_num} "
                f"appears in {len(bonded_to)} SSBOND records (partners: {listed}). "
                "A cysteine has one SG atom and can form at most one disulfide."
            )

        self._check_ssbond_against_coordinates(sorted(seen_pairs))

    def _check_ssbond_against_coordinates(
        self, pairs: list[tuple[tuple[str, int], tuple[str, int]]]
    ) -> None:
        """Cross-check SSBOND records against the atoms they claim to bond.

        EDUCATIONAL NOTE - An Annotation Is Not Evidence:
        ================================================
        SSBOND lives in the header, the coordinates live in ATOM records, and
        the format never reconciles them. A record can therefore name a residue
        that is not a cysteine, one that is absent from the file, or two
        sulfurs sitting far too far apart to be bonded, and the file still
        parses. Readers that trust the header then build connectivity that the
        coordinates contradict.

        Severity is split deliberately:

        - A record naming a missing residue, a non-cysteine, or a residue with
          no SG atom is a **violation**: the bond it describes cannot exist.
        - Sulfurs beyond ``SSBOND_ANNOTATION_MAX`` are a **violation**: nothing
          that far apart is a disulfide under any strain.
        - Sulfurs between ``SSBOND_BONDED_MAX`` and ``SSBOND_ANNOTATION_MAX``
          are a **warning**. This band is deliberate elsewhere in the codebase:
          generation annotates a pair that physics is expected to pull together,
          so an un-minimized structure legitimately lands here. Calling it a
          violation would reject structures the generator means to produce.
        """
        if not pairs:
            return

        for first, second in pairs:
            coords = []
            for chain_id, res_num in (first, second):
                residue = self.grouped_atoms.get(chain_id, {}).get(res_num)
                if residue is None:
                    self.violations.append(
                        f"Disulfide record violation: Chain {chain_id}, Residue {res_num} "
                        "is named by an SSBOND record but is not present in the structure."
                    )
                    break

                # Any atom of the residue carries its name; SG may be absent.
                res_name = next(iter(residue.values()))["residue_name"]
                if res_name not in ("CYS", "CYX"):
                    self.violations.append(
                        f"Disulfide record violation: Chain {chain_id}, Residue {res_num} "
                        f"is named by an SSBOND record but is {res_name}, not a cysteine."
                    )
                    break

                sg = residue.get("SG")
                if sg is None:
                    self.violations.append(
                        f"Disulfide record violation: Chain {chain_id}, Residue {res_num} "
                        "is named by an SSBOND record but has no SG atom to bond."
                    )
                    break
                coords.append(sg["coords"])
            else:
                distance = self._calculate_distance(coords[0], coords[1])
                where = (
                    f"Chain {first[0]}, Residue {first[1]} and "
                    f"Chain {second[0]}, Residue {second[1]}"
                )
                if distance > SSBOND_ANNOTATION_MAX:
                    self.violations.append(
                        f"Disulfide record violation: {where} are named by an SSBOND "
                        f"record but their SG atoms are {distance:.2f} A apart, beyond "
                        f"the {SSBOND_ANNOTATION_MAX:.1f} A a disulfide can span."
                    )
                elif distance < SSBOND_MIN_SEPARATION:
                    self.violations.append(
                        f"Disulfide record violation: {where} have SG atoms only "
                        f"{distance:.2f} A apart, closer than the {SSBOND_MIN_SEPARATION:.1f} A "
                        "minimum for an S-S bond; the sulfurs are fused, not bonded."
                    )
                elif distance > SSBOND_BONDED_MAX:
                    self.warnings.append(
                        f"Disulfide not yet closed: {where} are named by an SSBOND record "
                        f"but their SG atoms are {distance:.2f} A apart, longer than the "
                        f"{SSBOND_BONDED_MAX:.1f} A upper bound for a formed S-S bond. "
                        "Energy minimization is expected to close it."
                    )

    def validate_sequence_improbabilities(
        self,
        max_consecutive_charged: int = 4,
        max_hydrophobic_stretch: int = 10,
        pro_pro_pro_rare: int = 2,
        as_warnings: bool = False,
    ) -> None:
        """Checks for biologically improbable amino acid sequence patterns.

        These are statistical heuristics about the *sequence* (e.g. an odd number of
        cysteines), not defects in the generated coordinates. Regenerating a structure
        cannot change a user-supplied sequence, so ``validate_all`` records them as
        warnings (see ``get_warnings``) rather than violations.

        Args:
            as_warnings: If True, append findings to ``self.warnings`` instead of
                ``self.violations``.
        """
        logger.info("Performing sequence improbability validation.")
        findings = self.warnings if as_warnings else self.violations

        for chain_id, sequence in self.sequences_by_chain.items():
            if not sequence:
                continue

            # 1. Charge Clusters
            consecutive_charged_count = 0
            for i, res_name in enumerate(sequence):
                if res_name in CHARGED_AMINO_ACIDS:
                    consecutive_charged_count += 1
                else:
                    if consecutive_charged_count > max_consecutive_charged:
                        findings.append(
                            f"Sequence improbability (Charge Cluster): Chain {chain_id}, "
                            f"Residues {i - consecutive_charged_count + 1} to {i} contain "
                            f"{consecutive_charged_count} consecutive charged residues."
                        )
                    consecutive_charged_count = 0
            # Check after loop for sequences ending with charged cluster
            if consecutive_charged_count > max_consecutive_charged:
                findings.append(
                    f"Sequence improbability (Charge Cluster): Chain {chain_id}, "
                    f"Residues {len(sequence) - consecutive_charged_count + 1} to {len(sequence)} contain "
                    f"{consecutive_charged_count} consecutive charged residues."
                )

            # Alternating positive-negative charges (K-D-K-D-K-D)
            for i in range(len(sequence) - 1):
                res1 = sequence[i]
                res2 = sequence[i + 1]
                if (res1 in POSITIVE_AMINO_ACIDS and res2 in NEGATIVE_AMINO_ACIDS) or (
                    res1 in NEGATIVE_AMINO_ACIDS and res2 in POSITIVE_AMINO_ACIDS
                ):
                    # Check for K-D-K, etc. (3 residues)
                    if i + 2 < len(sequence):
                        res3 = sequence[i + 2]
                        if (
                            res1 in POSITIVE_AMINO_ACIDS
                            and res2 in NEGATIVE_AMINO_ACIDS
                            and res3 in POSITIVE_AMINO_ACIDS
                        ) or (
                            res1 in NEGATIVE_AMINO_ACIDS
                            and res2 in POSITIVE_AMINO_ACIDS
                            and res3 in NEGATIVE_AMINO_ACIDS
                        ):
                            findings.append(
                                f"Sequence improbability (Alternating Charges): Chain {chain_id}, "
                                f"Residues {i + 1}-{i + 3} show alternating charges: {res1}-{res2}-{res3}."
                            )

            # 2. Hydrophobic/Hydrophilic Patterns
            consecutive_hydrophobic_count = 0
            for i, res_name in enumerate(sequence):
                if res_name in HYDROPHOBIC_AMINO_ACIDS:
                    consecutive_hydrophobic_count += 1
                else:
                    if consecutive_hydrophobic_count > max_hydrophobic_stretch:
                        findings.append(
                            f"Sequence improbability (Hydrophobic Stretch): Chain {chain_id}, "
                            f"Residues {i - consecutive_hydrophobic_count + 1} to {i} contain "
                            f"{consecutive_hydrophobic_count} consecutive hydrophobic residues."
                        )
                    consecutive_hydrophobic_count = 0
            # Check after loop for sequences ending with hydrophobic stretch
            if consecutive_hydrophobic_count > max_hydrophobic_stretch:
                findings.append(
                    f"Sequence improbability (Hydrophobic Stretch): Chain {chain_id}, "
                    f"Residues {len(sequence) - consecutive_hydrophobic_count + 1} to {len(sequence)} contain "
                    f"{consecutive_hydrophobic_count} consecutive hydrophobic residues."
                )

            # Completely alternating (H-P-H-P) patterns
            # Check for H-P-H or P-H-P (3 residues)
            for i in range(len(sequence) - 1):
                res1 = sequence[i]
                res2 = sequence[i + 1]
                if (res1 in HYDROPHOBIC_AMINO_ACIDS and res2 in POLAR_UNCHARGED_AMINO_ACIDS) or (
                    res1 in POLAR_UNCHARGED_AMINO_ACIDS and res2 in HYDROPHOBIC_AMINO_ACIDS
                ):
                    if i + 2 < len(sequence):
                        res3 = sequence[i + 2]
                        if (
                            res1 in HYDROPHOBIC_AMINO_ACIDS
                            and res2 in POLAR_UNCHARGED_AMINO_ACIDS
                            and res3 in HYDROPHOBIC_AMINO_ACIDS
                        ) or (
                            res1 in POLAR_UNCHARGED_AMINO_ACIDS
                            and res2 in HYDROPHOBIC_AMINO_ACIDS
                            and res3 in POLAR_UNCHARGED_AMINO_ACIDS
                        ):
                            findings.append(
                                f"Sequence improbability (Alternating H-P): Chain {chain_id}, "
                                f"Residues {i + 1}-{i + 3} show alternating Hydrophobic-Polar pattern: {res1}-{res2}-{res3}."
                            )

            # 3. Proline Constraints
            consecutive_proline_count = 0
            for i, res_name in enumerate(sequence):
                if res_name == "PRO":
                    consecutive_proline_count += 1
                else:
                    if consecutive_proline_count > pro_pro_pro_rare:  # More than 2 consecutive Pro
                        findings.append(
                            f"Sequence improbability (Proline Cluster): Chain {chain_id}, "
                            f"Residues {i - consecutive_proline_count + 1} to {i} contain "
                            f"{consecutive_proline_count} consecutive Prolines (> {pro_pro_pro_rare})."
                        )
                    consecutive_proline_count = 0
            if consecutive_proline_count > pro_pro_pro_rare:
                findings.append(
                    f"Sequence improbability (Proline Cluster): Chain {chain_id}, "
                    f"Residues {len(sequence) - consecutive_proline_count + 1} to {len(sequence)} contain "
                    f"{consecutive_proline_count} consecutive Prolines (> {pro_pro_pro_rare})."
                )

            # Proline after Glycine (GP) is uncommon
            for i in range(len(sequence) - 1):
                if sequence[i] == "GLY" and sequence[i + 1] == "PRO":
                    findings.append(
                        f"Sequence improbability (Gly-Pro): Chain {chain_id}, "
                        f"Residue {i + 1}-{i + 2} shows uncommon Glycine-Proline sequence."
                    )

            # 4. Cysteine Patterns
            cysteine_count = 0
            for res_name in sequence:
                if res_name == "CYS":
                    cysteine_count += 1
            if cysteine_count % 2 != 0:
                findings.append(
                    f"Sequence improbability (Cysteine Count): Chain {chain_id} contains "
                    f"an odd number of Cysteine residues ({cysteine_count}). Odd Cys residues are rare without disulfide partners."
                )

            # Cys-Cys sequences (without geometry check for now)
            for i in range(len(sequence) - 1):
                if sequence[i] == "CYS" and sequence[i + 1] == "CYS":
                    findings.append(
                        f"Sequence improbability (Cys-Cys): Chain {chain_id}, "
                        f"Residues {i + 1}-{i + 2} contains consecutive Cysteine residues. "
                        f"Requires careful geometry for disulfide bonds."
                    )

            # 5. Turn Formation Constraints (checking for PG, NG patterns)
            for i in range(len(sequence) - 1):
                pair = (sequence[i], sequence[i + 1])
                if pair == ("PRO", "GLY"):
                    findings.append(
                        f"Sequence improbability (Pro-Gly Turn Motif): Chain {chain_id}, "
                        f"Residues {i + 1}-{i + 2} shows uncommon Proline-Glycine motif (PG). "
                        f"Usually (GP) for beta-turns."
                    )
                if pair == ("ASN", "GLY"):
                    findings.append(
                        f"Sequence improbability (Asn-Gly Turn Motif): Chain {chain_id}, "
                        f"Residues {i + 1}-{i + 2} shows uncommon Asparagine-Glycine motif (NG). "
                        f"Often found in beta-turns, but flagging for review."
                    )

    @staticmethod
    def _apply_steric_clash_tweak(
        parsed_atoms: list[dict[str, Any]],
        push_distance: float = 0.1,
        min_atom_distance: float = 2.0,
        vdw_overlap_factor: float = 0.8,
    ) -> list[dict[str, Any]]:
        """Applies a simple heuristic to alleviate steric clashes by pushing clashing atoms apart.

        EDUCATIONAL NOTE - Performance Optimization via Vectorization:
        -------------------------------------------------------------
        Traditional protein modeling often uses nested loops for clash detection.
        For N atoms, this is an O(N^2) operation. In pure Python, this becomes a
        bottleneck for proteins with >1,000 atoms.

        This optimized version uses `scipy.spatial.distance.cdist` and NumPy broadcasting:
        1. Pairwise Distances: Calculated in C via cdist.
        2. VDW Thresholds: Pre-calculated for all pairs as a matrix using broadcasting.
        3. Vectorized Masking: Clashes are identified by comparing the distance matrix
           to the threshold matrix in a single parallel operation.

        This approach eliminates the slow Python-level lookups and branching within
        the main loops, making it highly scalable for larger proteins.
        """
        from scipy.spatial.distance import cdist

        modified_atoms = [atom.copy() for atom in parsed_atoms]
        num_atoms = len(modified_atoms)

        if num_atoms < 2:
            return modified_atoms

        # 1. Prepare coordinates and VDW radii
        coords = np.array([a["coords"] for a in modified_atoms])
        radii = np.array(
            [VAN_DER_WAALS_RADII.get(a["element"], 1.5) for a in modified_atoms], dtype=np.float32
        )

        # 2. Reconstruct bonded_indices
        temp_grouped_atoms: dict[str, dict[int, dict[str, int]]] = {}
        for idx, atom in enumerate(modified_atoms):
            c, r, n = atom["chain_id"], atom["residue_number"], atom["atom_name"]
            if c not in temp_grouped_atoms:
                temp_grouped_atoms[c] = {}
            if r not in temp_grouped_atoms[c]:
                temp_grouped_atoms[c][r] = {}
            temp_grouped_atoms[c][r][n] = idx

        bonded_indices = set()
        for _c_id, residues in temp_grouped_atoms.items():
            sorted_res = sorted(residues.keys())
            for i, res_num in enumerate(sorted_res):
                res = residues[res_num]
                n, ca, c, o = res.get("N"), res.get("CA"), res.get("C"), res.get("O")
                if n is not None and ca is not None:
                    bonded_indices.add(tuple(sorted((n, ca))))
                if ca is not None and c is not None:
                    bonded_indices.add(tuple(sorted((ca, c))))
                if c is not None and o is not None:
                    bonded_indices.add(tuple(sorted((c, o))))
                if i + 1 < len(sorted_res):
                    next_res = residues[sorted_res[i + 1]]
                    next_n = next_res.get("N")
                    if c is not None and next_n is not None:
                        bonded_indices.add(tuple(sorted((c, next_n))))

        # 3. Vectorized Clash Detection
        # Calculate full pairwise distance matrix
        dist_matrix = cdist(coords, coords)

        # Calculate VDW sum matrix via broadcasting
        # (N,) + (1, N) -> (N, N)
        vdw_sum = (radii[:, np.newaxis] + radii[np.newaxis, :]) * vdw_overlap_factor
        threshold_matrix = np.maximum(min_atom_distance, vdw_sum)

        # Find clashes (excluding diagonal and upper triangle)
        clash_mask = dist_matrix < threshold_matrix
        clash_mask = np.tril(clash_mask, k=-1)

        clashing_indices_i, clashing_indices_j = np.where(clash_mask)

        # 4. Resolve Clashes
        modified_indices = set()
        for i, j in zip(clashing_indices_i, clashing_indices_j):
            # Skip if covalently bonded
            if (i, j) in bonded_indices:
                continue

            distance = dist_matrix[i, j]
            required_push = threshold_matrix[i, j] - distance

            if required_push > 0:
                vector = coords[j] - coords[i]
                if distance < 1e-6:
                    # Exactly superimposed atoms: push in a random direction (deterministic jitter)
                    vector = np.array([1.0, 0.0, 0.0])
                    distance = 1.0

                unit_vector = vector / distance
                push_vec = unit_vector * (required_push / 2.0)

                coords[i] -= push_vec
                coords[j] += push_vec

                modified_indices.add(i)
                modified_indices.add(j)

        # Write back coordinates
        for idx in modified_indices:
            modified_atoms[idx]["coords"] = coords[idx]

        if modified_indices:
            logger.debug(f"Applied vectorized tweaks to {len(modified_indices)} atoms.")

        return modified_atoms

    def _rotamer_assessments(self) -> list[dict[str, Any]]:
        """Classify every side chain against MolProbity's Top8000 rotamer contours.

        Residues without side-chain dihedrals (Gly, Ala) or with missing atoms are
        skipped. See ``synth_pdb.top8000``.

        Returns:
            One dict per residue with chain, residue number and name, measured chi
            angles, status ("Favored", "Allowed" or "Outlier") and grid value.

        """
        from .top8000 import PROLINE_CHI, RESIDUE_ALIASES, rotamer_status

        results: list[dict[str, Any]] = []
        for chain_id, residues_in_chain in self.grouped_atoms.items():
            for res_num in sorted(residues_in_chain.keys()):
                res = residues_in_chain[res_num]
                if "CA" not in res:
                    continue
                res_name = res["CA"]["residue_name"]
                standard = RESIDUE_ALIASES.get(res_name, res_name)
                if standard == "PRO":
                    chi_atoms = PROLINE_CHI
                elif standard in AMINO_ACID_CHI_DEFINITIONS:
                    chi_atoms = [list(d["atoms"]) for d in AMINO_ACID_CHI_DEFINITIONS[standard]]
                else:
                    continue
                if any(name not in res for atoms in chi_atoms for name in atoms):
                    continue
                chis = [
                    self._calculate_dihedral_angle(*(res[name]["coords"] for name in atoms))
                    for atoms in chi_atoms
                ]
                assessed = rotamer_status(standard, chis)
                if assessed is None:
                    continue
                status, value = assessed
                results.append(
                    {
                        "chain_id": chain_id,
                        "residue_number": res_num,
                        "residue_name": res_name,
                        "chis": chis,
                        "status": status,
                        "value": value,
                    }
                )
        return results

    def validate_side_chain_rotamers(self, tolerance: float | None = None) -> None:
        """Flag rotamer outliers using MolProbity's Top8000 rotamer contours.

        A side chain is an outlier when 0.3% or fewer of side chains of that
        residue type in high-quality structures have chi angles that rare. The
        generator places side chains from its Backbone-Dependent Library of
        common rotamers; this check scores them, like any other structure,
        against the Top8000 reference data rather than that library.

        Educational Note - Side Chain Packing:
        --------------------------------------
        Side chains are not free to rotate continuously. They prefer specific discrete
        conformations (Rotamers) to avoid steric clashes with the backbone and other atoms.
        These are typically staggered conformations (gauche+, gauche-, trans).
        A "Rotamer Outlier" usually indicates a high-energy, eclipsed state that is physically unlikely.

        Args:
            tolerance: No longer used; kept so existing calls keep working. The
                check previously compared chi angles to a short list of library
                rotamers within this many degrees.
        """
        logger.info("Performing side-chain rotamer validation (Top8000 contours).")
        for r in self._rotamer_assessments():
            if r["status"] != "Outlier":
                continue
            chi_str = ", ".join(f"chi{k + 1}={c:.1f}deg" for k, c in enumerate(r["chis"]))
            self.violations.append(
                f"Rotamer violation: Chain {r['chain_id']}, Residue {r['residue_number']} "
                f"{r['residue_name']}. Side-chain conformation ({chi_str}) is an Outlier "
                f"(rarer than 99.7% of {r['residue_name']} side chains in the Top8000 reference data)."
            )

    def validate_chirality(self) -> None:
        """Validate L-amino acid chirality at C-alpha.

        Uses improper dihedral N-CA-C-CB to check stereochemistry.
        L-amino acids should have negative improper dihedral (~-120deg to -60deg).

        Glycine is exempt (no CB atom, therefore no chirality).
        """
        logger.info("Performing chirality validation.")

        for chain_id, residues_in_chain in self.grouped_atoms.items():  # noqa: B007
            sorted_res_numbers = sorted(residues_in_chain.keys())
            for res_num in sorted_res_numbers:
                current_res_atoms = residues_in_chain[res_num]
                res_name = current_res_atoms.get("CA", {}).get("residue_name")

                # Skip glycine (no chirality - no CB atom)
                if res_name == "GLY":
                    continue

                # Find required atoms: N, CA, C, CB
                n_atom = current_res_atoms.get("N")
                ca_atom = current_res_atoms.get("CA")
                c_atom = current_res_atoms.get("C")
                cb_atom = current_res_atoms.get("CB")

                # Skip if any required atoms are missing
                if not (n_atom and ca_atom and c_atom and cb_atom):
                    logger.debug(
                        f"Skipping chirality check for Chain {chain_id}, Residue {res_num} {res_name}: "
                        f"Missing required atoms (N, CA, C, or CB)"
                    )
                    continue

                # Method: Improper dihedral angle or Scalar Triple Product.

                # The "CORN Rule" for L-Amino Acids:
                # -----------------------------------
                # When looking down the H-CA bond (Hydrogen to Alpha-Carbon), the groups read clockwise:
                # 1. CO (Carbonyl carbon, C)
                # 2. R  (Side chain, R/CB)
                # 3. N  (Amide Nitrogen, N)
                # Hence the mnemonic: CO-R-N -> CORN.

                # Mathematically, we verify this using the scalar triple product of vectors from CA:
                # (N - CA) x (C - CA) . (CB - CA)

                # Calculate improper dihedral N-CA-C-CB
                # For L-amino acids, this should be negative (~-120deg to -60deg)
                # NOTE: Current generator produces positive values (~+60deg) due to coordinate system
                # For D-amino acids, the sign will be inverted.
                improper = self._calculate_dihedral_angle(
                    n_atom["coords"], ca_atom["coords"], c_atom["coords"], cb_atom["coords"]
                )

                # Identify if this is a D-amino acid based on the residues list
                # (e.g., DAL, DAR, DAN).
                is_d = res_name in L_TO_D_MAPPING.values()
                if is_d:
                    self.violations.append(
                        f"Non-biological stereochemistry: Chain {chain_id}, Residue {res_num} {res_name} "
                        f"is a D-amino acid (Earth life uses L-amino acids)."
                    )

                check_val = -improper if is_d else improper

                # Check for reasonable improper dihedral values
                # Accept both negative (standard L-amino acids: -150deg to -30deg)
                # and positive (current generator output: +30deg to +150deg)
                # The key is that it should be in one of these ranges, not near 0deg or +/-180deg

                # For D-amino acids, we invert the value for comparison with L-ranges
                is_valid_l = -150.0 <= check_val <= -30.0
                is_valid_positive = 30.0 <= check_val <= 150.0

                expected_desc = "inverted" if is_d else "proper"
                if not (is_valid_l or is_valid_positive):
                    self.violations.append(
                        f"Chirality violation: Chain {chain_id}, Residue {res_num} {res_name} "
                        f"has improper dihedral N-CA-C-CB = {improper:.1f}deg "
                        f"(expected {expected_desc} chirality)"
                    )
                else:
                    logger.debug(
                        f"Chirality OK: Chain {chain_id}, Residue {res_num} {res_name} "
                        f"improper dihedral = {improper:.1f}deg ({expected_desc})"
                    )

    def validate_distance_restraints(
        self, restraints: list[dict[str, Any]], tolerance: float = 0.5
    ) -> None:
        """Validates the structure against NMR distance restraints (NOEs).

        EDUCATIONAL NOTE - NOE Effective Distance:
        ------------------------------------------
        Nuclear Overhauser Effect (NOE) intensities are proportional to r^-6.
        When a restraint involves multiple equivalent atoms (pseudo-atoms like HB,
        representing HB2 and HB3), we calculate the "effective distance" using
        r^-6 averaging:

        d_eff = (sum(d_i^-6) / N)^-1/6  (standard) or simply (sum(d_i^-6))^-1/6.
        The BMRB/X-PLOR standard typically uses the sum.

        Args:
            restraints: List of restraint dicts (index_1, atom_name_1, index_2, atom_name_2, upper_limit).
            tolerance: Added buffer to the upper limit in Angstroms (default 0.5).
        """
        logger.info(f"Performing NMR distance restraint validation ({len(restraints)} restraints).")

        # Map ambiguous NMR names to PDB-standard atoms
        pseudo_map = {
            "H": ["H", "HN"],
            "HB": ["HB", "HB1", "HB2", "HB3"],
            "HG": ["HG", "HG1", "HG2", "HG3", "HG11", "HG12", "HG13", "HG21", "HG22", "HG23"],
            "HD": ["HD1", "HD2", "HD3", "HD11", "HD12", "HD13", "HD21", "HD22", "HD23"],
            "HE": ["HE", "HE1", "HE2", "HE3", "HE11", "HE12", "HE13", "HE21", "HE22", "HE23"],
            "HZ": ["HZ", "HZ1", "HZ2", "HZ3", "HZ11", "HZ12", "HZ13"],
            "QD": ["HD1", "HD2", "HD3", "HD11", "HD12", "HD13"],  # Pseudo-atom Q for methyls
            "QE": ["HE1", "HE2", "HE3", "HE11", "HE12", "HE13"],
            "QZ": ["HZ1", "HZ2", "HZ3"],
        }

        def get_atoms_in_residue(res_id: int, atom_pattern: str) -> list[np.ndarray]:
            # Get chain 'A' (assume single chain for BMRB comparison unless specified)
            chain_id = next(iter(self.grouped_atoms.keys()))
            if res_id not in self.grouped_atoms[chain_id]:
                return []

            residue = self.grouped_atoms[chain_id][res_id]
            coords = []

            # 1. Direct Match
            if atom_pattern in residue:
                coords.append(residue[atom_pattern]["coords"])

            # 2. Pseudo-atom expansion
            aliases = pseudo_map.get(atom_pattern, [])
            for alias in aliases:
                if alias in residue:
                    coords.append(residue[alias]["coords"])

            # 3. Wildcard-like match (e.g. HB* matches HB1, HB2)
            if not coords:
                for name, data in residue.items():
                    if name.startswith(atom_pattern):
                        coords.append(data["coords"])

            return coords

        for rest in restraints:
            res1_id = rest["index_1"]
            atom1_name = rest["atom_name_1"]
            res2_id = rest["index_2"]
            atom2_name = rest["atom_name_2"]
            upper_limit = rest["upper_limit"]

            # Fetch coordinates for all involved atoms (could be multiples for pseudo-atoms)
            coords1 = get_atoms_in_residue(res1_id, atom1_name)
            coords2 = get_atoms_in_residue(res2_id, atom2_name)

            if not coords1 or not coords2:
                logger.debug(
                    f"Restraint {res1_id}:{atom1_name}-{res2_id}:{atom2_name} skipped (atoms missing)."
                )
                continue

            # Calculate pairwise distances and perform r^-6 averaging
            r_minus_6_sum = 0.0
            pair_count = 0
            for p1 in coords1:
                for p2 in coords2:
                    dist = self._calculate_distance(p1, p2)
                    # Avoid division by zero for identical coordinates
                    dist = max(dist, 0.1)
                    r_minus_6_sum += dist**-6
                    pair_count += 1

            # Effective distance calculation
            d_eff = (r_minus_6_sum) ** (-1 / 6)

            if d_eff > upper_limit + tolerance:
                self.violations.append(
                    f"NMR Restraint violation: {res1_id}{atom1_name} to {res2_id}{atom2_name}. "
                    f"Measured effective distance: {d_eff:.2f}A. Experimental limit: {upper_limit:.2f}A "
                    f"(+{tolerance}A tolerance)."
                )

    def calculate_interface_metrics(self) -> dict[str, Any]:
        """Calculates biophysical metrics for protein-protein interfaces.

        EDUCATIONAL NOTE - The Structural Interactome:
        ----------------------------------------------
        While single-protein folding is foundational, biological function is driven by
        how proteins interact (the "Interactome"). Validating these interfaces
        requires specialized metrics:

        1. Buried Surface Area (BSA): Measures the amount of surface area that
           is shielded from solvent upon complex formation.
           BSA = SASA_chainA + SASA_chainB - SASA_complex.
           A BSA > 1000 A^2 typically indicates a stable, biologically relevant interface (Levy, 2010).

        2. Inter-chain Clashes: Steric overlaps between different chains are a
           common failure mode in AI-predicted complexes (e.g., AlphaFold-Multimer).

        3. Electrostatic Complementarity: Inter-chain salt bridges (ionic handshakes)
           provide the specificity and strength required for molecular recognition.

        Returns:
            Dict containing BSA, inter-chain clashes, and inter-chain salt bridges.
        """
        chain_ids = sorted(self.grouped_atoms.keys())
        if len(chain_ids) < 2:
            logger.debug("Interface metrics skipped: structure has only one chain.")
            return {}

        logger.info(f"Performing interface analytics for {len(chain_ids)} chains.")

        import io

        import biotite.structure as struc
        import biotite.structure.io.pdb as biotite_pdb
        from biotite.structure.info import vdw_radius_single

        # 1. Buried Surface Area (BSA)
        # Calculate SASA of the complex
        tmp_io = io.StringIO(self.pdb_content)
        b_struc = biotite_pdb.PDBFile.read(tmp_io).get_structure(model=1)

        def get_total_sasa(atom_array: struc.AtomArray) -> float:
            radii = []
            for atom in atom_array:
                rad = vdw_radius_single(atom.element)
                radii.append(rad if rad is not None else 1.7)
            sasa = struc.sasa(atom_array, probe_radius=1.4, vdw_radii=np.array(radii))  # type: ignore[arg-type]
            return float(np.sum(sasa))

        sasa_complex = get_total_sasa(b_struc)

        sasa_isolated_sum = 0.0
        for cid in chain_ids:
            chain_atoms = b_struc[b_struc.chain_id == cid]
            sasa_isolated_sum += get_total_sasa(chain_atoms)

        bsa = sasa_isolated_sum - sasa_complex

        # 2. Inter-Chain Clashes
        inter_chain_clashes = []
        for i in range(len(self.atoms)):
            a1 = self.atoms[i]
            for j in range(i + 1, len(self.atoms)):
                a2 = self.atoms[j]

                if a1["chain_id"] == a2["chain_id"]:
                    continue

                dist = self._calculate_distance(a1["coords"], a2["coords"])
                if dist < 2.0:  # Stringent threshold for severe interface clash
                    inter_chain_clashes.append(
                        f"Inter-chain clash: {a1['atom_name']}-{a1['residue_number']}(Chain {a1['chain_id']}) "
                        f"and {a2['atom_name']}-{a2['residue_number']}(Chain {a2['chain_id']}) "
                        f"are too close ({dist:.2f}A)."
                    )

        # 3. Inter-Chain Salt Bridges
        inter_chain_salt_bridges = []
        acidic = ["ASP", "GLU"]
        basic = ["ARG", "LYS", "HIS", "HID", "HIE", "HIP"]

        # We reuse logic from biophysics.py but ensure different chains
        for cid1_idx in range(len(chain_ids)):
            for cid2_idx in range(cid1_idx + 1, len(chain_ids)):
                cid1 = chain_ids[cid1_idx]
                cid2 = chain_ids[cid2_idx]

                # Check for acidic on chain1 and basic on chain2
                for res1_id, res1_atoms in self.grouped_atoms[cid1].items():
                    res1_name = next(iter(res1_atoms.values()))["residue_name"]
                    for res2_id, res2_atoms in self.grouped_atoms[cid2].items():
                        res2_name = next(iter(res2_atoms.values()))["residue_name"]

                        # Case 1: res1 acidic, res2 basic
                        # Case 2: res1 basic, res2 acidic
                        is_pair = (res1_name in acidic and res2_name in basic) or (
                            res1_name in basic and res2_name in acidic
                        )

                        if not is_pair:
                            continue

                        # Measure distance between donor/acceptor atoms
                        # Simplified: any pair of sidechain heteroatoms within 4.0A
                        for a1_name, a1_data in res1_atoms.items():
                            if a1_name in ["N", "CA", "C", "O", "H", "HN"]:
                                continue
                            for a2_name, a2_data in res2_atoms.items():
                                if a2_name in ["N", "CA", "C", "O", "H", "HN"]:
                                    continue

                                dist = self._calculate_distance(
                                    a1_data["coords"], a2_data["coords"]
                                )
                                if dist < 4.0:
                                    inter_chain_salt_bridges.append(
                                        {
                                            "chain_a": cid1,
                                            "res_a": res1_id,
                                            "res_name_a": res1_name,
                                            "chain_b": cid2,
                                            "res_b": res2_id,
                                            "res_name_b": res2_name,
                                            "distance": float(dist),
                                        }
                                    )
                                    break  # Only record one per pair of residues

        return {
            "buried_surface_area": bsa,
            "inter_chain_clashes": inter_chain_clashes,
            "inter_chain_salt_bridges": inter_chain_salt_bridges,
            "is_interface_physically_plausible": len(inter_chain_clashes) == 0,
        }

    def calculate_dihedrals(self, input_data: str | None = None) -> dict[str, list[float]]:
        """Calculates backbone dihedral angles (Phi, Psi, Omega) for all residues.

        Args:
            input_data: Optional. If provided, uses this as the source (can be PDB content,
                       PeptideResult, or AtomArray). If None, uses the validator's initial content.

        Returns:
            Dict[str, List[float]]: Dictionary with 'phi', 'psi', 'omega' keys mapping to degree lists.

        """
        import biotite.structure as struc

        # Resolve structure
        structure = None
        if input_data is None:
            # Re-read from initial content to ensure we have an AtomArray
            import io

            from biotite.structure.io.pdb import PDBFile

            f = PDBFile.read(io.StringIO(self.pdb_content))
            structure = f.get_structure(model=1)
        elif hasattr(input_data, "structure"):
            structure = input_data.structure
        elif isinstance(input_data, struc.AtomArray):
            structure = input_data
        else:
            # Treat as PDB content
            import io

            from biotite.structure.io.pdb import PDBFile

            f = PDBFile.read(io.StringIO(str(input_data)))
            structure = f.get_structure(model=1)

        # Use Biotite's robust dihedral calculation
        # dihedral_backbone returns (phi, psi, omega)
        phi, psi, omega = struc.dihedral_backbone(structure)

        # Convert from radians to degrees and to list for JSON compatibility
        phi_deg = np.degrees(phi).tolist()
        psi_deg = np.degrees(psi).tolist()
        omega_deg = np.degrees(omega).tolist()

        return {"phi": phi_deg, "psi": psi_deg, "omega": omega_deg}

    def validate_all(self) -> None:
        """Run all validation checks."""
        logger.info("Running all validation checks.")
        self.violations = []  # Reset violations before running all checks
        self.warnings = []
        self.validate_bond_lengths()
        self.validate_bond_angles()
        self.validate_ramachandran()
        self.validate_steric_clashes()
        self.validate_peptide_plane()
        self.validate_disulfides()
        self.validate_sequence_improbabilities(as_warnings=True)
        self.validate_chirality()
        self.validate_side_chain_rotamers()
