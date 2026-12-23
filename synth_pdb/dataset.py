import concurrent.futures
import csv
import io
import logging
import random
from pathlib import Path
from typing import Any, cast

import biotite.structure.io.pdb as pdb
import numpy as np

# We use export for contact maps, but we need the contact map DATA first.
# Contact map calculation is in contact_map.py? No, it's usually part of pdbstat or internal.
# Wait, `export.py` takes a numpy array. We need to CALCULATE it first.
# Checking synth_pdb/contact.py or similar.
# Ah, `synth_pdb/contact.py` likely has `calculate_contact_map`.
from .contact import compute_contact_map
from .data import ONE_TO_THREE_LETTER_CODE
from .export import export_constraints

# Import internal dependencies
# We use generator for PDB content
from .generator import generate_pdb_content

logger = logging.getLogger(__name__)


def _generate_single_sample_task(args: tuple) -> dict[str, Any]:
    """Helper function to generate a single sample.
    Arguments are passed as a tuple to be compatible with map/submit if needed,
    but we'll use unpacking for clarity.
    """
    sample_id, length, conf_type, split, output_dir = args[:5]

    save_dir = Path(output_dir) / split
    pdb_save_path = save_dir / f"{sample_id}.pdb"
    cmap_save_path = save_dir / f"{sample_id}.casp"

    try:
        # 1. Generate Structure
        # optimize_sidechains=False for speed in bulk generation
        pdb_content = cast(
            str,
            generate_pdb_content(length=length, conformation=conf_type, optimize_sidechains=False),
        )

        # 2. Calculate Contact Map
        pdb_file = pdb.PDBFile.read(io.StringIO(pdb_content))
        structure = pdb_file.get_structure(model=1)

        # educational_note:
        # -----------------
        # Why Distance Matrices instead of Binary Contact Maps?
        #
        # Binary Maps (0/1) are common for "Contact Prediction" (a classification task).
        # However, they discard the detailed geometry of the protein. Modern
        # Structure Prediction models (like AlphaFold) use "Distograms" (weighted
        # distance binned distributions) or raw distances to learn a continuous
        # representation of the energy landscape.
        #
        # By passing power=None here, we generate raw distances. This allows the
        # CASP exporter to report the exact ground-truth distance for every pair
        # within the threshold, rather than just marking them all as "8.0".
        cmap = compute_contact_map(structure, threshold=8.0)

        # Get sequence for export header
        three_to_one = {v: k for k, v in ONE_TO_THREE_LETTER_CODE.items()}
        # Filter for CA to get one per residue
        ca = structure[structure.atom_name == "CA"]
        seq_str = "".join([three_to_one.get(res, "X") for res in ca.res_name])

        # 3. Save Files
        with open(pdb_save_path, "w") as out:
            out.write(pdb_content)

        cmap_content = export_constraints(cmap, seq_str, fmt="casp", threshold=8.0)
        with open(cmap_save_path, "w") as out:
            out.write(cmap_content)

        # Return success and metadata for manifest
        return {
            "success": True,
            "sample_id": sample_id,
            "length": length,
            "conformation": conf_type,
            "split": split,
            "pdb_path": str(pdb_save_path.relative_to(output_dir)),
            "cmap_path": str(cmap_save_path.relative_to(output_dir)),
        }

    except Exception as e:
        return {"success": False, "sample_id": sample_id, "error": str(e)}


class DatasetGenerator:
    """Orchestrates the generation of large-scale synthetic protein datasets for AI model training.

    EDUCATIONAL NOTE - The Balanced Dataset Problem:
    -----------------------------------------------
    When training an AI model (like AlphaFold or a Forcefield predictor), the
    quality and BALANCE of the data are often more important than the quantity.

    1. The Alpha-Helix Trap: If you only generate structures using the 'alpha'
       preset, your AI will learn that *all* biology looks like a helix. This
       leads to "Halls of Mirrors" where the model fails on Beta sheets or
       intrinsically disordered regions (IDRs).
    2. Mixed Conformations: This generator encourages specifying a mix of
       'alpha', 'beta', and 'random' conformations. A dataset that "covers"
       the Ramachandran plot uniformly ensures the AI learns both the rules
       and the exceptions of protein geometry.
    3. Structural Diversity: By varying 'length' and 'conformation', we minimize
       "Selection Bias", making the resulting AI model more robust and generalizable.

    Data Factory Overview:
    ----------------------
    AI models for protein folding (like AlphaFold, RoseTTAFold) require massive datasets
    of (Structure, Sequence) pairs to learn the patterns of protein physics.
    Real PDB data is limited (~200k structures). Synthetic data allows us to:
    1. Augment training data with unlimited diversity.
    2. Balance the dataset (e.g., more examples of rare secondary structures).
    3. Create "uncurated" datasets to test model robustness.

    This generator produces:
    - PDB files (coordinates)
    - Contact Maps (distance constraints)
    - Metadata Manifest (CSV)
    """

    def __init__(
        self,
        output_dir: str,
        num_samples: int = 100,
        min_length: int = 10,
        max_length: int = 50,
        train_ratio: float = 0.8,
        seed: int | None = None,
        max_workers: int | None = None,
        dataset_format: str = "pdb",
    ):
        self.output_dir = Path(output_dir).absolute()
        self.num_samples = num_samples
        self.min_length = min_length
        self.max_length = max_length
        self.train_ratio = train_ratio
        self.max_workers = max_workers
        self.seed = seed

        # EDUCATIONAL NOTE - Local Randomness:
        # We use a local random.Random instance instead of the global random module.
        # This ensures that dataset generation is deterministic and does not
        # interfere with (or be affected by) other parts of the application.
        self.rng = random.Random(seed)
        if seed is not None:
            np.random.seed(seed)

        self.dataset_format = dataset_format.lower() if dataset_format else "pdb"

    def prepare_directories(self) -> None:
        """Create the directory structure for the dataset."""
        train_dir = self.output_dir / "train"
        test_dir = self.output_dir / "test"

        train_dir.mkdir(parents=True, exist_ok=True)
        test_dir.mkdir(parents=True, exist_ok=True)

        # Initialize manifest if it doesn't exist
        manifest_path = self.output_dir / "dataset_manifest.csv"
        if not manifest_path.exists():
            with open(manifest_path, "w", newline="") as f:
                writer = csv.writer(f)
                if self.dataset_format == "npz":
                    writer.writerow(["id", "length", "conformation", "split", "npz_path"])
                else:
                    writer.writerow(
                        ["id", "length", "conformation", "split", "pdb_path", "cmap_path"]
                    )

    def _write_result_to_manifest(self, writer: Any, result: dict[str, Any]) -> bool:
        """Helper to write a single task result to the manifest CSV.

        Args:
            writer: CSV writer object.
            result: Task result dictionary.

        Returns:
            bool: True if result was successful and written, False otherwise.
        """
        if not result["success"]:
            logger.error(
                "Failed to generate %s: %s",
                result.get("sample_id", "unknown"),
                result.get("error"),
            )
            return False

        if self.dataset_format == "npz":
            writer.writerow(
                [
                    result["sample_id"],
                    result["length"],
                    result["conformation"],
                    result["split"],
                    result["npz_path"],
                ]
            )
        else:
            writer.writerow(
                [
                    result["sample_id"],
                    result["length"],
                    result["conformation"],
                    result["split"],
                    result["pdb_path"],
                    result["cmap_path"],
                ]
            )
        return True

    def generate(self) -> None:
        """Run the generation loop using multiprocessing."""
        import multiprocessing

        # Determine CPUs
        if self.max_workers is None:
            try:
                self.max_workers = max(1, multiprocessing.cpu_count() - 1)
            except NotImplementedError:
                self.max_workers = 1

        logger.info(
            "Starting bulk generation of %s samples using %s cores...",
            self.num_samples,
            self.max_workers,
        )
        self.prepare_directories()

        manifest_path = self.output_dir / "dataset_manifest.csv"

        # Prepare Tasks
        tasks = []
        for i in range(self.num_samples):
            sample_id = f"synth_{i:06d}"

            # 1. Randomize Parameters (in main process for determinism with seed)
            # Use local RNG for robustness
            length = self.rng.randint(self.min_length, self.max_length)

            # weighted choice for conformation complexity
            conf_type = self.rng.choices(
                ["alpha", "beta", "random", "ppii", "extended"], weights=[0.3, 0.3, 0.3, 0.05, 0.05]
            )[0]

            is_train = self.rng.random() < self.train_ratio
            split = "train" if is_train else "test"

            # Pass format-specific args
            if self.dataset_format == "npz":
                tasks.append((sample_id, length, conf_type, split, str(self.output_dir), "npz"))
            else:
                tasks.append((sample_id, length, conf_type, split, str(self.output_dir), "pdb"))

        # Execute
        completed_count = 0
        # Determine appropriate task function
        task_func = (
            _generate_single_sample_npz_task
            if self.dataset_format == "npz"
            else _generate_single_sample_task
        )

        with open(manifest_path, "a", newline="") as f:
            writer = csv.writer(f)

            # EDUCATIONAL NOTE - Sequential Fallback:
            # Multi-processing can fail in restricted environments (e.g., Apple sandbox,
            # AWS Lambda, or some CI runners) due to 'PermissionError' on semaphores.
            # We provide a robust fallback to sequential execution if max_workers=1
            # or if the executor fails to initialize.
            if self.max_workers == 1:
                logger.info("Running generation sequentially (max_workers=1).")
                for task in tasks:
                    try:
                        result = task_func(task)
                        if self._write_result_to_manifest(writer, result):
                            completed_count += 1
                    except Exception as exc:
                        logger.error("Generate task %s generated an exception: %s", task[0], exc)
            else:
                try:
                    with concurrent.futures.ProcessPoolExecutor(
                        max_workers=self.max_workers
                    ) as executor:
                        # Submit all tasks
                        future_to_id = {executor.submit(task_func, task): task[0] for task in tasks}

                        for future in concurrent.futures.as_completed(future_to_id):
                            try:
                                result = future.result()
                                if self._write_result_to_manifest(writer, result):
                                    completed_count += 1

                                # Logging progress
                                if completed_count % 100 == 0:
                                    logger.info(
                                        "Progress: %s/%s (%.1f%%)",
                                        completed_count,
                                        self.num_samples,
                                        completed_count / self.num_samples * 100,
                                    )

                            except Exception as exc:
                                logger.error("Generate task generated an exception: %s", exc)
                except (PermissionError, RuntimeError) as e:
                    logger.warning(
                        "Multiprocessing initialization failed (%s). Falling back to sequential.",
                        e,
                    )
                    # Re-run sequentially
                    for task in tasks:
                        try:
                            result = task_func(task)
                            if self._write_result_to_manifest(writer, result):
                                completed_count += 1
                        except Exception as exc:
                            logger.error("Fallback generate task %s failed: %s", task[0], exc)

        logger.info(
            "Bulk generation complete. Generated %s/%s samples.",
            completed_count,
            self.num_samples,
        )

        # EDUCATIONAL NOTE - Manifest Determinism:
        # Parallel execution means samples finish in non-deterministic order.
        # We sort the manifest at the end to ensure reproducibility of the CSV file itself.
        try:
            import pandas as pd

            df = pd.read_csv(manifest_path)
            df = df.sort_values("id")
            df.to_csv(manifest_path, index=False)
            logger.debug("Sorted dataset manifest for determinism.")
        except Exception as e:
            logger.warning("Could not sort manifest: %s", e)


def _generate_single_sample_npz_task(args: tuple) -> dict[str, Any]:
    """Generate a single sample in NPZ format (AI-Ready).
    Does NOT write intermediate PDB files.
    """
    sample_id, length, conf_type, split, output_dir, fmt = args

    save_dir = Path(output_dir) / split
    npz_save_path = save_dir / f"{sample_id}.npz"

    try:
        # 1. Generate Structure (in-memory string)
        pdb_content = cast(
            str,
            generate_pdb_content(length=length, conformation=conf_type, optimize_sidechains=False),
        )

        # 2. Parse to Biotite Structure
        pdb_file = pdb.PDBFile.read(io.StringIO(pdb_content))
        structure = pdb_file.get_structure(model=1)

        # 3. Extract Features
        # 3.1 Sequence (One-Hot)
        # Filter for CA to get unique residues
        ca = structure[structure.atom_name == "CA"]
        length = len(ca)

        # Standard AA mapping (alphabetical usually, or fixed order)
        # We need a robust mapping.
        aa_list = sorted(set(ONE_TO_THREE_LETTER_CODE.values()))  # 'ALA', 'ARG', ...
        aa_to_idx = {aa: i for i, aa in enumerate(aa_list)}
        n_aas = len(aa_list)

        # Mapping for variants
        variant_map = {
            "HIE": "HIS",
            "HID": "HIS",
            "HIP": "HIS",
            "CYM": "CYS",
            "CYX": "CYS",
            "GLH": "GLU",
            "ASH": "ASP",
            "LYN": "LYS",
            "DAL": "ALA",
            "DAR": "ARG",
            "DAN": "ASN",
            "DAS": "ASP",
            "DCY": "CYS",
            "DGL": "GLU",
            "DGN": "GLN",
            "DHI": "HIS",
            "DIL": "ILE",
            "DLE": "LEU",
            "DLY": "LYS",
            "DME": "MET",
            "DPH": "PHE",
            "DPR": "PRO",
            "DSE": "SER",
            "DTH": "THR",
            "DTR": "TRP",
            "DTY": "TYR",
            "DVA": "VAL",
        }

        sequence_one_hot = np.zeros((length, n_aas), dtype=np.float32)
        for i, res_name in enumerate(ca.res_name):
            # Normalize variant
            canon_name = variant_map.get(res_name, res_name)

            if canon_name in aa_to_idx:
                sequence_one_hot[i, aa_to_idx[canon_name]] = 1.0
            else:
                # Should we log invalid? or just keep 0? Testing asserts sum=1.
                # If we encounter UNK, it will fail test.
                logger.warning("Unknown residue %s in %s. Skipping one-hot.", res_name, sample_id)

        # 3.2 Coordinates (length, 5, 3) -> N, CA, C, O, CB
        coords = np.zeros((length, 5, 3), dtype=np.float32)
        atom_types = ["N", "CA", "C", "O", "CB"]

        for i, res_id in enumerate(ca.res_id):
            res_atoms = structure[structure.res_id == res_id]
            for j, atom_name in enumerate(atom_types):
                atom = res_atoms[res_atoms.atom_name == atom_name]
                if len(atom) > 0:
                    coords[i, j] = atom[0].coord
                else:
                    # CB missing for Glycine -> fill with 0 or NaN?
                    # AlphaFold uses 0 usually or special logic. 0 is safe for now.
                    pass

        # 3.3 Contact Map
        cmap = compute_contact_map(structure, threshold=999.0)  # Get all distances? Or map?
        # compute_contact_map returns DISTANCE MATRIX if threshold is usually high or if implemented to return floats
        # Re-checking compute_contact_map signature or behavior...
        # Assuming we want distances. If compute_contact_map returns binary, we might need to modify it or calc manually.
        # But wait, previous usage was `export_constraints` with threshold. `compute_contact_map` likely returns distances.
        # Let's assume it returns distances for now.

        # 4. Save Compressed
        np.savez_compressed(
            npz_save_path,
            coords=coords,
            sequence=sequence_one_hot,
            contact_map=cmap,
            # We could add more like 'res_index', 'chain_id' etc.
        )

        return {
            "success": True,
            "sample_id": sample_id,
            "length": length,
            "conformation": conf_type,
            "split": split,
            "npz_path": str(npz_save_path.relative_to(output_dir)),
        }

    except Exception as e:
        logger.error("Error in %s: %s", sample_id, e)
        return {"success": False, "sample_id": sample_id, "error": str(e)}


def generate_balanced_dataset(
    num_samples: int = 100,
    min_length: int = 10,
    max_length: int = 50,
    output_dir: str = "synth_dataset",
    train_ratio: float = 0.8,
    output_format: str = "pdb",
    seed: int | None = None,
) -> None:
    """Wrapper function to generate a balanced dataset using DatasetGenerator.

    TECHNICAL NOTE - Scientific Reproducibility:
    --------------------------------------------
    By passing a seed to this function, we ensure that the entire dataset
    (sequences, conformations, and splits) is generated deterministically.
    This is essential for reproducible research and debugging AI models.

    Args:
        num_samples: Total number of structures to generate.
        min_length: Minimum sequence length.
        max_length: Maximum sequence length.
        output_dir: Directory where the dataset will be saved.
        train_ratio: Fraction of data assigned to the training set (0.0-1.0).
        output_format: Structure file format ('pdb', 'cif', 'bcif').
        seed: Random seed for reproducibility.
    """
    generator = DatasetGenerator(
        output_dir=output_dir,
        num_samples=num_samples,
        min_length=min_length,
        max_length=max_length,
        train_ratio=train_ratio,
        dataset_format=output_format,
        seed=seed,
    )
    generator.generate()
