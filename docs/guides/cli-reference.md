# Command-Line Reference

This guide summarizes the most-used `synth-pdb` options by task. The
[Complete Option Reference](#complete-option-reference) at the end lists **every**
flag, generated directly from the CLI parser (`synth-pdb --help` shows the same
information). Run `synth-pdb --version` to see which release you have installed.

## Basic Usage

The simplest way to use `synth-pdb` is to specify a sequence length:

```bash
synth-pdb --length 20 --output my_protein.pdb
```

Or provide a specific amino acid sequence:

```bash
synth-pdb --sequence "ALA-GLY-SER-THR-VAL" --output test.pdb
```

## Core Options

| Option | Description | Default |
| :--- | :--- | :--- |
| `--length` | Length of the amino acid sequence (number of residues). | 10 |
| `--sequence` | Specify an amino acid sequence (e.g., 'AGV' or 'ALA-GLY-VAL'). | (Random) |
| `--output` | Output filename. | (Generated) |
| `--format` | Output file format: `pdb`, `cif`, `bcif`. | `pdb` |
| `--conformation` | Secondary structure conformation: `alpha`, `beta`, `ppii`, `extended`, `random`. | `alpha` |
| `--structure` | Per-region conformation specification (e.g., '1-10:alpha,11-14:typeII,15-20:beta'). | - |
| `--seed` | Random seed for reproducible generation. | - |

## Validation & Refinement

| Option | Description |
| :--- | :--- |
| `--validate` | Run validation checks (bond lengths, angles, Ramachandran, clashes, rotamers). Sequence-composition heuristics are reported as notes, not violations. |
| `--guarantee-valid` | Repeatedly generate until a structure with no violations is produced. |
| `--max-attempts` | Maximum number of attempts for `--guarantee-valid`. |
| `--best-of-N` | Generate N structures and select the one with the fewest violations. |
| `--refine-clashes` | Number of iterations to minimally adjust clashing atoms. |
| `--optimize` | Run Monte Carlo side-chain optimization. |
| `--minimize` | Run physics-based energy minimization using OpenMM. Requires `pip install "synth-pdb[physics]"`; exits with an error if OpenMM is missing. |

## Scientific Features

### NMR Observables
| Option | Description |
| :--- | :--- |
| `--gen-shifts` | Generate synthetic Chemical Shift data (H, N, CA, CB, C). |
| `--shift-predictor` | Predictor to use: `shiftx2` (default) or `empirical`. |
| `--gen-relax` | Generate synthetic NMR relaxation data (R1, R2, NOE). |
| `--output-rdcs` | Generate backbone N-H Residual Dipolar Coupling (RDC) data. |
| `--gen-couplings` | Generate synthetic 3J(HN-HA) scalar couplings. |
| `--gen-nef` | Generate synthetic NMR data (NOE restraints) in NEF format. |

### MSA & Evolution
| Option | Description |
| :--- | :--- |
| `--gen-msa` | Generate synthetic Multiple Sequence Alignment (MSA) via simulated evolution. |
| `--msa-depth` | Number of sequences to generate for MSA (default: 100). |
| `--evolution-temp` | Thermal Noise of MSA MCMC evolution (default: 1.5). |

### Physics & Chemistry
| Option | Description |
| :--- | :--- |
| `--forcefield` | Forcefield for minimization (default: `amber14-all.xml`). |
| `--solvent` | Solvent model: `obc2`, `obc1`, `gbn`, `gbn2`, `hct`, `explicit`. |
| `--cap-termini` | Add N-terminal Acetyl (ACE) and C-terminal N-methylamide (NME) caps. |
| `--ph` | pH for determining protonation states (default: 7.4). |

## Advanced Modes (`--mode`)

`synth-pdb` supports several specialized operation modes:

-   `generate`: (Default) Generate a single structure.
-   `decoys`: Generate an ensemble of structures (decoys).
-   `cryo-em`: Generate 3D density maps (MRC format) from structures or ensembles. Requires `pip install "synth-pdb[cryo-em]"`.
-   `saxs`: Simulate Small-Angle X-ray Scattering (SAXS) profiles. Requires `pip install "synth-pdb[saxs]"`.
-   `docking`: Prepare structures for docking (PQR format, charge assignment).
-   `pymol`: Generate PyMOL scripts for visualization.
-   `dataset`: Bulk generation for machine learning datasets.
-   `ai`: Structure interpolation and clustering.

### Cryo-EM Mode Options

| Option | Description | Default |
| :--- | :--- | :--- |
| `--resolution` | Target resolution in Angstroms (Å). | 3.0 |
| `--n-decoys` | Number of ensemble members averaged into the map. | 10 |
| `--mrc-output` | Filename for the output density map (voxel size is fixed at 1.0 Å). | `synthetic_density.mrc` |

### SAXS Mode Options

| Option | Description | Default |
| :--- | :--- | :--- |
| `--q-max` | Maximum scattering vector $q$ (Å⁻¹). | 0.5 |
| `--saxs-output` | Filename for the output `.dat` file. | `synthetic_saxs.dat` |
| `--plot-type` | SAXS plot type: `standard`, `kratky`, `guinier`, `all`. | `standard` |

### AI Mode Options

| Option | Description | Default |
| :--- | :--- | :--- |
| `--ai-op` | AI operation: `interpolate` or `cluster`. | - |
| `--start-pdb` | Start PDB file for `interpolate`. | - |
| `--end-pdb` | End PDB file for `interpolate`. | - |
| `--steps` | Number of steps for `interpolate`. | 10 |
| `--input-pattern` | Glob pattern for input PDB files for `cluster` (e.g., 'decoys/*.pdb'). | - |
| `--n-clusters` | Number of clusters to form for `cluster`. | 5 |

## AI Training & Benchmarking

`synth-pdb` includes a suite of repository scripts (not installed with the package)
for training and validating GNN-based quality filters. Their options belong to
the scripts, not to the `synth-pdb` command.

### GNN Training (`scripts/train_gnn_quality_filter.py`)

| Option | Description |
| :--- | :--- |
| `--output` | Path to save the trained `.pt` model. |
| `--n-samples` | Number of synthetic structures to generate for training. |
| `--epochs` | Number of training iterations. |
| `--diverse-good` | **Recommended.** Samples Alpha, Beta, and PPII for the "Good" category. |
| `--residue-loss-weight` | Weight (λ) for the auxiliary pLDDT regression task. |

### GNN Benchmarking

-   `scripts/compare_gnn_diversity.py`: Compares model accuracy across different secondary structure motifs (Alpha vs Beta vs PPII).
-   `scripts/stress_test_gnn.py`: Adversarial testing to find the "Breaking Point" (Critical Drift) of a model's physical understanding.

## Visualization

Use the `--visualize` flag to open the generated structure in a browser-based 3D viewer (powered by 3Dmol.js).

```bash
synth-pdb --sequence "MEELQK" --visualize
```

## Complete Option Reference

<!-- BEGIN GENERATED CLI OPTIONS (scripts/generate_cli_reference.py) -->

| Option | Description | Default |
| :--- | :--- | :--- |
| `-h`, `--help` | show this help message and exit | - |
| `--version` | Show the installed synth-pdb version and exit. | - |
| `--length` | Length of the amino acid sequence (number of residues). Default: 10 (or inferred from --structure if provided). | - |
| `--output` | Optional: Output filename. If not provided, a default name will be generated. | - |
| `--format` | Output file format (pdb, cif, bcif). Default: pdb. Choices: `pdb`, `cif`, `bcif`. | `pdb` |
| `--log-level` | Set the logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL). Choices: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`. | `INFO` |
| `--prompt` | Natural language prompt to generate structures using an LLM. | - |
| `--llm-backend` | Backend to use for --prompt. 'local' downloads and runs a model locally. 'openai' requires OPENAI_API_KEY. Choices: `local`, `openai`. | `local` |
| `--sequence` | Specify an amino acid sequence (e.g., 'AGV' or 'ALA-GLY-VAL'). Use ':' to separate multiple chains (e.g., 'ALA-GLY:SER-VAL'). Overrides random generation. | - |
| `--plausible-frequencies` | Use biologically plausible amino acid frequencies for random sequence generation (ignored if --sequence is provided). | - |
| `--validate` | Run validation checks (bond lengths and angles, Ramachandran, steric clashes, chirality, side-chain rotamers) on the generated PDB. Sequence-composition heuristics and close contacts are reported as notes and do not count as violations. | - |
| `--strict-clashes` | Count close contacts (heavy atoms under 2.2 A apart, pairs with a hydrogen under 1.3 A) as violations instead of notes. Experimental structures pass this; most unminimized generated structures do not, so combine with --minimize when using --guarantee-valid. | - |
| `--guarantee-valid` | If set, repeatedly generate PDB files until a valid one (no violations) is produced. Implies --validate. Will stop after --max-attempts if no valid PDB is found. | - |
| `--max-attempts` | Maximum number of regeneration attempts when --guarantee-valid is set. | `100` |
| `--best-of-N` | Generate N PDBs, validate each, and select the one with the fewest violations. Implies --validate. Overrides --guarantee-valid. | `1` |
| `--refine-clashes` | Number of iterations to refine generated PDB by minimally adjusting clashing atoms. Implies --validate. Applied after --guarantee-valid or --best-of-N selection. | `0` |
| `--conformation` | Secondary structure conformation to generate. Options: alpha (default, alpha helix), beta (beta sheet), ppii (polyproline II), polyproline (alias for ppii), extended (stretched), random (random sampling). Choices: `alpha`, `beta`, `ppii`, `polyproline`, `extended`, `random`. | `alpha` |
| `--metal-ions` | Mechanism for handling metal cofactors (e.g. Zinc). 'auto' (default) scans for binding motifs and inserts ions. 'none' disables this. Choices: `auto`, `none`. | `auto` |
| `--structure` | Per-region conformation specification. Format: 'start-end:conformation,...'. Supports secondary structures (alpha, beta) and Turn types (typeI, typeII, typeVIII). Example: '1-10:alpha,11-14:typeII,15-20:beta'. | - |
| `--restraints` | Optional: Path to an NMR NOE restraint file (.nef or .restraints) for RPF validation. | - |
| `--bmrb-id` | Optional: BMRB ID to fetch experimental NOE restraints for validation. | - |
| `--rdc-restraints` | Optional: Path to an NMR RDC restraint file for Q-factor validation. | - |
| `--shift-restraints` | Optional: Path to a chemical shift restraint file for validation. | - |
| `--scorecard` | Generate a comprehensive Integrated Scientific Defense Scorecard (Physics + ML + NMR + Interface). | - |
| `--visualize` | Open generated structure in browser-based 3D viewer (uses 3Dmol.js). Interactive visualization with rotation, zoom, and style controls. | - |
| `--optimize` | Run Monte Carlo side-chain optimization to minimize steric clashes (Advanced). | - |
| `--minimize` | Run physics-based energy minimization using OpenMM (Phase 2). Requires 'openmm' installed. | - |
| `--cyclic` | Generate a head-to-tail cyclic peptide. Implies --minimize and disables --cap-termini. | - |
| `--disulfides` | Name the cysteine pairs to bond during minimization, as comma-separated residue pairs, for example 6-20,14-31,33-42. Named pairs are bonded whatever their starting distance. Implies --minimize. Without this option, pairs are detected automatically by sulfur proximity. | - |
| `--forcefield` | Forcefield to use for minimization (default: amber14-all.xml). | `amber14-all.xml` |
| `--platform` | Explicit OpenMM platform for hardware acceleration (default: auto-detect). Choices: `CUDA`, `Metal`, `OpenCL`, `CPU`, `Reference`. | - |
| `--precision` | Numerical precision for GPU platforms (default: mixed for CUDA/OpenCL). Choices: `single`, `mixed`, `double`. | - |
| `--solvent` | Solvent model for energy minimization and MD. Choices: `obc2`, `obc1`, `gbn`, `gbn2`, `hct`, `explicit`. | `obc2` |
| `--solvent-padding` | Padding distance (nm) for the explicit water box (default: 1.0). | `1.0` |
| `--keep-solvent` | Retain explicit water (HOH) molecules in the final PDB. Default is to strip them. | - |
| `--resolution` | Target resolution (Angstroms) for Cryo-EM density maps (for --mode cryo-em). Default 3.0A. | `3.0` |
| `--mrc-output` | Optional: Output MRC/CCP4 filename for Cryo-EM maps. | - |
| `--q-max` | Maximum scattering vector q (A^-1) for SAXS profiles (for --mode saxs). Default 0.5. | `0.5` |
| `--saxs-output` | Optional: Output .dat filename for synthetic SAXS profiles. | - |
| `--plot-type` | Type of SAXS plot to generate with --visualize. Options: 'standard', 'kratky', 'guinier', 'all'. Choices: `standard`, `kratky`, `guinier`, `all`. | `standard` |
| `--mode` | Operation mode: 'generate' (default) single structure, 'decoys' ensemble, 'docking' preparation (PQR), 'pymol' visualization script, 'dataset' bulk generation, 'ai' structure interpolation/clustering, 'cryo-em' density map generation, 'saxs' scattering curve simulation. Choices: `generate`, `decoys`, `docking`, `pymol`, `dataset`, `ai`, `cryo-em`, `saxs`. | `generate` |
| `--n-decoys` | Number of decoys to generate (for --mode decoys). | `10` |
| `--rmsd-range` | Target RMSD range in Angstroms 'min-max' (for --mode decoys). | `0.0-999.0` |
| `--hard` | Enable 'hard decoy' mode (threading, shuffling, drift) for AI support. | - |
| `--template-sequence` | Sequence to use for backbone folding when threading (for --mode decoys). | - |
| `--shuffle-sequence` | Shuffle residue labels in the final decoy (for --mode decoys). | - |
| `--drift` | Maximum torsion angle drift in degrees to apply for conformational noise. | `0.0` |
| `--input-pdb` | Input PDB file path (required for --mode docking and --mode pymol). | - |
| `--input-nef` | Input NEF file path (required for --mode pymol). | - |
| `--output-pml` | Output PyMOL script path (for --mode pymol). | - |
| `--gen-nef` | Generate synthetic NMR data (NOE restraints) in NEF format. | - |
| `--noe-cutoff` | Distance cutoff (Angstroms) for synthetic NOEs (default 5.0). | `5.0` |
| `--nef-output` | Optional: Output NEF filename. | - |
| `--gen-pymol` | Generate a PyMOL script (.pml) to visualize the synthetic NEF restraints on the structure. | - |
| `--gen-relax` | Generate synthetic NMR relaxation data (R1, R2, NOE) in NEF format. | - |
| `--field` | Proton Larmor frequency in MHz for relaxation calculation (default 600.0). | `600.0` |
| `--tumbling-time` | Global rotational correlation time (tau_m) in nanoseconds (default 10.0). | `10.0` |
| `--gen-shifts` | Generate synthetic Chemical Shift data (H, N, CA, CB, C) based on secondary structure. | - |
| `--shift-output` | Optional: Output NEF filename for chemical shifts. | - |
| `--shift-predictor` | Chemical shift predictor to use with --gen-shifts. EDUCATIONAL NOTE - Predictor Selection: 'shiftx2' (default): prefers the SHIFTX2 external binary (Han et al., 2011, J Biomol NMR 50:43), falls back automatically to the empirical method if the SHIFTX2 binary is not installed. 'empirical': uses the SPARTA+-style empirical table method directly (Shen & Bax, 2010, J Biomol NMR 48:13), always available with no external dependencies. Use 'empirical' for reproducible CI/CD pipelines. Choices: `shiftx2`, `empirical`. | `shiftx2` |
| `--gen-couplings` | Generate synthetic 3J(HN-HA) scalar couplings based on phi angles. | - |
| `--coupling-output` | Optional: Output CSV filename for J-couplings. | - |
| `--output-rdcs` | Generate synthetic backbone N-H Residual Dipolar Coupling (RDC) data and export to a CSV file (columns: res_id, residue, RDC_NH_Hz). The structure must contain amide H atoms - use --minimize to add protons via OpenMM. Alignment tensor defaults: Da=10 Hz, R=0.1. Based on: Tjandra & Bax (1997), Science 278:1111. | - |
| `--rdc-da` | Axial component of the alignment tensor Da in Hz (default: 10.0). Da controls the overall magnitude of the RDC values. Typical experimental range: 5-25 Hz for dilute liquid crystal or phage-based alignment media (Tjandra & Bax, 1997; Hansen et al., 2000, J Biomol NMR 14:85). | `10.0` |
| `--rdc-r` | Rhombicity R of the alignment tensor, 0 <= R <= 2/3 (default: 0.1). R=0 = axially symmetric tensor (simplest case; measurement in rod-like media). R=2/3 = maximum rhombicity. Increasing R breaks the degeneracy between bond vectors related by rotation about the tensor Z-axis, providing additional orientational information. Reference: Clore et al. (1998), J Magn Reson, 133, 216-221. | `0.1` |
| `--gen-cd` | Generate synthetic Circular Dichroism (CD) spectrum based on secondary structure. | - |
| `--export-constraints` | Export contact map constraints for modeling (e.g. AlphaFold, CASP). Specify output filename. | - |
| `--constraint-format` | Format for constraint export (default: casp). casp=RR format. Choices: `casp`, `csv`. | `casp` |
| `--constraint-cutoff` | Distance cutoff (Angstroms) for binary contacts (default: 8.0). | `8.0` |
| `--export-torsion` | Export backbone torsion angles (Phi, Psi, Omega) to a file. Specify output filename. | - |
| `--torsion-format` | Format for torsion angle export (default: csv). Choices: `csv`, `json`. | `csv` |
| `--gen-msa` | Generate synthetic Multiple Sequence Alignment (MSA) via simulated evolution. | - |
| `--msa-depth` | Number of sequences to generate for MSA (default: 100). | `100` |
| `--evolution-temp` | Thermal Noise of MSA MCMC evolution (default: 1.5). Higher means more sequence divergence. | `1.5` |
| `--export-distogram` | Export NxN Distance Matrix (Distogram) to a file. Specify output filename. | - |
| `--distogram-format` | Format for distogram export (default: json). Choices: `json`, `csv`, `npz`. | `json` |
| `--cap-termini` | Add N-terminal Acetyl (ACE) and C-terminal N-methylamide (NME) caps. | - |
| `--ph` | pH for determining protonation states (default: 7.4). Affects Histidine (HIS/HIP/HIE). | `7.4` |
| `--cis-proline-frequency` | Probability (0.0-1.0) of Proline adopting the Cis conformation (default: 0.05). | `0.05` |
| `--phosphorylation-rate` | Probability (0.0-1.0) of Ser/Thr/Tyr phosphorylation (default: 0.0). | `0.0` |
| `--equilibrate` | Run Molecular Dynamics equilibration (at 300K) after minimization. Requires OpenMM. | - |
| `--num-samples` | Number of samples to generate for the dataset (for --mode dataset). Default: 100. | `100` |
| `--min-length` | Minimum sequence length for dataset samples (for --mode dataset). Default: 10. | `10` |
| `--max-length` | Maximum sequence length for dataset samples (for --mode dataset). Default: 50. | `50` |
| `--train-ratio` | Ratio of samples to split into training set (for --mode dataset). Default: 0.8. | `0.8` |
| `--md-steps` | Number of MD steps for equilibration (default: 1000 approx 2ps). | `1000` |
| `--dataset-format` | Output format for dataset generation (default: pdb). 'npz' produces compressed arrays. Choices: `pdb`, `npz`. | `pdb` |
| `--quality-filter`, `--include-ml` | Enable Random Forest-based structure quality filtering. Rejects structures that score below the cutoff on geometric quality metrics (Ramachandran, clashes, bond lengths). | - |
| `--quality-score-cutoff` | Minimum confidence score (0.0-1.0) for structure quality filter (default: 0.5). | `0.5` |
| `--ai-op` | Operation to perform in 'ai' mode. Choices: `interpolate`, `cluster`. | - |
| `--start-pdb` | Start PDB file for interpolation. | - |
| `--end-pdb` | End PDB file for interpolation. | - |
| `--input-pattern` | Glob pattern for input PDB files (e.g., 'decoys/*.pdb') for clustering. | - |
| `--n-clusters` | Number of clusters to form in 'ai' clustering mode (default: 5). | `5` |
| `--steps` | Number of steps for interpolation (default: 10). | `10` |
| `--seed` | Random seed for reproducible structure generation. If set, the same command will produce the exact same PDB file with the same synth-pdb version, including --minimize/--equilibrate, which then run single-threaded on the CPU (slower; pass --platform to trade reproducibility for speed). | - |

<!-- END GENERATED CLI OPTIONS -->
