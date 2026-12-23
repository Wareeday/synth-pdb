# Running Tests & Project Structure

How to run the test suite and where each module lives.

!!! info "Moved from the README"
    This material previously lived in the repository README, which is now a
    short landing page. The content is unchanged apart from link updates.

## Development

### Running Tests

```bash
# All tests
pytest -v

# With coverage
pytest --cov=synth_pdb --cov-report=term-missing

# Specific test file
pytest tests/test_generator.py -v
```

The suite has roughly 1,500 tests covering generation, validation, the CLI and edge cases.
See the Codecov badge on the repository page for current coverage.



### Project Structure

```
synth-pdb/
├── synth_pdb/
│   ├── __init__.py
│   ├── main.py              # CLI entry point
│   ├── generator.py         # PDB structure generation (NeRF, rotamers, PTMs, D-AAs)
│   ├── validator.py         # Validation checks & get_quality_report()
│   ├── physics.py           # OpenMM energy minimization, MD, simulate_trajectory()
│   ├── data.py              # Constants, rotamer library, Ramachandran preferences
│   ├── nmr.py               # RPF scores, NOE compatibility shims (delegates to synth-nmr)
│   ├── rdc.py               # Residual Dipolar Coupling (Saupe-matrix formalism)
│   ├── msa.py               # MCMC Potts-model MSA co-evolution generator
│   ├── plm.py               # ESM-2 protein language model embeddings
│   ├── orientogram.py       # 6D rotation-invariant inter-residue orientation
│   ├── batch_generator.py   # Vectorized BatchedGenerator for AI training
│   ├── decoys.py            # Hard-decoy generation (threading, drift, shuffle)
│   ├── dataset.py           # Bulk dataset generation (NPZ / PDB format)
│   ├── chemical_shifts.py   # SPARTA-lite + ring-current shift prediction
│   ├── biophysics.py        # Biophysical utility functions
│   ├── viewer.py            # 3Dmol.js browser-based visualizer
│   ├── geometry/            # Geometry subpackage (v1.27+)
│   │   ├── superposition.py # Kabsch algorithm, apply_transformation, find_medoid
│   │   ├── rmsd.py          # RMSD, pairwise RMSD, symmetry-aware variants
│   │   ├── dihedral.py      # Dihedral angle calculations
│   │   ├── nerf.py          # NeRF backbone construction kernels
│   │   ├── sidechain.py     # Side-chain geometry helpers
│   │   └── vectorized.py    # NumPy-vectorized / Numba-JIT geometry kernels
│   ├── ensemble/            # NMR ensemble analysis subpackage (v1.34.1+)
│   │   ├── daop.py          # DAOPCalculator (Hyberts 1992 dihedral order parameters)
│   │   └── statistics.py    # EnsembleStatistics, QualityAssessment dataclasses
│   └── quality/             # Structure quality scoring (v1.18+)
│       ├── gnn/             # Graph Neural Network quality scorer
│       ├── classifier.py    # Random Forest / GNN quality filter interface
│       └── features.py      # Feature extraction for quality models
├── tests/
│   ├── test_generator.py
│   ├── test_validator.py
│   ├── test_scientific_validation.py
│   ├── test_coupling.py
│   ├── unit/                # Unit tests for geometry, ensemble, quality modules
│   └── ... (many more)
├── examples/
│   ├── interactive_tutorials/
│   ├── ml_integration/
│   └── ml_loading/          # JAX / PyTorch / MLX zero-copy handover
├── docs/
├── incubator/
├── pyproject.toml
└── README.md
```
