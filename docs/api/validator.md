# validator Module

The `validator` module provides comprehensive geometric and biophysical validation for protein structures.

## Overview

The `validator` module implements standard checks to ensure generated structures adhere to physical and biological principles. It is often used to "pre-screen" structures before expensive physics-based refinement.

## Main Classes

::: synth_pdb.validator.PDBValidator
    options:
      show_root_heading: true
      show_source: true
      members:
        - __init__
        - validate_all
        - validate_models
        - validate_bond_lengths
        - validate_bond_angles
        - validate_ramachandran
        - validate_steric_clashes
        - validate_peptide_plane
        - validate_disulfides
        - validate_sequence_improbabilities
        - validate_side_chain_rotamers
        - validate_chirality

## Validation Checks

### Bond Geometry

Standard bond lengths (N-CA, CA-C, C-N, C-O) are checked against equilibrium values. Backbone bond angles (N-CA-C, CA-C-O, C-N-CA) are compared with Engh & Huber (1991) means for the residue type (general, glycine, proline) and flagged beyond 4 standard deviations, MolProbity's cutoff.

### Ramachandran Analysis

Dihedral angles ($\phi, \psi$) are scored on MolProbity's **Top8000** percentile contours (Williams et al. 2018), the same reference data MolProbity uses:
- **Favored**: at least 2% of the reference data is less common.
- **Allowed**: down to 0.05% (general residues) or 0.1% (other categories).
- **Outlier**: rarer than that.

Separate contours are used for **glycine**, **trans-proline**, **cis-proline**, **pre-proline**, **isoleucine/valine** and **general** residues. `get_ramachandran_statistics()` reports the favored, allowed and outlier percentages; MolProbity's goal for high-quality structures is at least 98% favored.

### Steric Clashes

Detects overlapping atoms that are too close in space.
- **Minimum Distance**: Atoms must be ≥ 0.5 Å apart.
- **CA-CA Spacing**: C-alpha atoms of non-consecutive residues must be ≥ 3.0 Å apart.
- **Close contacts**: closer pairs that real structures avoid (heavy atoms under 2.2 Å, pairs with a hydrogen under 1.3 Å) are reported as warnings, or as violations with `strict_clashes=True`. See [What the clash check catches](../science/scope-and-limitations.md#what-the-clash-check-catches).
- Van der Waals overlaps are only logged at debug level.

### Side-Chain Rotamers

Side-chain χ angles are scored on MolProbity's **Top8000** rotamer contours (Hintze et al. 2016): an outlier is a conformation that 0.3% or fewer of side chains of that residue type adopt, and favored is 2% or more. Symmetric groups (the Phe/Tyr ring, Asp and Glu carboxylates) are folded onto themselves as in MolProbity. `get_rotamer_quality_report()` reports the favored and outlier percentages.

The reference data come from the Richardson Lab (Duke University) under CC BY 4.0; see `synth_pdb/reference_data/README.md` for the source and citations.

## Usage Examples

### Basic Validation

```python
from synth_pdb.validator import PDBValidator

# Load PDB content
with open("peptide.pdb") as f:
    pdb_content = f.read()

# Run validator
validator = PDBValidator(pdb_content)
validator.validate_all()

# Get violations
violations = validator.get_violations()
for v in violations:
    print(v)
```

### Multi-model files (NMR ensembles)

The validator checks one model at a time: by default the first model of a multi-model file, or another with `model=` (counted by position, from 1). Only the first alternate location of each atom is read. To check every model of an ensemble:

```python
results = PDBValidator.validate_models(open("ensemble.pdb").read())
for model, violations in results.items():
    print(model, len(violations))
```

## Educational Notes

### Physics of the Ramachandran Plot

The Ramachandran plot is the "map of allowed protein shapes". It is primarily based on **hard-sphere sterics**:

1. **The Clash**: For most $\phi/\psi$ angles, the carbonyl oxygen of residue $i$ clashes with the amide hydrogen of residue $i+1$, or the side-chain $C_\beta$ atom clashes with the backbone.
2. **The Exceptions**:
    - **Glycine**: Has no $C_\beta$ atom, allowing it to access regions that are "illegal" for other amino acids. It serves as a flexible hinge.
    - **Proline**: Its cyclic side-chain locks its $\phi$ angle to $\sim -65^\circ$, acting as a structural stiffener.

### Side-Chain Packing (Rotamers)

Side chains are not free to rotate continuously. They snap into specific discrete conformations called **Rotamers** (Rotational Isomers) to minimize steric repulsion. These are typically staggered conformations ($gauche^+$, $gauche^-$, $trans$).

## References

- **Ramachandran Plot**: Ramachandran, G. N., Ramakrishnan, C., & Sasisekharan, V. (1963). "Stereochemistry of polypeptide chain configurations." *Journal of Molecular Biology*. [DOI: 10.1016/S0022-2836(63)80023-6](https://doi.org/10.1016/S0022-2836(63)80023-6)
- **MolProbity (Top8000)**: Williams, C. J., et al. (2018). "MolProbity: More and better reference data for improved all-atom structure validation." *Protein Science*. [DOI: 10.1002/pro.3330](https://doi.org/10.1002/pro.3330)
- **Rotamer Library**: Dunbrack, R. L., & Cohen, F. E. (1997). "Bayesian statistical analysis of protein side-chain rotamer preferences." *Protein Science*. [DOI: 10.1002/pro.5560060802](https://doi.org/10.1002/pro.5560060802)
- **Calpha Geometry**: Lovell, S. C., et al. (2003). "Structure validation by Calpha geometry: phi,psi and Cbeta deviation." *Proteins*. [DOI: 10.1002/prot.10286](https://doi.org/10.1002/prot.10286)

## See Also

- [physics Module](physics.md) - Physics-based refinement
- [biophysics Module](biophysics.md) - Chemical property refinement
- [Scientific Background: Ramachandran Plots](../science/ramachandran.md)
- [Scientific Background: Rotamer Libraries](../science/rotamers.md)
