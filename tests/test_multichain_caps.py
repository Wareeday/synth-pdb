"""Terminal caps must belong to and be positioned on each peptide chain."""

import io
import logging
from typing import cast

import biotite.structure.io.pdb as pdb
import numpy as np
import pytest

from synth_pdb import biophysics
from synth_pdb.generator import generate_pdb_content


def test_each_chain_has_its_own_caps_and_bond_geometry() -> None:
    text = cast(str, generate_pdb_content(sequence_str="ACDEFG:KLMNPQ", seed=1, cap_termini=True))
    atoms = pdb.PDBFile.read(io.StringIO(text)).get_structure(model=1)

    for chain_id in ("A", "B"):
        chain = atoms[atoms.chain_id == chain_id]
        residue_ids = list(dict.fromkeys(chain.res_id.tolist()))
        assert residue_ids == list(range(1, 9))
        assert chain[chain.res_id == 1].res_name[0] == "ACE"
        assert chain[chain.res_id == 8].res_name[0] == "NME"

        def distance(left_id: int, left_name: str, right_id: int, right_name: str) -> float:
            left = chain[(chain.res_id == left_id) & (chain.atom_name == left_name)].coord[0]
            right = chain[(chain.res_id == right_id) & (chain.atom_name == right_name)].coord[0]
            return float(np.linalg.norm(left - right))

        assert distance(1, "C", 2, "N") == pytest.approx(1.33, abs=0.02)
        assert distance(7, "C", 8, "N") == pytest.approx(1.33, abs=0.02)
        assert "OXT" not in chain[chain.res_id == 7].atom_name


def test_caps_keep_non_a_chain_identifier() -> None:
    text = cast(str, generate_pdb_content(sequence_str="ACDEFG", seed=1))
    atoms = pdb.PDBFile.read(io.StringIO(text)).get_structure(model=1)
    atoms.chain_id[:] = "Z"
    capped = biophysics.cap_termini(atoms)
    assert set(capped.chain_id) == {"Z"}
    assert capped.res_name[0] == "ACE"
    assert capped.res_name[-1] == "NME"


@pytest.mark.slow
def test_capped_multichain_structure_minimizes(caplog: pytest.LogCaptureFixture) -> None:
    """Minimization must succeed, not fall back to the unminimized structure.

    Before each chain was capped on its own, the NME cap that belonged to chain A
    was written after chain B. OpenMM then found no template for chain A's last
    residue, minimization failed, and generate_pdb_content logged an error and
    returned the unminimized structure, so the output alone did not show it.
    """
    with caplog.at_level(logging.WARNING):
        text = cast(
            str,
            generate_pdb_content(
                sequence_str="ACDEFG:KLMNPQ", seed=1, cap_termini=True, minimize_energy=True
            ),
        )

    failures = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert failures == []

    atoms = pdb.PDBFile.read(io.StringIO(text)).get_structure(model=1)
    for chain_id in ("A", "B"):
        names = atoms[atoms.chain_id == chain_id].res_name
        assert names[0] == "ACE"
        assert names[-1] == "NME"
