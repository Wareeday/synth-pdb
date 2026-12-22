"""Named disulfide pairs: --disulfides and the disulfides API parameter.

Naming the pairs makes the result independent of the starting coil, where
automatic detection only bonds cysteines whose sulfurs start within the
capture radius. Automatic detection stays the default when no pairs are
named.

Only the seeded minimization tests at the bottom are slow. The parsing,
validation and record-writing tests above them are fast and run in the
quick tier.
"""

import argparse
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from synth_pdb import generator as generator_module
from synth_pdb import physics as physics_module
from synth_pdb.data import SSBOND_BONDED_MAX, SSBOND_MIN_SEPARATION
from synth_pdb.generator import (
    _assemble_output,
    _formed_named_disulfides,
    _require_named_disulfides_formed,
    _translate_disulfide_pairs,
    _validate_disulfide_pairs,
    generate_pdb_content,
)
from synth_pdb.main import _parse_disulfides, build_parser
from synth_pdb.physics import EnergyMinimizer, InvalidDisulfideError

EGF = "NSDSECPLSHDGYCLHDGVCMYIEALDKYACNCVVGYIGERCQYRDLKWWELR"
EGF_PAIRS = [(6, 20), (14, 31), (33, 42)]


def _ssbond_pairs(pdb_text: str) -> list[tuple[int, int]]:
    pairs = []
    for line in pdb_text.splitlines():
        if line.startswith("SSBOND"):
            fields = line.split()
            pairs.append((int(fields[4]), int(fields[7])))
    return pairs


def _sg_positions(pdb_text: str) -> dict[int, np.ndarray]:
    positions = {}
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM", "HETATM")) and line[12:16].strip() == "SG":
            res_id = int(line[22:26])
            positions[res_id] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
    return positions


class TestParseDisulfides:
    def test_parses_comma_separated_pairs(self):
        assert _parse_disulfides("6-20,14-31,33-42") == EGF_PAIRS

    def test_tolerates_spaces(self):
        assert _parse_disulfides("6-20, 14-31") == [(6, 20), (14, 31)]

    @pytest.mark.parametrize("value", ["6", "6-", "-20", "6-20-31", "a-b", "6.5-20", ""])
    def test_rejects_malformed_pairs(self, value):
        with pytest.raises(argparse.ArgumentTypeError, match="disulfide"):
            _parse_disulfides(value)

    def test_cli_flag_defaults_to_automatic(self):
        args = build_parser().parse_args(["--sequence", EGF])
        assert args.disulfides is None

    def test_cli_flag_combines_with_cyclic(self):
        args = build_parser().parse_args(
            ["--sequence", EGF, "--cyclic", "--disulfides", "6-20,14-31,33-42"]
        )
        assert args.cyclic
        assert args.disulfides == EGF_PAIRS

    def test_cli_flag_parses_pairs(self):
        args = build_parser().parse_args(["--sequence", EGF, "--disulfides", "6-20,14-31,33-42"])
        assert args.disulfides == EGF_PAIRS


class TestInvalidPairs:
    """Invalid pairs fail with a clear error before anything is built."""

    @pytest.mark.parametrize(
        ("pairs", "message"),
        [
            ([(1, 6)], "residue 1 is ASN, not cysteine"),
            ([(6, 21)], "residue 21 is MET, not cysteine"),
            ([(6, 99)], "residue 99 is out of range"),
            ([(0, 6)], "residue 0 is out of range"),
            ([(6, 20), (6, 14)], "residue 6 is named in more than one"),
            ([(6, 6)], "cannot bond to itself"),
            ([(6, "20")], "residue numbers must be integers"),
            ([(6,)], "expected two residue numbers"),
        ],
    )
    def test_invalid_pairs_raise(self, pairs, message):
        with pytest.raises(InvalidDisulfideError, match=message):
            generate_pdb_content(
                sequence_str=EGF,
                conformation="random",
                minimize_energy=True,
                disulfides=pairs,
            )

    def test_named_pairs_require_minimization(self):
        with pytest.raises(InvalidDisulfideError, match="requires minimize_energy=True"):
            generate_pdb_content(sequence_str=EGF, disulfides=EGF_PAIRS)

    def test_named_pairs_reject_multi_chain(self):
        with pytest.raises(InvalidDisulfideError, match="multi-chain"):
            generate_pdb_content(
                sequence_str=f"{EGF}:{EGF}",
                minimize_energy=True,
                disulfides=EGF_PAIRS,
            )


class TestDedicatedException:
    def test_invalid_disulfide_error_is_a_value_error(self):
        assert issubclass(InvalidDisulfideError, ValueError)

    def test_other_value_errors_stay_simulation_failures(self, monkeypatch):
        """OpenMM setup failures reported as ValueError still return None."""

        def no_template(*args, **kwargs):
            raise ValueError("No template found for residue")

        minimizer = object.__new__(EnergyMinimizer)
        monkeypatch.setattr(minimizer, "_preprocess_pdb_for_simulation", no_template)
        assert minimizer._run_simulation_unseeded("in.pdb", "out.pdb") is None

    def test_invalid_pairs_propagate_from_the_simulation(self, monkeypatch):
        def bad_pair(*args, **kwargs):
            raise InvalidDisulfideError("Invalid disulfide pair 6-20")

        minimizer = object.__new__(EnergyMinimizer)
        monkeypatch.setattr(minimizer, "_preprocess_pdb_for_simulation", bad_pair)
        with pytest.raises(InvalidDisulfideError, match="6-20"):
            minimizer._run_simulation_unseeded("in.pdb", "out.pdb")


class TestDCysteine:
    @pytest.mark.parametrize("name", ["CYS", "DCY", "D-CYS"])
    def test_validation_accepts_each_cysteine_spelling(self, name):
        sequence = ["ALA", name, "GLY", name, "ALA"]
        assert _validate_disulfide_pairs(sequence, [(2, 4)]) == [(2, 4)]


def _capped_structure():
    """ACE cap, then ALA CYS GLY CYS ALA as residues 2 to 6, then NME.

    The two sulfurs sit at bonding distance, and a third cysteine sulfur
    sits close to both, so distance-based detection would also record
    pairs that were never named.
    """
    import biotite.structure as struc

    residues = [
        (1, "ACE", ["CH3", "C", "O"]),
        (2, "ALA", ["N", "CA", "C", "O", "CB"]),
        (3, "CYS", ["N", "CA", "C", "O", "CB", "SG"]),
        (4, "GLY", ["N", "CA", "C", "O"]),
        (5, "CYS", ["N", "CA", "C", "O", "CB", "SG"]),
        (6, "ALA", ["N", "CA", "C", "O", "CB"]),
        (7, "CYS", ["N", "CA", "C", "O", "CB", "SG"]),
        (8, "NME", ["N", "CH3"]),
    ]
    atoms = []
    sg_coords = {3: (0.0, 0.0, 0.0), 5: (2.05, 0.0, 0.0), 7: (1.0, 1.8, 0.0)}
    for res_id, res_name, atom_names in residues:
        for atom_name in atom_names:
            coord = sg_coords.get(res_id, (float(res_id * 4), 5.0, 0.0))
            if atom_name != "SG":
                coord = (float(res_id * 4), 5.0, 0.0)
            atoms.append(
                struc.Atom(
                    coord,
                    atom_name=atom_name,
                    res_id=res_id,
                    res_name=res_name,
                    element="S" if atom_name == "SG" else "C",
                    hetero=False,
                )
            )
    structure = struc.array(atoms)
    structure.chain_id[:] = "A"
    return structure


class TestCappedNumbering:
    def test_pairs_translate_past_the_ace_cap(self):
        structure = _capped_structure()
        sequence = ["ALA", "CYS", "GLY", "CYS", "ALA", "CYS"]
        # Sequence positions 2 and 4 are structure residues 3 and 5 once
        # the ACE cap takes residue 1.
        assert _translate_disulfide_pairs(structure, sequence, [(2, 4)]) == [(3, 5)]

    def test_records_list_exactly_the_named_pairs(self):
        structure = _capped_structure()
        pdb = _assemble_output(
            structure,
            atomic_and_ter_content=None,
            sequence_length=6,
            cyclic=False,
            output_format="pdb",
            disulfides=[(3, 5)],
        )
        # Residue 7 has a sulfur near both named sulfurs. It gets no
        # record, because it was not named.
        assert _ssbond_pairs(pdb) == [(3, 5)]


class TestPhysicsInvalidPairs:
    """All five named-pair checks in physics raise the dedicated type.

    A bare ValueError there would be caught as an ordinary simulation
    failure and turned into a silent un-minimized structure.
    """

    @staticmethod
    def _run_setup(monkeypatch, residues, pairs):
        class FakeAtom:
            def __init__(self, name):
                self.name = name

        class FakeResidue:
            def __init__(self, res_id, name, atom_names):
                self.id = str(res_id)
                self.name = name
                self._atoms = [FakeAtom(atom_name) for atom_name in atom_names]

            def atoms(self):
                return list(self._atoms)

        class FakeTopology:
            def __init__(self, fake_residues):
                self._residues = fake_residues
                self.bonds_added = []

            def residues(self):
                return list(self._residues)

            def bonds(self):
                return []

            def addBond(self, first, second):
                self.bonds_added.append((first, second))

        topology = FakeTopology(
            [FakeResidue(res_id, name, atoms) for res_id, name, atoms in residues]
        )
        fake_app = SimpleNamespace(Modeller=lambda topo, positions: SimpleNamespace(topology=topo))
        monkeypatch.setattr(physics_module, "app", fake_app)
        minimizer = object.__new__(EnergyMinimizer)
        return minimizer._setup_openmm_modeller(
            topology,
            positions=None,
            add_hydrogens=False,
            cyclic=False,
            coordination_param=[],
            atom_list=[],
            disulfides_param=pairs,
        )

    @pytest.mark.parametrize(
        ("residues", "pairs", "message"),
        [
            (
                [(6, "CYS", ["SG"]), (20, "CYS", ["SG"])],
                [(6, 6)],
                "cannot bond to itself",
            ),
            (
                [(6, "CYS", ["SG"])],
                [(6, 99)],
                "residue 99 is not in the structure",
            ),
            (
                [(1, "ALA", ["CB"]), (6, "CYS", ["SG"])],
                [(1, 6)],
                "residue 1 is ALA, not cysteine",
            ),
            (
                [
                    (6, "CYS", ["SG"]),
                    (14, "CYS", ["SG"]),
                    (20, "CYS", ["SG"]),
                ],
                [(6, 20), (6, 14)],
                "residue 6 is named in more than one",
            ),
            (
                [(6, "CYS", ["CB"]), (20, "CYS", ["SG"])],
                [(6, 20)],
                "residue 6 has no SG atom",
            ),
        ],
    )
    def test_each_check_raises_invalid_disulfide_error(self, monkeypatch, residues, pairs, message):
        with pytest.raises(InvalidDisulfideError, match=message):
            self._run_setup(monkeypatch, residues, pairs)


class TestNamedPairFailureIsVisible:
    """A named pair that never forms must not produce SSBOND records."""

    def test_records_omit_a_pair_whose_sulfurs_never_met(self):
        structure = _capped_structure()
        sg_index = next(
            i
            for i in range(structure.array_length())
            if structure.res_id[i] == 5 and structure.atom_name[i] == "SG"
        )
        structure.coord[sg_index] = (20.0, 0.0, 0.0)
        assert _formed_named_disulfides(structure, [(3, 5)]) == []
        pdb = _assemble_output(
            structure,
            atomic_and_ter_content=None,
            sequence_length=6,
            cyclic=False,
            output_format="pdb",
            disulfides=[(3, 5)],
        )
        assert _ssbond_pairs(pdb) == []
        assert "CONECT" not in pdb

    def test_formed_pair_passes_and_unformed_pair_raises(self):
        structure = _capped_structure()
        _require_named_disulfides_formed(structure, [(3, 5)], True)
        with pytest.raises(RuntimeError, match=r"pair 3-7 was not bonded"):
            # Residue 7 in this fixture is a cysteine, but moving its
            # sulfur away is clearer than relying on fixture geometry.
            moved = _capped_structure()
            sg_index = next(
                i
                for i in range(moved.array_length())
                if moved.res_id[i] == 7 and moved.atom_name[i] == "SG"
            )
            moved.coord[sg_index] = (20.0, 0.0, 0.0)
            _require_named_disulfides_formed(moved, [(3, 7)], True)

    @pytest.mark.parametrize(
        ("distance", "formed"),
        [
            (SSBOND_MIN_SEPARATION - 0.1, False),
            (SSBOND_MIN_SEPARATION + 0.1, True),
            (SSBOND_BONDED_MAX - 0.1, True),
            (SSBOND_BONDED_MAX + 0.15, False),
        ],
    )
    def test_formed_uses_the_shared_bonded_range(self, distance, formed):
        # The fixture puts residue 3's sulfur at the origin, so moving
        # residue 5's sulfur along x sets the SG-SG distance directly.
        # The last case sits inside the wider annotation window but
        # past the bonded bound, so it must not count as formed.
        structure = _capped_structure()
        sg_index = next(
            i
            for i in range(structure.array_length())
            if structure.res_id[i] == 5 and structure.atom_name[i] == "SG"
        )
        structure.coord[sg_index] = (distance, 0.0, 0.0)
        assert _formed_named_disulfides(structure, [(3, 5)]) == ([(3, 5)] if formed else [])
        if formed:
            _require_named_disulfides_formed(structure, [(3, 5)], True)
        else:
            with pytest.raises(RuntimeError, match=r"pair 3-5 was not bonded"):
                _require_named_disulfides_formed(structure, [(3, 5)], True)

    def test_failed_minimization_raises_even_if_sulfurs_sit_close(self):
        structure = _capped_structure()
        with pytest.raises(RuntimeError, match="minimization failed"):
            _require_named_disulfides_formed(structure, [(3, 5)], False)

    def test_empty_list_never_fails_the_formed_check(self):
        _require_named_disulfides_formed(_capped_structure(), [], False)

    @staticmethod
    def _fake_minimizer(monkeypatch, behaviour):
        class FakeMinimizer:
            def __init__(self, **kwargs):
                pass

            def add_hydrogens_and_minimize(self, input_path, output_path, **kwargs):
                if behaviour == "fail":
                    return False
                if behaviour == "invalid":
                    raise InvalidDisulfideError(
                        "Invalid disulfide pair 2-11: residue 11 is not in the structure."
                    )
                # Report success without moving any atoms, so the named
                # sulfurs stay wherever the builder put them.
                shutil.copyfile(input_path, output_path)
                return True

        monkeypatch.setattr(physics_module, "HAS_OPENMM", True)
        monkeypatch.setattr(generator_module, "EnergyMinimizer", FakeMinimizer)

    @pytest.mark.parametrize(
        ("behaviour", "error", "message"),
        [
            ("fail", RuntimeError, "minimization failed"),
            ("copy", RuntimeError, r"pair 2-11 was not bonded"),
            ("invalid", InvalidDisulfideError, "not in the structure"),
        ],
    )
    def test_generate_raises_instead_of_writing_records(
        self, monkeypatch, behaviour, error, message
    ):
        self._fake_minimizer(monkeypatch, behaviour)
        with pytest.raises(error, match=message):
            generate_pdb_content(
                sequence_str="ACAAAAAAAACA",
                minimize_energy=True,
                disulfides=[(2, 11)],
                seed=1,
            )


class TestEmptyDisulfideList:
    """disulfides=[] bonds nothing and suppresses automatic detection."""

    def test_empty_list_suppresses_record_detection(self):
        # The fixture sulfurs sit at bonding distance, so detection
        # would write records. The empty list must write none.
        pdb = _assemble_output(
            _capped_structure(),
            atomic_and_ter_content=None,
            sequence_length=6,
            cyclic=False,
            output_format="pdb",
            disulfides=[],
        )
        assert _ssbond_pairs(pdb) == []
        assert "CONECT" not in pdb

    def test_empty_list_needs_no_minimization(self):
        pdb = generate_pdb_content(sequence_str="ACGCA", disulfides=[], seed=1)
        assert "SSBOND" not in pdb


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_egf_named_pairs_form_all_three_bonds(seed):
    """The issue's acceptance test: all three native bonds, several seeds."""
    pytest.importorskip("openmm", reason="OpenMM not installed; install synth-pdb[physics]")

    pdb = generate_pdb_content(
        sequence_str=EGF,
        conformation="random",
        minimize_energy=True,
        disulfides=EGF_PAIRS,
        seed=seed,
    )

    # Exactly the named pairs, no extras from sulfurs that end up close.
    # Seed 1 packs cysteines 6, 14, 20 and 31 together, which used to add
    # 6-14 and 6-31 records and put residue 6 in three disulfides.
    assert sorted(_ssbond_pairs(pdb)) == sorted(EGF_PAIRS)
    sg = _sg_positions(pdb)
    for first, second in EGF_PAIRS:
        distance = float(np.linalg.norm(sg[first] - sg[second]))
        assert 1.9 <= distance <= 2.1, f"pair {first}-{second} at {distance:.2f} A"


@pytest.mark.slow
def test_capped_d_cysteine_pair_bonds_the_named_residues():
    """Capping shifts numbering by one; the named pair must follow it.

    Sequence positions 2 and 7 are D-cysteines. With ACE and NME caps
    they become structure residues 3 and 8, and the SSBOND record has to
    name those residues to match the ATOM records.
    """
    pytest.importorskip("openmm", reason="OpenMM not installed; install synth-pdb[physics]")

    pdb = generate_pdb_content(
        sequence_str="ALA-DCY-GLY-ALA-GLY-ALA-DCY-ALA",
        conformation="random",
        minimize_energy=True,
        cap_termini=True,
        disulfides=[(2, 7)],
        seed=1,
    )

    assert " ACE " in pdb
    assert _ssbond_pairs(pdb) == [(3, 8)]
    sg = _sg_positions(pdb)
    distance = float(np.linalg.norm(sg[3] - sg[8]))
    assert 1.9 <= distance <= 2.1, f"pair 3-8 at {distance:.2f} A"
