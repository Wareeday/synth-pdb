"""Named disulfide pairs: --disulfides and the disulfides API parameter.

Naming the pairs makes the result independent of the starting coil, where
automatic detection only bonds cysteines whose sulfurs start within the
capture radius. Automatic detection stays the default when no pairs are
named.
"""

import argparse

import numpy as np
import pytest

from synth_pdb.generator import generate_pdb_content
from synth_pdb.main import _parse_disulfides, build_parser

EGF = "NSDSECPLSHDGYCLHDGVCMYIEALDKYACNCVVGYIGERCQYRDLKWWELR"
EGF_PAIRS = [(6, 20), (14, 31), (33, 42)]


def _sg_positions(pdb_text: str) -> dict[int, np.ndarray]:
    positions = {}
    for line in pdb_text.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "SG":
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
        with pytest.raises(ValueError, match=message):
            generate_pdb_content(
                sequence_str=EGF,
                conformation="random",
                minimize_energy=True,
                disulfides=pairs,
            )

    def test_named_pairs_require_minimization(self):
        with pytest.raises(ValueError, match="requires minimize_energy=True"):
            generate_pdb_content(sequence_str=EGF, disulfides=EGF_PAIRS)

    def test_named_pairs_reject_multi_chain(self):
        with pytest.raises(ValueError, match="multi-chain"):
            generate_pdb_content(
                sequence_str=f"{EGF}:{EGF}",
                minimize_energy=True,
                disulfides=EGF_PAIRS,
            )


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

    ssbond_records = [ln for ln in pdb.splitlines() if ln.startswith("SSBOND")]
    assert len(ssbond_records) == 3
    sg = _sg_positions(pdb)
    for first, second in EGF_PAIRS:
        distance = float(np.linalg.norm(sg[first] - sg[second]))
        assert 1.95 <= distance <= 2.15, f"pair {first}-{second} at {distance:.2f} A"
