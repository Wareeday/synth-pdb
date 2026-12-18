"""SSBOND records must describe disulfides that a molecule could actually have.

An SSBOND record is an annotation written in the PDB header, beside the
coordinates rather than derived from them. Nothing in the file format forces the
two to agree, so a generator can emit a header that no structure could satisfy
and every parser downstream will believe it.

Two independent things can go wrong, and they need different tests:

1. **Valence.** Cysteine's SG is divalent in a thiol or disulfide, and one of
   its two bonds is already spent on CB. The one free valence that remains can
   reach exactly one partner, so a cysteine forms at most one disulfide and a
   given pair can be bonded only once. A residue named in two records, or a pair
   named twice, is chemically impossible whatever the coordinates say. Checked
   here against the validator, with hand-written headers, so the tests are fast
   and exact.

2. **Geometry.** A record should correspond to a real S-S contact, and a real
   S-S contact should have a record. Checked in both directions, because each
   direction catches a different bug: a spurious record invents a bond, and a
   missing record hides one.

The valence tests are deliberately free of structure generation. They assert a
property of the header alone, so they need no coordinates, no physics and no
OpenMM, and they belong in the quick tier.

See issue #65.
"""

import numpy as np
import pytest

from synth_pdb.data import (
    SSBOND_ANNOTATION_MAX,
    SSBOND_BONDED_MAX,
    SSBOND_MIN_SEPARATION,
)
from synth_pdb.generator import _detect_disulfide_bonds, _generate_ssbond_records
from synth_pdb.validator import PDBValidator

# Bounds a formed disulfide must satisfy. Tighter than the annotation window in
# data.py on purpose: a minimized structure should show a real bond, not merely a
# pair close enough to annotate. The S-S distance is among the most consistent in
# protein structures, which is what makes it a usable oracle.
SSBOND_IDEAL_MIN = 1.9
SSBOND_IDEAL_MAX = 2.1

IDEAL_SS = 2.04  # Textbook S-S bond length

# Directions used to place a partner sulfur. Distinct axes let one residue sit at
# bonding distance from several partners at once, so a valence test exercises the
# valence rule alone rather than failing on geometry first.
_DIRECTIONS = (
    np.array([1.0, 0.0, 0.0]),
    np.array([0.0, 1.0, 0.0]),
    np.array([0.0, 0.0, 1.0]),
    np.array([-1.0, 0.0, 0.0]),
    np.array([0.0, -1.0, 0.0]),
)


def _place_sulfurs(pairs: list[tuple[int, int]]) -> dict[int, np.ndarray]:
    """Place one SG per residue so every named pair sits at a real bond length.

    The validator cross-checks SSBOND records against coordinates, so a test
    about valence has to supply geometry the records could plausibly describe.
    Otherwise every valence test also trips the distance check and its failure
    message stops being about valence.

    Pairs form a graph. Each connected component is walked breadth-first from an
    arbitrary start: the first sulfur goes at the component's origin, and each
    partner is placed ``IDEAL_SS`` away along an unused axis. Components are
    spaced 100 A apart so no accidental contact appears between them.
    """
    neighbours: dict[int, list[int]] = {}
    for first, second in pairs:
        neighbours.setdefault(first, []).append(second)
        neighbours.setdefault(second, []).append(first)

    coords: dict[int, np.ndarray] = {}
    for component_index, start in enumerate(sorted(neighbours)):
        if start in coords:
            continue
        coords[start] = np.array([100.0 * component_index, 0.0, 0.0])
        queue = [start]
        while queue:
            current = queue.pop(0)
            used = 0
            for partner in neighbours[current]:
                if partner in coords:
                    continue
                coords[partner] = coords[current] + IDEAL_SS * _DIRECTIONS[used]
                used += 1
                queue.append(partner)
    return coords


def _minimal_pdb(ssbond_records: str, n_residues: int = 42) -> str:
    """Build the smallest PDB text the validator will accept, plus a header.

    Every residue is a cysteine with a CA and an SG. CA atoms are 3.8 A apart
    along a line, the standard spacing, so the backbone checks stay quiet. SG
    atoms are positioned from the records themselves, by ``_place_sulfurs``, so
    the header and the coordinates agree; residues no record names get a sulfur
    parked far away.
    """
    pairs = [
        (first[1], second[1])
        for first, second in PDBValidator._parse_ssbond_records(ssbond_records)
    ]
    sulfurs = _place_sulfurs(pairs)

    lines = [ssbond_records.rstrip("\n")] if ssbond_records.strip() else []
    serial = 1
    for i in range(1, n_residues + 1):
        x = 3.8 * i
        lines.append(
            f"ATOM  {serial:5d}  CA  CYS A{i:4d}    {x:8.3f}{0.0:8.3f}{0.0:8.3f}"
            f"{1.00:6.2f}{20.00:6.2f}           C"
        )
        serial += 1
        # Unpaired sulfurs go far from everything, including each other.
        sg = sulfurs.get(i, np.array([-500.0 - 10.0 * i, 0.0, 0.0]))
        lines.append(
            f"ATOM  {serial:5d}  SG  CYS A{i:4d}    "
            f"{sg[0]:8.3f}{sg[1]:8.3f}{sg[2]:8.3f}"
            f"{1.00:6.2f}{20.00:6.2f}           S"
        )
        serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def _two_chain_pdb(
    ssbond_records: str,
    sg_positions: dict[tuple[str, int], tuple[float, float, float]],
    residues: tuple[int, ...] = (6, 14),
) -> str:
    """Build a two-chain PDB with SG atoms at explicitly chosen positions.

    Inter-chain disulfides need both chains present, and the positions matter to
    the validator's cross-check, so they are given per ``(chain, residue)``
    rather than derived. Any residue without a position gets a sulfur far from
    everything, which is how an unbonded cysteine should look.
    """
    lines = [ssbond_records.rstrip("\n")] if ssbond_records.strip() else []
    serial = 1
    for chain_index, chain_id in enumerate(("A", "B")):
        for i in residues:
            x = 3.8 * i + 50.0 * chain_index
            lines.append(
                f"ATOM  {serial:5d}  CA  CYS {chain_id}{i:4d}    {x:8.3f}{0.0:8.3f}{0.0:8.3f}"
                f"{1.00:6.2f}{20.00:6.2f}           C"
            )
            serial += 1
            sg = sg_positions.get((chain_id, i), (-500.0 - 10.0 * serial, 0.0, 0.0))
            lines.append(
                f"ATOM  {serial:5d}  SG  CYS {chain_id}{i:4d}    "
                f"{sg[0]:8.3f}{sg[1]:8.3f}{sg[2]:8.3f}"
                f"{1.00:6.2f}{20.00:6.2f}           S"
            )
            serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def _sg_coords(pdb_text: str) -> dict[int, np.ndarray]:
    """Map residue number to SG coordinate, read from fixed PDB columns."""
    coords: dict[int, np.ndarray] = {}
    for line in pdb_text.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "SG":
            coords[int(line[22:26])] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
    return coords


def _record_pairs(pdb_text: str) -> set[tuple[int, int]]:
    """Residue-number pairs named by SSBOND records, order-independent."""
    pairs = set()
    for line in pdb_text.splitlines():
        if line.startswith("SSBOND") and len(line) >= 35:
            first, second = int(line[17:21]), int(line[31:35])
            pairs.add((min(first, second), max(first, second)))
    return pairs


class TestDisulfideValence:
    """A cysteine may appear in at most one SSBOND record."""

    def test_accepts_disjoint_pairs(self):
        """Three disulfides over six distinct cysteines is valid."""
        pdb = _minimal_pdb(_generate_ssbond_records([(6, 20), (14, 31), (33, 42)]))
        validator = PDBValidator(pdb)
        validator.validate_disulfides()
        assert validator.get_violations() == []

    def test_rejects_a_cysteine_with_two_partners(self):
        """The failure seen on #63 with seed 1: residue 6 bonded three times.

        Counting records would not catch this. The structure had five records
        where three were expected, but relaxing the count assertion to ``>= 3``
        would have let it through, which is exactly why the invariant is
        asserted here rather than left to a count.
        """
        pdb = _minimal_pdb(
            _generate_ssbond_records([(6, 14), (6, 20), (6, 31), (14, 31), (33, 42)])
        )
        validator = PDBValidator(pdb)
        validator.validate_disulfides()

        violations = validator.get_violations()
        assert violations, "over-coordinated sulfur was not reported"

        # Residue 6 has three partners and residue 14 has two, so both are
        # reported; residues 33 and 42 are each bonded once and are not.
        reported = " ".join(violations)
        assert "Residue 6" in reported
        assert "Residue 14" in reported
        assert "Residue 33" not in reported
        assert "Residue 42" not in reported

    def test_reports_each_partner_in_the_message(self):
        """The message names the partners, so the fix does not need a re-run."""
        pdb = _minimal_pdb(_generate_ssbond_records([(6, 14), (6, 20)]))
        validator = PDBValidator(pdb)
        validator.validate_disulfides()

        (violation,) = [v for v in validator.get_violations() if "Residue 6" in v]
        assert "A14" in violation
        assert "A20" in violation
        assert "one SG atom" in violation

    def test_rejects_the_same_pair_named_twice(self):
        """A disulfide is one S-S bond, so a pair cannot be bonded twice.

        Both sulfurs are already committed to their CB atoms, leaving one free
        valence each, so there is no second bond for a duplicate record to
        describe. It is the same linkage written down twice.
        """
        pdb = _minimal_pdb(_generate_ssbond_records([(6, 20), (6, 20)]))
        validator = PDBValidator(pdb)
        validator.validate_disulfides()

        violations = validator.get_violations()
        assert any("Duplicate disulfide record" in v for v in violations)
        # Reported as a duplicate, not as residue 6 having two partners.
        assert not any("appears in 2 SSBOND records" in v for v in violations)

    def test_duplicate_reported_regardless_of_record_order(self):
        """6-20 and 20-6 name the same bond; a disulfide has no direction."""
        pdb = _minimal_pdb(
            "SSBOND   1 CYS A    6    CYS A   20\nSSBOND   2 CYS A   20    CYS A    6\n"
        )
        validator = PDBValidator(pdb)
        validator.validate_disulfides()
        assert any("Duplicate disulfide record" in v for v in validator.get_violations())

    def test_rejects_a_residue_bonded_to_itself(self):
        """One sulfur cannot bond to itself; there is no second atom."""
        pdb = _minimal_pdb(_generate_ssbond_records([(6, 6)]))
        validator = PDBValidator(pdb)
        validator.validate_disulfides()

        violations = validator.get_violations()
        assert any("bonded to itself" in v for v in violations)

    def test_counts_as_a_violation_not_a_warning(self):
        """An impossible valence must block --guarantee-valid.

        ``get_warnings()`` holds findings a chemist might still accept, such as
        an odd cysteine count. This is not one of those.
        """
        pdb = _minimal_pdb(_generate_ssbond_records([(6, 14), (6, 20)]))
        validator = PDBValidator(pdb)
        validator.validate_disulfides()

        assert validator.get_violations()
        assert validator.get_warnings() == []

    def test_no_records_is_not_a_violation(self):
        """Most structures have no disulfides at all."""
        validator = PDBValidator(_minimal_pdb(""))
        validator.validate_disulfides()
        assert validator.get_violations() == []

    def test_structure_without_a_header_is_skipped(self):
        """An AtomArray carries coordinates but no SSBOND records.

        There is nothing to validate, so the check returns quietly rather than
        inventing a finding from the absence of a header it never had.
        """
        import biotite.structure as struc

        atoms = [
            struc.Atom(
                coord=[0.0, 0.0, 0.0],
                chain_id="A",
                res_id=1,
                res_name="CYS",
                atom_name="SG",
                element="S",
            ),
            struc.Atom(
                coord=[IDEAL_SS, 0.0, 0.0],
                chain_id="A",
                res_id=2,
                res_name="CYS",
                atom_name="SG",
                element="S",
            ),
        ]
        validator = PDBValidator(struc.array(atoms))
        validator.validate_disulfides()
        assert validator.get_violations() == []

    def test_runs_in_validate_all(self):
        """The check is wired into the full run, not only callable directly."""
        pdb = _minimal_pdb(_generate_ssbond_records([(6, 14), (6, 20)]))
        validator = PDBValidator(pdb)
        validator.validate_all()
        assert any("Disulfide valence" in v for v in validator.get_violations())

    def test_tolerates_a_truncated_record(self):
        """A malformed header is skipped, not raised on.

        A header this broken is a bug elsewhere, but the geometric checks are
        still worth running, so parsing degrades quietly and logs instead.
        """
        validator = PDBValidator(_minimal_pdb("SSBOND   1 CYS A"))
        validator.validate_disulfides()
        assert validator.get_violations() == []

    def test_same_residue_number_on_different_chains_is_not_a_clash(self):
        """Residue identity is (chain, number), not the number alone.

        Inter-chain disulfides are common in real structures, antibodies above
        all, and A6 and B6 are different cysteines. Keying on the number alone
        would report a false violation on every such structure.
        """
        pdb = _two_chain_pdb(
            "SSBOND   1 CYS A    6    CYS B    6\nSSBOND   2 CYS A   14    CYS B   14\n",
            {
                ("A", 6): (0, 0, 0),
                ("B", 6): (IDEAL_SS, 0, 0),
                ("A", 14): (20, 0, 0),
                ("B", 14): (20 + IDEAL_SS, 0, 0),
            },
        )
        validator = PDBValidator(pdb)
        validator.validate_disulfides()
        assert validator.get_violations() == []

    def test_detects_an_over_coordinated_inter_chain_cysteine(self):
        """A6 bonded to both B6 and B14 is still one sulfur, two partners."""
        pdb = _two_chain_pdb(
            "SSBOND   1 CYS A    6    CYS B    6\nSSBOND   2 CYS A    6    CYS B   14\n",
            {
                ("A", 6): (0, 0, 0),
                ("B", 6): (IDEAL_SS, 0, 0),
                ("B", 14): (0, IDEAL_SS, 0),
            },
        )
        validator = PDBValidator(pdb)
        validator.validate_disulfides()
        assert any("Residue 6" in v and "valence" in v for v in validator.get_violations())


class TestRecordsAgainstCoordinates:
    """A record must describe atoms the coordinates actually contain.

    The header and the ATOM records are independent parts of the file, so a
    record can name a residue that is absent, is not a cysteine, has no sulfur,
    or sits far from its claimed partner. Each is checked, because each produces
    a different wrong answer downstream rather than a parse error.
    """

    def test_rejects_a_record_naming_a_missing_residue(self):
        """Residue 99 is named but the structure stops at 42."""
        pdb = _minimal_pdb(_generate_ssbond_records([(6, 99)]), n_residues=42)
        validator = PDBValidator(pdb)
        validator.validate_disulfides()
        assert any("not present in the structure" in v for v in validator.get_violations())

    def test_rejects_a_record_naming_a_non_cysteine(self):
        """Only cysteine has the SG sulfur a disulfide needs."""
        pdb = _minimal_pdb(_generate_ssbond_records([(6, 14)]))
        # Rename residue 14 to alanine, leaving the record in place.
        pdb = "\n".join(
            line.replace("CYS A  14", "ALA A  14") if " A  14" in line else line
            for line in pdb.splitlines()
        )
        validator = PDBValidator(pdb)
        validator.validate_disulfides()
        assert any("not a cysteine" in v for v in validator.get_violations())

    def test_rejects_a_cysteine_with_no_sg_atom(self):
        """A cysteine stripped of its sulfur cannot be bonded."""
        pdb = _minimal_pdb(_generate_ssbond_records([(6, 14)]))
        pdb = "\n".join(
            line
            for line in pdb.splitlines()
            if not (line.startswith("ATOM") and " SG  CYS A  14" in line)
        )
        validator = PDBValidator(pdb)
        validator.validate_disulfides()
        assert any("no SG atom" in v for v in validator.get_violations())

    def test_rejects_sulfurs_too_far_apart_to_be_bonded(self):
        """Beyond the annotation window the record contradicts the coordinates."""
        pdb = _two_chain_pdb(
            "SSBOND   1 CYS A    6    CYS B    6\n",
            {("A", 6): (0, 0, 0), ("B", 6): (12.0, 0, 0)},
        )
        validator = PDBValidator(pdb)
        validator.validate_disulfides()
        violations = validator.get_violations()
        assert any("12.00 A apart" in v for v in violations)

    def test_rejects_fused_sulfurs(self):
        """Closer than the minimum separation is not a tighter bond."""
        pdb = _two_chain_pdb(
            "SSBOND   1 CYS A    6    CYS B    6\n",
            {("A", 6): (0, 0, 0), ("B", 6): (0.9, 0, 0)},
        )
        validator = PDBValidator(pdb)
        validator.validate_disulfides()
        assert any("fused, not bonded" in v for v in validator.get_violations())

    def test_an_unclosed_disulfide_warns_rather_than_fails(self):
        """Generation annotates pairs minimization is expected to pull together.

        A structure in that state is not invalid, so it must not be rejected by
        --guarantee-valid; it is reported as a warning instead.
        """
        pdb = _two_chain_pdb(
            "SSBOND   1 CYS A    6    CYS B    6\n",
            {("A", 6): (0, 0, 0), ("B", 6): (3.5, 0, 0)},
        )
        validator = PDBValidator(pdb)
        validator.validate_disulfides()

        assert validator.get_violations() == []
        assert any("not yet closed" in w for w in validator.get_warnings())

    @pytest.mark.parametrize(
        ("distance", "outcome"),
        [
            (SSBOND_MIN_SEPARATION - 0.1, "violation"),
            (SSBOND_MIN_SEPARATION + 0.05, "clean"),
            (IDEAL_SS, "clean"),
            (SSBOND_BONDED_MAX - 0.05, "clean"),
            (SSBOND_BONDED_MAX + 0.1, "warning"),
            (SSBOND_ANNOTATION_MAX - 0.1, "warning"),
            (SSBOND_ANNOTATION_MAX + 0.1, "violation"),
        ],
    )
    def test_distance_bands(self, distance, outcome):
        """The three thresholds, exercised either side of each boundary.

        Pinning the bands here means moving a threshold has to be deliberate:
        it changes which structures are rejected outright versus merely flagged.
        """
        pdb = _two_chain_pdb(
            "SSBOND   1 CYS A    6    CYS B    6\n",
            {("A", 6): (0, 0, 0), ("B", 6): (distance, 0, 0)},
        )
        validator = PDBValidator(pdb)
        validator.validate_disulfides()

        violations, warnings = validator.get_violations(), validator.get_warnings()
        if outcome == "violation":
            assert violations, f"{distance:.2f} A should be a violation"
        elif outcome == "warning":
            assert not violations, f"{distance:.2f} A should not be a violation"
            assert warnings, f"{distance:.2f} A should warn"
        else:
            assert not violations and not warnings, f"{distance:.2f} A should be clean"

    def test_generated_records_agree_with_their_own_coordinates(self):
        """The generator must not emit a record its own validator rejects.

        This is the end-to-end form of the constraint: whatever structure comes
        out, the header it carries has to survive the checks above. Without
        minimization the sulfurs may still be apart, so warnings are allowed and
        only violations are not.
        """
        from synth_pdb.generator import generate_pdb_content

        pdb = generate_pdb_content(sequence_str="CGGCGGC", conformation="random", seed=11)
        validator = PDBValidator(pdb)
        validator.validate_disulfides()
        assert validator.get_violations() == []


class TestSsbondParsing:
    """Fixed-column parsing, which split() gets wrong on four-digit numbers."""

    def test_parses_four_digit_residue_numbers(self):
        """With resSeq 1000+, the chain ID abuts the number and split() merges them."""
        record = _generate_ssbond_records([(1006, 1020)])
        pairs = PDBValidator._parse_ssbond_records(record)
        assert pairs == [(("A", 1006), ("A", 1020))]

    def test_parses_the_documented_example(self):
        """The record shown in the generator docstring reads back as written."""
        pairs = PDBValidator._parse_ssbond_records("SSBOND   1 CYS A    6    CYS A   11\n")
        assert pairs == [(("A", 6), ("A", 11))]


class TestGeometryConsistency:
    """Records and coordinates must agree, checked in both directions."""

    @staticmethod
    def _structure_with_sg_pairs(distances: list[float]):
        """Build an AtomArray of cysteine pairs at the given SG-SG distances.

        Each pair is placed far from the others along x, so the only contacts
        are the intended ones and the test states exactly one thing.
        """
        import biotite.structure as struc

        atoms = []
        res_id = 1
        for i, distance in enumerate(distances):
            origin = 100.0 * i
            for offset in (0.0, distance):
                atom = struc.Atom(
                    coord=[origin + offset, 0.0, 0.0],
                    chain_id="A",
                    res_id=res_id,
                    res_name="CYS",
                    atom_name="SG",
                    element="S",
                )
                atoms.append(atom)
                res_id += 1
        return struc.array(atoms)

    def test_a_bonded_pair_is_detected(self):
        """A pair at ideal bond length produces a record."""
        structure = self._structure_with_sg_pairs([2.04])
        assert _detect_disulfide_bonds(structure) == [(1, 2)]

    def test_a_distant_pair_is_not_detected(self):
        """Sulfurs well beyond the window produce no record."""
        structure = self._structure_with_sg_pairs([8.0])
        assert _detect_disulfide_bonds(structure) == []

    @pytest.mark.parametrize(
        ("distance", "expected"),
        [
            (SSBOND_MIN_SEPARATION - 0.1, False),  # fused, below the window
            (SSBOND_MIN_SEPARATION + 0.1, True),
            (SSBOND_IDEAL_MIN + 0.07, True),  # a real disulfide
            (SSBOND_ANNOTATION_MAX - 0.1, True),
            (SSBOND_ANNOTATION_MAX + 0.1, False),  # too far apart to annotate
        ],
    )
    def test_detection_window_boundaries(self, distance, expected):
        """Detection follows the documented window, at both edges.

        Pinning the edges means a change to the window has to be deliberate: it
        will fail here rather than silently alter which structures claim bonds.
        """
        structure = self._structure_with_sg_pairs([distance])
        detected = bool(_detect_disulfide_bonds(structure))
        assert detected is expected, f"{distance:.2f} A: expected detected={expected}"

    def test_every_detected_pair_gets_a_record(self):
        """Forward direction: geometry to annotation, nothing dropped."""
        structure = self._structure_with_sg_pairs([2.04, 2.04, 8.0])
        detected = _detect_disulfide_bonds(structure)
        records = _record_pairs(_generate_ssbond_records(detected))

        assert records == {tuple(sorted(pair)) for pair in detected}
        assert len(records) == 2, "the 8 A pair must not be annotated"

    def test_detection_never_over_coordinates_a_sulfur(self):
        """Detection output must itself satisfy the valence rule.

        Three sulfurs mutually within the window is geometrically possible, so
        this guards the annotation step rather than the coordinates: whatever
        the geometry, no cysteine may come back with two partners.
        """
        import biotite.structure as struc

        atoms = [
            struc.Atom(
                coord=coord,
                chain_id="A",
                res_id=res_id,
                res_name="CYS",
                atom_name="SG",
                element="S",
            )
            for res_id, coord in enumerate(
                [[0.0, 0.0, 0.0], [2.04, 0.0, 0.0], [1.02, 1.77, 0.0]], 1
            )
        ]
        detected = _detect_disulfide_bonds(struc.array(atoms))

        pdb = _minimal_pdb(_generate_ssbond_records(detected), n_residues=3)
        validator = PDBValidator(pdb)
        validator.validate_disulfides()
        assert validator.get_violations() == [], (
            f"detection produced an impossible valence from {detected}"
        )


@pytest.mark.slow
class TestMinimizedGeometry:
    """Strict bond-length agreement, which needs real physics.

    Separated from the fast tests because only a minimized structure has its
    sulfurs at a true bond length. Unminimized coordinates get a record from the
    wider proximity window, so asserting 1.9-2.1 A on them would fail for a
    reason that is not a bug.
    """

    def test_records_sit_at_bond_length_after_minimization(self):
        """Every SSBOND record in a minimized structure is a real S-S bond."""
        pytest.importorskip("openmm", reason="needs synth-pdb[physics]")
        from synth_pdb.generator import generate_pdb_content

        pdb = generate_pdb_content(
            sequence_str="CGGGGC",
            conformation="random",
            cyclic=True,
            minimize_energy=True,
            seed=7,
        )

        pairs = _record_pairs(pdb)
        if not pairs:
            pytest.skip("no disulfide formed for this seed; nothing to check")

        sg = _sg_coords(pdb)
        for first, second in sorted(pairs):
            distance = float(np.linalg.norm(sg[first] - sg[second]))
            assert SSBOND_IDEAL_MIN <= distance <= SSBOND_IDEAL_MAX, (
                f"record {first}-{second} is annotated as a disulfide "
                f"but its sulfurs are {distance:.2f} A apart"
            )

    def test_no_bonded_pair_is_left_unrecorded(self):
        """Reverse direction: a real S-S contact must not be missing a record."""
        pytest.importorskip("openmm", reason="needs synth-pdb[physics]")
        from synth_pdb.generator import generate_pdb_content

        pdb = generate_pdb_content(
            sequence_str="CGGGGC",
            conformation="random",
            cyclic=True,
            minimize_energy=True,
            seed=7,
        )

        sg = _sg_coords(pdb)
        recorded = _record_pairs(pdb)
        res_ids = sorted(sg)

        for i, first in enumerate(res_ids):
            for second in res_ids[i + 1 :]:
                distance = float(np.linalg.norm(sg[first] - sg[second]))
                if SSBOND_IDEAL_MIN <= distance <= SSBOND_IDEAL_MAX:
                    assert (first, second) in recorded, (
                        f"sulfurs {first}-{second} are {distance:.2f} A apart, "
                        "a disulfide, but no SSBOND record names them"
                    )
