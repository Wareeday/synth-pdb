"""Disulfide records must reflect the coordinates returned by minimization."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from synth_pdb.generator import _detect_disulfide_bonds, generate_pdb_content


@pytest.mark.parametrize("distance, expected", [(2.1, True), (10.0, False)])
def test_disulfides_use_post_minimization_coordinates(distance: float, expected: bool) -> None:
    """Read the minimizer output before deciding whether to write SSBOND records."""

    def minimize(input_path: str, output_path: str, **kwargs: object) -> bool:
        lines = Path(input_path).read_text().splitlines()
        sulfur_lines = [
            index
            for index, line in enumerate(lines)
            if line.startswith("ATOM") and line[12:16].strip() == "SG"
        ]
        assert len(sulfur_lines) == 2
        for index, x in zip(sulfur_lines, (0.0, distance)):
            line = lines[index]
            lines[index] = line[:30] + f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}" + line[54:]
        Path(output_path).write_text("\n".join(lines) + "\n")
        return True

    with (
        patch("synth_pdb.generator.EnergyMinimizer") as minimizer,
        patch(
            "synth_pdb.generator._detect_disulfide_bonds", wraps=_detect_disulfide_bonds
        ) as detect,
    ):
        minimizer.return_value.add_hydrogens_and_minimize.side_effect = minimize
        content = generate_pdb_content(
            sequence_str="CYS-ALA-ALA-CYS", minimize_energy=True, metal_ions="ignore", seed=1
        )

    minimizer.return_value.add_hydrogens_and_minimize.assert_called_once()
    assert "ATOM" in content
    assert ("SSBOND" in content) is expected
    final_structure = detect.call_args.args[0]
    sulfur = final_structure.coord[final_structure.atom_name == "SG"]
    assert len(sulfur) == 2
    assert np.linalg.norm(sulfur[0] - sulfur[1]) == pytest.approx(distance, abs=0.001)
