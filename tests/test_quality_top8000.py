"""Quality features should use the same residue-specific contours as validation."""

from typing import cast

import pytest

from synth_pdb.generator import generate_pdb_content
from synth_pdb.quality.features import extract_quality_features
from synth_pdb.validator import PDBValidator


@pytest.mark.parametrize(
    ("sequence", "phi", "psi", "favored", "outliers"),
    [
        ("GGGGGGGGGG", 60.0, 40.0, 100.0, 0.0),
        ("AAAAAAAAAA", 60.0, 40.0, 100.0, 0.0),
        ("PPPPPPPPPP", 60.0, 40.0, 0.0, 100.0),
    ],
)
def test_ramachandran_features_match_validator(
    sequence: str, phi: float, psi: float, favored: float, outliers: float
) -> None:
    text = cast(
        str,
        generate_pdb_content(
            sequence_str=sequence,
            seed=1,
            phi_list=[phi] * len(sequence),
            psi_list=[psi] * len(sequence),
        ),
    )
    stats = PDBValidator(text).get_ramachandran_statistics()
    features = extract_quality_features(text)
    assert features[0] == pytest.approx(stats["favored_pct"])
    assert features[1] == pytest.approx(stats["outlier_pct"])
    assert features[0] == pytest.approx(favored)
    assert features[1] == pytest.approx(outliers)


def test_empty_structure_has_zero_ramachandran_features() -> None:
    features = extract_quality_features("HEADER\nEND\n")
    assert features[0] == 0.0
    assert features[1] == 0.0
