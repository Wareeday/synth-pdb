"""Tests for the web demo, demo/streamlit_app.py.

Driven headlessly with Streamlit's AppTest. Skipped when Streamlit isn't
installed; CI's `demo` job installs demo/requirements.txt and runs this file.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parent.parent / "demo" / "streamlit_app.py"
TIMEOUT = 600  # seconds per script run; generation is a few seconds


def _atom_lines(pdb: str) -> list[str]:
    return [line for line in pdb.splitlines() if line.startswith(("ATOM", "HETATM"))]


def _metrics(app: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in app.metric}


def _tab(app: AppTest, label: str):
    return next(tab for tab in app.tabs if tab.label == label)


@pytest.fixture
def app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    assert not at.exception
    return at


def _generate(app: AppTest) -> AppTest:
    next(b for b in app.sidebar.button if b.label == "Generate").click().run()
    assert not app.exception
    return app


def test_page_builds_a_structure_on_load(app: AppTest) -> None:
    """Nobody should land on an empty page: the default example is built at once."""
    assert [tab.label for tab in app.tabs] == ["Validation", "NMR data", "Reproduce"]
    assert not app.error
    metrics = _metrics(app)
    assert metrics["Residues"] == "40"
    assert metrics["Violations"] == "0"
    assert metrics["Ramachandran favored"].endswith("%")
    assert [s.value for s in _tab(app, "Validation").success] == ["No validation violations."]


def test_shown_command_reproduces_the_structure(app: AppTest, tmp_path: Path) -> None:
    """The command the page shows must rebuild the same coordinates."""
    command = _tab(app, "Reproduce").code[0].value
    args = shlex.split(command)
    assert args[0] == "synth-pdb"
    args[args.index("--output") + 1] = str(tmp_path / "cli.pdb")
    subprocess.run(
        [sys.executable, "-m", "synth_pdb.main", *args[1:]],
        check=True,
        capture_output=True,
    )
    from_cli = (tmp_path / "cli.pdb").read_text()
    from_app = app.session_state["result"]["pdb"]
    assert _atom_lines(from_cli) == _atom_lines(from_app)


def test_changed_settings_apply_on_generate(app: AppTest) -> None:
    first = app.session_state["result"]["pdb"]
    next(n for n in app.sidebar.number_input if n.label == "Seed").set_value(7).run()
    assert app.session_state["result"]["pdb"] == first  # nothing rebuilt yet
    assert any("Press **Generate**" in c.value for c in app.caption)
    _generate(app)
    assert app.session_state["result"]["pdb"] != first
    assert "--seed 7" in _tab(app, "Reproduce").code[0].value


def test_nmr_tab_builds_shifts_and_restraints(app: AppTest) -> None:
    nmr_tab = _tab(app, "NMR data")
    assert len(nmr_tab.dataframe) == 1
    restraints_at_5 = int(_metrics(app)["Restraints"])
    assert restraints_at_5 > 0

    next(s for s in app.slider if s.label.startswith("Proton-pair cutoff")).set_value(4.0).run()
    assert not app.exception
    assert 0 < int(_metrics(app)["Restraints"]) < restraints_at_5


def test_example_loads_its_settings_and_builds(app: AppTest) -> None:
    """Choosing a stress test fills the sidebar and rebuilds the structure."""
    next(s for s in app.sidebar.selectbox if s.label == "Start from").set_value(
        "Stress test: tryptophan helix, 180° drift"
    ).run()
    assert not app.exception
    assert app.session_state["in_sequence"] == "W" * 20
    assert "W" * 20 in _tab(app, "Reproduce").code[0].value
    assert app.session_state["view_style"] == "Sticks"  # distorted backbone
    assert _metrics(app)["Residues"] == "20"


def test_invalid_sequence_shows_an_error(app: AppTest) -> None:
    next(t for t in app.sidebar.text_area if t.label == "Sequence").set_value("ACDZZZ").run()
    _generate(app)
    assert any("Generation failed" in e.value for e in app.error)
