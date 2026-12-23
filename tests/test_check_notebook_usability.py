"""Tests for scripts/check_notebook_usability.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_notebook_usability.py"
_spec = importlib.util.spec_from_file_location("check_notebook_usability", SCRIPT)
assert _spec is not None and _spec.loader is not None
usability = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(usability)

BUILD = (
    "view = py3Dmol.view(width=400, height=300)\n"
    "view.addModel(pdb_string, 'pdb')\n"
    "view.setStyle({'cartoon': {}})\n"
    "view.zoomTo()\n"
)


def _cell(kind: str, src: str, outputs: list[dict] | None = None) -> dict:
    if kind != "code":
        return {"cell_type": kind, "source": src, "metadata": {}}
    return {"cell_type": "code", "source": src, "metadata": {}, "outputs": outputs or []}


def _notebook(tmp_path: Path, *cells: tuple[str, str] | dict) -> Path:
    path = tmp_path / "nb.ipynb"
    path.write_text(
        json.dumps(
            {
                "cells": [c if isinstance(c, dict) else _cell(*c) for c in cells],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        ),
        encoding="utf-8",
    )
    return path


def _never_shown(path: Path) -> list[str]:
    return [msg for _, code, msg in usability.check_notebook(path) if code == "viewer-never-shown"]


def test_viewer_shown_in_same_cell(tmp_path: Path) -> None:
    assert _never_shown(_notebook(tmp_path, ("code", BUILD + "view.show()\n"))) == []


def test_viewer_shown_in_later_cell(tmp_path: Path) -> None:
    """Build, caption, then show: the layout idp_ensemble_validation uses."""
    path = _notebook(
        tmp_path,
        ("code", BUILD),
        ("markdown", "**Left:** single model. **Right:** ensemble."),
        ("code", "view.show()\n"),
    )
    assert _never_shown(path) == []


def test_viewer_shown_by_bare_name_in_later_cell(tmp_path: Path) -> None:
    path = _notebook(tmp_path, ("code", BUILD.replace("view", "viewer")), ("code", "viewer\n"))
    assert _never_shown(path) == []


def test_viewer_never_shown(tmp_path: Path) -> None:
    path = _notebook(tmp_path, ("code", BUILD), ("code", "print('done')\n"))
    assert _never_shown(path) == ["cell 0: py3Dmol view is built but never shown"]


def test_show_before_build_does_not_count(tmp_path: Path) -> None:
    """Only cells after the one that builds the viewer can show it."""
    path = _notebook(tmp_path, ("code", "view.show()\n"), ("code", BUILD))
    assert _never_shown(path) == ["cell 1: py3Dmol view is built but never shown"]


def test_other_viewer_shown_later_does_not_count(tmp_path: Path) -> None:
    path = _notebook(tmp_path, ("code", BUILD), ("code", "other_view.show()\n"))
    assert _never_shown(path) == ["cell 0: py3Dmol view is built but never shown"]


STREAM = {"output_type": "stream", "name": "stdout", "text": ["hello\n"]}


def _codes(path: Path) -> dict[str, str]:
    return {code: msg for _, code, msg in usability.check_notebook(path)}


def test_notebook_without_outputs_passes(tmp_path: Path) -> None:
    """Code-only is the intended state: the docs build supplies any outputs."""
    path = _notebook(tmp_path, ("markdown", "# Title"), ("code", "x = 1\n"))
    assert usability.check_notebook(path) == []


def test_committed_outputs_are_an_error(tmp_path: Path) -> None:
    path = _notebook(
        tmp_path,
        _cell("code", "print('hello')\n", [STREAM]),
        ("code", "x = 1\n"),
        _cell("code", "print('again')\n", [STREAM]),
    )
    levels = {code: level for level, code, _ in usability.check_notebook(path)}
    assert levels == {"stored-output": "error"}
    assert "2 code cell(s) (0, 2)" in _codes(path)["stored-output"]


def test_old_output_rules_are_gone(tmp_path: Path) -> None:
    """The pre-#69 rules asked for outputs; neither may come back."""
    path = _notebook(tmp_path, ("code", "x = 1\n"), ("code", "y = 2\n"))
    assert {"no-stored-output", "partial-output"}.isdisjoint(_codes(path))
