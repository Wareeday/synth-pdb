#!/usr/bin/env python3
"""Static usability checks for the tutorial notebooks.

These catch the failures that notebook *execution* does not: a 3D viewer that
is built but never displayed still runs without error, and an unexecuted
notebook renders on the docs site as code with no figures at all.

Usage:
    python scripts/check_notebook_usability.py [paths...]

Exits non-zero if any error-level issue is found.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_GLOBS = ("docs/tutorials/*.ipynb", "examples/**/*.ipynb")

# Notebooks whose cells legitimately have no output (pure setup/install docs).
ALLOW_NO_OUTPUT: set[str] = set()


def _source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else src


def _code_cells(nb: dict) -> list[tuple[int, str, dict]]:
    return [
        (i, _source(c), c)
        for i, c in enumerate(nb.get("cells", []))
        if c.get("cell_type") == "code"
    ]


def check_notebook(path: Path) -> list[tuple[str, str, str]]:
    """Return a list of (level, code, message) for one notebook."""
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [("error", "unreadable", f"cannot parse: {exc}")]

    found: list[tuple[str, str, str]] = []
    cells = _code_cells(nb)
    full = "\n".join(src for _, src, _ in cells)

    for i, src, cell in cells:
        if "py3Dmol.view(" not in src:
            continue
        # A viewer that is never shown renders nothing, yet raises no error.
        shown = (
            ".show()" in src
            or "return view" in src
            or src.rstrip().endswith("view")
            or "display(view" in src
        )
        if not shown:
            found.append(
                ("error", "viewer-never-shown", f"cell {i}: py3Dmol view is built but never shown")
            )
        if "addModel" in src and "zoomTo" not in src:
            found.append(
                ("warning", "viewer-no-zoom", f"cell {i}: no zoomTo(), model may be off-screen")
            )
        if "addModel" in src and "setStyle" not in src and "addStyle" not in src:
            found.append(
                (
                    "warning",
                    "viewer-no-style",
                    f"cell {i}: model added with no style, renders blank",
                )
            )

    # py3Dmol imported without a guard fails the whole notebook outside Colab.
    if "import py3Dmol" in full and "HAS_PY3DMOL" not in full:
        found.append(
            ("warning", "viewer-hard-import", "imports py3Dmol with no ImportError fallback")
        )

    # Unexecuted notebooks render on the docs site as code with no figures.
    # Every examples/ notebook is published, via the docs/tutorials symlinks.
    if path.name not in ALLOW_NO_OUTPUT:
        with_output = sum(1 for _, _, c in cells if c.get("outputs"))
        if cells and with_output == 0:
            found.append(
                (
                    "error",
                    "no-stored-output",
                    f"no outputs stored in any of {len(cells)} code cells",
                )
            )
        elif cells and with_output < len(cells) // 2:
            found.append(
                (
                    "warning",
                    "partial-output",
                    f"only {with_output}/{len(cells)} code cells have stored output",
                )
            )

    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="notebooks to check (default: docs + examples)")
    parser.add_argument("--warnings-as-errors", action="store_true")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    if args.paths:
        candidates = [Path(p) for p in args.paths]
    else:
        candidates = sorted({p for g in DEFAULT_GLOBS for p in root.glob(g)})

    # docs/tutorials/*.ipynb are symlinks to the examples/ copies, so resolve
    # before deduplicating or every notebook is checked twice.
    seen: set[Path] = set()
    targets: list[Path] = []
    for path in candidates:
        real = path.resolve()
        if real in seen:
            continue
        seen.add(real)
        targets.append(path)

    n_err = n_warn = 0
    for path in targets:
        issues = check_notebook(path)
        if not issues:
            continue
        rel = path.relative_to(root) if path.is_absolute() else path
        print(f"\n{rel}")
        for level, code, msg in issues:
            print(f"  {level.upper():7} [{code}] {msg}")
            if level == "error":
                n_err += 1
            else:
                n_warn += 1

    print(f"\nChecked {len(targets)} notebooks: {n_err} errors, {n_warn} warnings")
    if n_err or (args.warnings_as_errors and n_warn):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
