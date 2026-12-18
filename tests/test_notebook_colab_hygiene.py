"""Keep the Colab setup cells from reintroducing a forced kernel restart.

Nine notebooks used to end their Colab install cell with::

    print("🔄 Installation complete. KERNEL RESTARTING AUTOMATICALLY...")
    print("⚠️ Please wait 10 seconds, then Run All Cells again.")
    os.kill(os.getpid(), 9)

SIGKILL on the kernel is not a restart. In Colab it surfaces as a crashed
session: the output of every cell is wiped, including the message explaining
what to do, and the reader has to work out for themselves that they must run
the whole notebook a second time before any structure appears.

Nothing in CI could catch it, because the kill sits inside ``if IN_COLAB:`` --
the branch no local or CI run ever takes. These tests check the source text
instead, which is the only place the problem is visible outside Colab.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted(REPO_ROOT.glob("examples/*/*.ipynb"))

# os.kill(os.getpid(), ...), however it is spelled or spaced.
SELF_KILL = re.compile(r"os\.kill\s*\(\s*os\.getpid\s*\(\s*\)")

# A NumPy upper bound, in a pip argument or a constraints file. synth-pdb
# requires only numpy>=1.26.4 and runs on NumPy 2.x; Colab ships NumPy 2.x, so
# pinning below it downgrades the runtime under packages already built against
# it -- which is what made a kernel restart seem necessary in the first place.
NUMPY_CEILING = re.compile(r"numpy\s*[<!]=?\s*2")


def iter_code(path: Path):
    """Yield (index, source) for each code cell of a notebook."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") == "code":
            yield index, "".join(cell.get("source", []))


class TestColabSetupHygiene(unittest.TestCase):
    """Setup cells must not kill the kernel or hold NumPy below 2."""

    def test_notebooks_were_found(self) -> None:
        """A glob that matches nothing would make every test below vacuous."""
        self.assertGreater(len(NOTEBOOKS), 0, "No notebooks found under examples/")

    def test_no_notebook_kills_its_own_kernel(self) -> None:
        """SIGKILL wipes the output that explains what the reader should do next.

        If a future install genuinely needs a fresh interpreter, ask for it
        rather than forcing it: print the instruction and let the reader use
        Runtime > Restart session, so the message is still on screen when they
        read it.
        """
        offenders = [
            f"{path.relative_to(REPO_ROOT)} cell {index}"
            for path in NOTEBOOKS
            for index, source in iter_code(path)
            if SELF_KILL.search(source)
        ]
        self.assertEqual(
            [],
            offenders,
            "These cells kill the Colab kernel, which looks to the reader like a "
            f"crash rather than a restart: {offenders}",
        )

    def test_no_notebook_pins_numpy_below_2(self) -> None:
        """The numpy<2.0 pin is obsolete and actively harmful on Colab.

        Verified on 2026-12-16 in a clean Python 3.12 environment installing
        from PyPI with no constraint: numpy 2.5.5, biotite 2.0.0, OpenMM 8.6.1,
        synth-pdb 2.5.0 and synth-nmr 0.11.6 resolve together, and generation,
        validation, biotite interop and OpenMM minimization all work.
        """
        offenders = [
            f"{path.relative_to(REPO_ROOT)} cell {index}"
            for path in NOTEBOOKS
            for index, source in iter_code(path)
            if NUMPY_CEILING.search(source) and "used to pin" not in source
        ]
        self.assertEqual(
            [],
            offenders,
            "These cells cap NumPy below 2, which downgrades Colab's runtime "
            f"under packages already built against NumPy 2: {offenders}",
        )


if __name__ == "__main__":
    unittest.main()
