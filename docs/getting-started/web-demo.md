# Web Demo

synth-pdb includes a small web app, built with [Streamlit](https://streamlit.io), for trying
the generator without writing code.

**Try it now: [synth-pdb.streamlit.app](https://synth-pdb.streamlit.app/)**. No install or account needed. The hosted
app can take up to a minute to wake if nobody has used it recently.

Its code is [`demo/streamlit_app.py`](https://github.com/elkins-lab/synth-pdb/blob/master/demo/streamlit_app.py),
so you can also run it locally or host your own copy, as described below.

## What it does

Settings live in the sidebar (on a phone, open it with the arrow at the top left). The
page builds a structure as soon as it opens, so there is always something to look at.

- **Generate**: build a structure from a sequence, a conformation preset or per-region
  structure, and a seed. It appears in a 3D viewer with cartoon, stick and sphere styles,
  coloured N-to-C, by secondary structure or by chain, and you can download the PDB file.
- **Validation**: violations, notes, and Ramachandran and rotamer statistics.
- **NMR data**: predicted backbone chemical shifts as a table and CSV file, and synthetic
  NOE distance restraints as a NEF file (see the [NMR guide](../guides/nmr-spectroscopists.md)), with an adjustable
  distance cutoff.
- **Reproduce**: the `synth-pdb` command that rebuilds the same coordinates, so anything
  you make in the browser can be reproduced from the terminal.
- **Stress tests**: the sidebar's **Start from** menu loads inputs at the edge of what the
  generator handles, such as a tryptophan helix with maximal torsion noise or a D-amino
  acid peptide, to see what the validator catches.

Energy minimization and cyclic peptides need [OpenMM](https://openmm.org). The demo's
requirements include it; if it isn't installed, those options are switched off. Sequences
are limited to 200 residues to keep a shared server responsive.

## Run it locally

From a clone of the repository:

```bash
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
```

Streamlit opens the app in your browser at `http://localhost:8501`. To try code from your
checkout rather than the PyPI release, also run `pip install -e .`.

## Host it

Both services below are free for public apps and install `demo/requirements.txt`
themselves.

**Streamlit Community Cloud**

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with a GitHub account that
   can see the repository.
2. Choose **Create app**, then the repository, branch `master` and main file path
   `demo/streamlit_app.py`.
3. Deploy. The first build takes a few minutes while OpenMM installs.

Community Cloud looks for `requirements.txt` next to the app first, which is why the demo
has its own: the one at the repository root installs the development tools.

**Hugging Face Spaces**

1. Create a Space with the **Streamlit** SDK.
2. Copy `demo/streamlit_app.py` into it as `app.py`, and `demo/requirements.txt` as
   `requirements.txt`.
3. Commit; the Space builds and starts on its own.

The app installs synth-pdb from PyPI, so a hosted copy picks up new releases on its next
rebuild.
