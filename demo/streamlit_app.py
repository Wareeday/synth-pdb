"""synth-pdb in the browser: generate, validate and download synthetic structures.

Run locally from the repository root:

    pip install -r demo/requirements.txt
    streamlit run demo/streamlit_app.py

To host it, point Streamlit Community Cloud (or a Hugging Face Space using the
Streamlit SDK) at ``demo/streamlit_app.py``; ``demo/requirements.txt`` lists what
it needs. See docs/getting-started/web-demo.md.

Every control maps to a real option of synth-pdb's generator, and the app shows
the matching ``synth-pdb`` command, so any result can be reproduced from the
terminal with the same seed.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import os
import shlex
import tempfile
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

try:
    __version__ = version("synth-pdb")
except PackageNotFoundError:
    __version__ = "unknown"

# OpenMM is optional: without it, energy minimization and cyclic peptides
# (which need minimization to close the ring) are switched off.
HAS_OPENMM = importlib.util.find_spec("openmm") is not None

CONFORMATIONS = ["alpha", "beta", "ppii", "extended", "random"]
DEFAULT_SEQUENCE = "MREIILLVATDHYNLTNLYSLLKHYRIPLVVHVSDIKEIR"
MAX_RESIDUES = 200  # keeps a shared host responsive
VIEWER_HEIGHT = 440
THREEDMOL_JS = "https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js"


@dataclass(frozen=True)
class Settings:
    """One generation request; also the cache key."""

    sequence: str
    conformation: str = "alpha"
    structure: str = ""
    seed: int = 42
    drift: float = 0.0
    optimize: bool = False
    minimize: bool = False
    cyclic: bool = False
    cap_termini: bool = False
    ph: float = 7.4

    @property
    def needs_openmm(self) -> bool:
        return self.minimize or self.cyclic

    def cli_command(self) -> str:
        """The synth-pdb command that produces the same structure."""
        args = ["synth-pdb", "--sequence", self.sequence, "--conformation", self.conformation]
        if self.structure:
            args += ["--structure", self.structure]
        args += ["--seed", str(self.seed)]
        if self.drift:
            args += ["--drift", f"{self.drift:g}"]
        if self.optimize:
            args.append("--optimize")
        if self.cyclic:
            args.append("--cyclic")
        elif self.minimize:
            args.append("--minimize")
        if self.cap_termini and not self.cyclic:
            args.append("--cap-termini")
        if self.ph != 7.4:
            args += ["--ph", f"{self.ph:g}"]
        args += ["--validate", "--output", "structure.pdb"]
        return shlex.join(args)


# Starting points for the sidebar. All but the first are stress tests: inputs at
# the edge of what the generator handles, with what each one probes.
EXAMPLES: dict[str, tuple[Settings, str]] = {
    "40-residue helix": (
        Settings(sequence=DEFAULT_SEQUENCE),
        "A well-behaved α-helix. Change any setting and press Generate.",
    ),
    "Stress test: tryptophan helix, 180° drift": (
        Settings(sequence="W" * 20, drift=180.0, seed=1),
        "Twenty bulky side chains on a backbone with maximal torsion noise. Expect "
        "Ramachandran outliers and close contacts: the validator should flag them.",
    ),
    "Stress test: polyproline helix": (
        Settings(sequence="P" * 20, conformation="alpha", seed=1),
        "Proline can't donate a backbone hydrogen bond and kinks helices, so an "
        "all-proline α-helix is strained by construction. Look at the close-contact notes.",
    ),
    "Stress test: D-amino acid peptide": (
        Settings(
            sequence="D-ALA-D-TRP-D-HIS-D-PRO-D-PHE-D-LEU-D-ILE-D-VAL-D-MET-D-CYS",
            conformation="random",
            seed=1,
        ),
        "Mirror-image residues, written in three-letter codes. The backbone is built "
        "with inverted chirality; L-based statistics see it as unusual.",
    ),
    "Stress test: cyclic alanine 20-mer": (
        Settings(sequence="A" * 20, cyclic=True, seed=1),
        "Head-to-tail ring closure by energy minimization. Needs OpenMM.",
    ),
}

# Session-state keys of the sidebar widgets, by Settings field.
FIELD_KEYS = {
    "sequence": "in_sequence",
    "conformation": "in_conformation",
    "structure": "in_structure",
    "seed": "in_seed",
    "drift": "in_drift",
    "optimize": "in_optimize",
    "minimize": "in_minimize",
    "cyclic": "in_cyclic",
    "cap_termini": "in_cap_termini",
    "ph": "in_ph",
}


@st.cache_data(show_spinner=False, max_entries=64)
def generate(settings_dict: dict[str, Any]) -> str:
    """Build a structure. Seeded, so identical settings give identical output."""
    from synth_pdb.generator import generate_pdb_content

    s = Settings(**settings_dict)
    pdb = generate_pdb_content(
        sequence_str=s.sequence,
        conformation=s.conformation,
        structure=s.structure or None,
        seed=s.seed,
        drift=s.drift,
        optimize_sidechains=s.optimize,
        minimize_energy=s.minimize or s.cyclic,
        cyclic=s.cyclic,
        cap_termini=s.cap_termini and not s.cyclic,
        ph=s.ph,
    )
    return str(pdb)


@st.cache_data(show_spinner=False, max_entries=64)
def validate(pdb: str) -> dict[str, Any]:
    """Run the validator and collect what the page shows."""
    from synth_pdb.validator import PDBValidator

    validator = PDBValidator(pdb)
    validator.validate_all()
    rama = validator.get_ramachandran_statistics()
    rotamers = validator.get_rotamer_quality_report()
    return {
        "violations": list(validator.get_violations()),
        "warnings": list(validator.get_warnings()),
        "rama_favored_pct": rama["favored_pct"],
        "rama_outlier_pct": rama["outlier_pct"],
        "rotamer_outlier_pct": rotamers["outlier_pct"],
    }


@st.cache_data(show_spinner=False, max_entries=32)
def chemical_shift_csv(pdb: str) -> tuple[str, int]:
    """Predicted backbone chemical shifts as CSV text, and the number of rows."""
    import biotite.structure.io.pdb as biotite_pdb

    from synth_pdb.chemical_shifts import predict_chemical_shifts

    atoms = biotite_pdb.PDBFile.read(io.StringIO(pdb)).get_structure(model=1)
    shifts = predict_chemical_shifts(atoms)
    names = {
        (str(chain), int(res_id)): str(res_name)
        for chain, res_id, res_name in zip(atoms.chain_id, atoms.res_id, atoms.res_name)
    }
    nuclei = ["N", "H", "CA", "HA", "CB", "C"]
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["chain", "residue", "name", *nuclei])
    rows = 0
    for chain, residues in shifts.items():
        for res_id, values in sorted(residues.items()):
            writer.writerow(
                [
                    chain,
                    int(res_id),
                    names.get((str(chain), int(res_id)), ""),
                    *(f"{values[n]:.2f}" if n in values else "" for n in nuclei),
                ]
            )
            rows += 1
    return out.getvalue(), rows


@st.cache_data(show_spinner=False, max_entries=32)
def noe_nef(pdb: str, sequence: str, cutoff: float) -> tuple[str, int]:
    """Synthetic NOE distance restraints as NEF text, and how many there are."""
    import biotite.structure.io.pdb as biotite_pdb

    from synth_pdb.nef_io import write_nef_file
    from synth_pdb.nmr import calculate_synthetic_noes

    atoms = biotite_pdb.PDBFile.read(io.StringIO(pdb)).get_structure(model=1)
    restraints = calculate_synthetic_noes(atoms, cutoff=cutoff)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "restraints.nef")
        write_nef_file(path, sequence, restraints)
        with open(path) as handle:
            return handle.read(), len(restraints)


def residues(pdb: str) -> list[tuple[str, int, str]]:
    """(chain, number, name) of each residue in the first model, in file order."""
    seen: list[tuple[str, int, str]] = []
    for line in pdb.splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM", "HETATM")):
            key = (line[21], int(line[22:26]), line[17:20].strip())
            if not seen or seen[-1] != key:
                seen.append(key)
    return seen


def one_letter_sequence(pdb: str) -> str:
    """The sequence of the first model in one-letter code (unknown residues as X)."""
    from biotite.sequence import ProteinSequence

    letters = []
    for _, _, name in residues(pdb):
        if name in ("ACE", "NME", "NH2"):
            continue
        try:
            letters.append(ProteinSequence.convert_letter_3to1(name))
        except KeyError:
            letters.append("X")
    return "".join(letters)


def viewer_html(pdb: str, style: str, color: str) -> str:
    """A bare 3Dmol.js view of the structure, filling its frame."""
    numbers = [number for _, number, _ in residues(pdb)] or [1]
    schemes = {
        "Rainbow": {"prop": "resi", "gradient": "roygb", "min": min(numbers), "max": max(numbers)},
        "Secondary structure": "ssJmol",
        "Chain": "chain",
    }
    scheme = schemes[color]
    representation = {
        "Cartoon": {"cartoon": {"colorscheme": scheme, "thickness": 0.4}},
        "Sticks": {"stick": {"colorscheme": scheme, "radius": 0.18}},
        "Spheres": {"sphere": {"colorscheme": scheme, "scale": 0.9}},
    }[style]
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<script src="{THREEDMOL_JS}"></script>
<style>
  html, body {{ margin: 0; height: 100%; overflow: hidden; background: #fff; }}
  #viewer {{ position: absolute; inset: 0; }}
</style></head>
<body><div id="viewer"></div>
<script>
  const viewer = $3Dmol.createViewer("viewer", {{ backgroundColor: "white" }});
  viewer.addModel({json.dumps(pdb)}, "pdb");
  viewer.setStyle({{}}, {json.dumps(representation)});
  viewer.zoomTo();
  viewer.zoom(1.15);
  viewer.render();
</script></body></html>"""


def apply_example() -> None:
    """Load the chosen example into the sidebar and build it."""
    settings, _ = EXAMPLES[st.session_state.example]
    for field, key in FIELD_KEYS.items():
        st.session_state[key] = getattr(settings, field)
    st.session_state.pending = True


def run(settings: Settings) -> None:
    """Generate and validate, storing the result for the page to show."""
    try:
        with st.spinner("Building structure..."):
            pdb = generate(asdict(settings))
            report = validate(pdb)
    except Exception as error:  # show any generator error in the page
        st.session_state.error = f"Generation failed: {error}"
        return
    st.session_state.pop("error", None)
    st.session_state.result = {"settings": settings, "pdb": pdb, "report": report}
    # Cartoons of heavily distorted backbones are unreadable; start those as sticks.
    st.session_state.view_style = "Sticks" if settings.drift >= 45 else "Cartoon"


# --- Sidebar: settings --------------------------------------------------------

st.set_page_config(
    page_title="synth-pdb demo",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, folded away on phones
)

# Streamlit's default top padding leaves a band of white above the page.
st.markdown(
    "<style>[data-testid='stMainBlockContainer'], .block-container "
    "{ padding-top: 2.5rem; }</style>",
    unsafe_allow_html=True,
)

if "example" not in st.session_state:
    st.session_state.example = next(iter(EXAMPLES))
    for field, key in FIELD_KEYS.items():
        st.session_state[key] = getattr(EXAMPLES[st.session_state.example][0], field)
    st.session_state.pending = True  # build the first structure on page load

with st.sidebar:
    st.markdown("## synth-pdb")
    st.selectbox("Start from", list(EXAMPLES), key="example", on_change=apply_example)

    st.text_area(
        "Sequence",
        key="in_sequence",
        help="One-letter codes; separate chains with ':'. Three-letter codes such as "
        "'D-ALA-GLY' are also accepted.",
        height=90,
    )
    st.selectbox("Conformation", CONFORMATIONS, key="in_conformation")
    st.text_input(
        "Per-region structure (optional)",
        key="in_structure",
        placeholder="1-10:alpha,11-14:typeI,15-20:beta",
        help="Overrides the conformation for the listed residue ranges.",
    )
    seed_col, drift_col = st.columns(2)
    seed_col.number_input(
        "Seed",
        key="in_seed",
        min_value=0,
        max_value=2**31 - 1,
        step=1,
        help="The same seed and settings always give the same structure.",
    )
    drift_col.number_input(
        "Drift (°)",
        key="in_drift",
        min_value=0.0,
        max_value=180.0,
        step=15.0,
        format="%.0f",
        help="Random noise added to φ/ψ, from 0 to 180 degrees.",
    )
    with st.expander("More options"):
        st.checkbox("Optimize side chains", key="in_optimize", help="Repack to reduce clashes.")
        st.checkbox(
            "Energy minimization (OpenMM)",
            key="in_minimize",
            disabled=not HAS_OPENMM,
            help="Relax the structure with the AMBER force field. Takes tens of seconds."
            if HAS_OPENMM
            else "Needs OpenMM, which isn't installed here.",
        )
        st.checkbox(
            "Cyclic (head-to-tail)",
            key="in_cyclic",
            disabled=not HAS_OPENMM,
            help="Closes the ring by energy minimization, so it needs OpenMM.",
        )
        st.checkbox(
            "Cap termini (ACE/NME)", key="in_cap_termini", disabled=st.session_state.in_cyclic
        )
        st.number_input("pH", key="in_ph", min_value=0.0, max_value=14.0, step=0.1)

    current = Settings(
        sequence=st.session_state.in_sequence.strip(),
        conformation=st.session_state.in_conformation,
        structure=st.session_state.in_structure.strip(),
        seed=int(st.session_state.in_seed),
        drift=float(st.session_state.in_drift),
        optimize=st.session_state.in_optimize,
        minimize=st.session_state.in_minimize,
        cyclic=st.session_state.in_cyclic,
        cap_termini=st.session_state.in_cap_termini,
        ph=float(st.session_state.in_ph),
    )
    residue_count = len(current.sequence.replace(":", "")) if "-" not in current.sequence else 0
    blocked = ""
    if residue_count > MAX_RESIDUES:
        blocked = (
            f"This demo is limited to {MAX_RESIDUES} residues; run synth-pdb locally "
            "for larger structures."
        )
    elif current.needs_openmm and not HAS_OPENMM:
        blocked = "These settings need OpenMM, which isn't installed here."
    if blocked:
        st.warning(blocked)

    clicked = st.button(
        "Generate",
        type="primary",
        use_container_width=True,
        disabled=bool(blocked) or not current.sequence,
    )
    if (clicked or st.session_state.pop("pending", False)) and not blocked and current.sequence:
        run(current)

    example_settings, example_note = EXAMPLES[st.session_state.example]
    if asdict(current) == asdict(example_settings):
        st.caption(example_note)

    st.divider()
    st.caption(
        f"synth-pdb {__version__} · MIT licence  \n"
        "[Documentation](https://elkins-lab.github.io/synth-pdb/) · "
        "[GitHub](https://github.com/elkins-lab/synth-pdb)"
    )


# --- Main: the structure --------------------------------------------------------

st.markdown("### Synthetic protein structures, validated, with matching NMR data")
st.caption(
    "Every structure is reproducible from its seed, and the **Reproduce** tab gives the "
    "`synth-pdb` command that rebuilds it. `pip install synth-pdb`"
)

if st.session_state.get("error"):
    st.error(st.session_state.error)

result = st.session_state.get("result")
if not result:
    st.info("Choose settings in the sidebar and press **Generate**.")
    st.stop()

settings: Settings = result["settings"]
pdb: str = result["pdb"]
report: dict[str, Any] = result["report"]
if asdict(settings) != asdict(current):
    st.caption("Showing the last structure built. Press **Generate** to apply your changes.")

style_col, color_col, download_col = st.columns([3, 4, 2], vertical_alignment="bottom")
style = (
    style_col.segmented_control("Style", ["Cartoon", "Sticks", "Spheres"], key="view_style")
    or "Cartoon"
)
color = (
    color_col.segmented_control(
        "Colour", ["Rainbow", "Secondary structure", "Chain"], default="Rainbow", key="view_color"
    )
    or "Rainbow"
)
download_col.download_button(
    "Download PDB",
    pdb,
    "structure.pdb",
    mime="chemical/x-pdb",
    use_container_width=True,
)
with st.container(border=True):
    components.html(viewer_html(pdb, style, color), height=VIEWER_HEIGHT)
st.caption("Drag to rotate, scroll to zoom, right-drag to move.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Residues", len(one_letter_sequence(pdb)))
m2.metric("Violations", len(report["violations"]))
m3.metric("Ramachandran favored", f"{report['rama_favored_pct']:.1f}%")
m4.metric("Rotamer outliers", f"{report['rotamer_outlier_pct']:.1f}%")

tab_validation, tab_nmr, tab_reproduce = st.tabs(["Validation", "NMR data", "Reproduce"])

with tab_validation:
    if report["violations"]:
        st.error(f"{len(report['violations'])} validation violation(s).")
        for item in report["violations"]:
            st.markdown(f"- {item}")
    else:
        st.success("No validation violations.")
    if report["warnings"]:
        with st.expander(f"Notes ({len(report['warnings'])})"):
            st.caption(
                "Notes don't fail validation: close contacts and sequence observations. "
                "See the [validation guide](https://elkins-lab.github.io/synth-pdb/) for "
                "what each check means."
            )
            for item in report["warnings"]:
                st.markdown(f"- {item}")
    st.caption(
        f"Ramachandran outliers: {report['rama_outlier_pct']:.1f}% (MolProbity Top8000 contours)."
    )

with tab_nmr:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**Chemical shifts**")
        st.caption("Predicted backbone and Cβ shifts (ppm).")
        shift_csv, shift_rows = chemical_shift_csv(pdb)
        st.dataframe(
            list(csv.DictReader(io.StringIO(shift_csv))),
            height=300,
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            f"Download shifts CSV ({shift_rows} residues)",
            shift_csv,
            "chemical_shifts.csv",
            mime="text/csv",
        )
    with right:
        st.markdown("**NOE distance restraints**")
        cutoff = st.slider(
            "Proton-pair cutoff (Å)",
            3.0,
            6.0,
            5.0,
            0.5,
            help="Every proton pair closer than this becomes a restraint.",
        )
        nef_text, restraint_count = noe_nef(pdb, one_letter_sequence(pdb), cutoff)
        st.metric("Restraints", restraint_count)
        st.download_button("Download NEF file", nef_text, "restraints.nef", mime="text/plain")
        st.caption(
            "NEF (NMR Exchange Format) is read by CYANA, XPLOR-NIH, ARIA and CcpNmr. "
            "From the command line, add `--gen-nef --noe-cutoff` to the command in the "
            "**Reproduce** tab."
        )

with tab_reproduce:
    st.markdown("Run this to rebuild the same coordinates on your own machine:")
    st.code(settings.cli_command(), language="bash")
    st.caption("Install with `pip install synth-pdb`; add `openmm` for minimization.")
