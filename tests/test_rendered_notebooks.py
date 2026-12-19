"""Guard the contract behind the notebooks that the documentation site renders.

The docs site used to publish all 48 tutorials as bare source code, because
``mkdocs.yml`` sets ``execute: false`` and almost none of the notebooks carry
stored outputs. The fix is not to commit outputs -- base64 image payloads bloat
the repository and go stale against the code they document -- but to execute a
curated subset in the docs workflow's own throwaway checkout, immediately
before mkdocs runs.

That arrangement has three moving parts that must agree, and nothing in a
notebook or a workflow file makes the coupling visible to the next person who
edits one of them:

1. ``.github/rendered-notebooks.txt``  -- which notebooks get executed.
2. ``test_notebooks_colab.yml``        -- which notebooks are known to run.
3. ``mkdocs.yml`` / ``docs/tutorials`` -- which notebooks are published.

These tests fail loudly when the three drift apart. See issue #64.
"""

from __future__ import annotations

import fnmatch
import os
import re
import unittest

# A path token in a workflow file, e.g. examples/ml_loading/jax_handover.ipynb
# or the glob examples/ml_integration/*.ipynb.
NOTEBOOK_TOKEN = re.compile(r"examples/[\w./*-]+\.ipynb")

# An inline or whole-line YAML comment. Stripped before scanning for notebook
# paths, because test_notebooks_colab.yml documents its *exclusions* in comments
# (mlx_handover, protein_quality_assessment). Counting a notebook as executed
# because its name appears in the comment explaining why it is skipped would
# invert the very check this file exists to make.
YAML_COMMENT = re.compile(r"(?:^|\s)#.*$", re.MULTILINE)


class TestRenderedNotebooks(unittest.TestCase):
    """The rendered-notebook list must stay in step with CI and with the nav."""

    def setUp(self) -> None:
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.list_path = os.path.join(self.base_dir, ".github", "rendered-notebooks.txt")
        self.docs_workflow = os.path.join(self.base_dir, ".github", "workflows", "docs.yml")
        self.test_workflow = os.path.join(
            self.base_dir, ".github", "workflows", "test_notebooks_colab.yml"
        )
        self.mkdocs_path = os.path.join(self.base_dir, "mkdocs.yml")

    # ---------------------------------------------------------------- helpers

    def _read(self, path: str) -> str:
        with open(path, encoding="utf-8") as handle:
            return handle.read()

    def _rendered(self) -> list[str]:
        """The notebook paths listed for rendering, comments and blanks dropped.

        Kept deliberately identical to the shell in the docs workflow
        (``grep -vE '^[[:space:]]*(#|$)'``) so the test cannot pass on a list
        the workflow would read differently.
        """
        lines = self._read(self.list_path).splitlines()
        return [
            line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")
        ]

    def _executed_patterns(self) -> list[str]:
        """Notebook paths and globs that test_notebooks_colab.yml executes."""
        body = YAML_COMMENT.sub("", self._read(self.test_workflow))
        return NOTEBOOK_TOKEN.findall(body)

    # ------------------------------------------------------------- the checks

    def test_list_is_not_empty(self) -> None:
        """A silently emptied list would make the docs job a no-op that passes."""
        self.assertGreater(len(self._rendered()), 0, "No notebooks listed for rendering")

    def test_listed_notebooks_exist(self) -> None:
        """A renamed or deleted notebook must not linger in the list.

        nbconvert exits non-zero on a missing file, so this would otherwise be
        found only when a deploy failed.
        """
        for notebook in self._rendered():
            with self.subTest(notebook=notebook):
                self.assertTrue(
                    os.path.isfile(os.path.join(self.base_dir, notebook)),
                    f"{notebook} is listed for rendering but does not exist",
                )

    def test_no_duplicate_entries(self) -> None:
        """Executing the same notebook twice wastes minutes on an already slow job."""
        rendered = self._rendered()
        duplicates = {path for path in rendered if rendered.count(path) > 1}
        self.assertEqual(set(), duplicates, f"Listed more than once: {sorted(duplicates)}")

    def test_rendered_notebooks_are_executed_in_ci(self) -> None:
        """Every rendered notebook must also be executed by the notebook workflow.

        This is the rule the list file states: a notebook earns rendered output
        by being run in CI. Without it the docs could publish a tutorial that no
        job has executed, and a breakage would surface as a failed deploy on
        master rather than as a failed check on the pull request that caused it.
        """
        patterns = self._executed_patterns()
        self.assertGreater(len(patterns), 0, "Found no notebook paths in the test workflow")

        for notebook in self._rendered():
            with self.subTest(notebook=notebook):
                matched = any(fnmatch.fnmatch(notebook, pattern) for pattern in patterns)
                self.assertTrue(
                    matched,
                    f"{notebook} is rendered on the docs site but is not executed by "
                    f"test_notebooks_colab.yml. Add it there first, or remove it from "
                    f".github/rendered-notebooks.txt.",
                )

    def test_rendered_notebooks_are_published(self) -> None:
        """Executing a notebook the site does not publish costs time and renders nothing.

        mkdocs serves ``docs/tutorials/<name>.ipynb``, which is a symlink to the
        ``examples/`` copy. Both the symlink and a nav entry must be present for
        the executed outputs to reach a reader.
        """
        mkdocs = self._read(self.mkdocs_path)
        for notebook in self._rendered():
            stem = os.path.basename(notebook)
            with self.subTest(notebook=notebook):
                link = os.path.join(self.base_dir, "docs", "tutorials", stem)
                self.assertTrue(
                    os.path.islink(link),
                    f"docs/tutorials/{stem} is not a symlink, so {notebook} would be "
                    f"executed without being published",
                )
                self.assertIn(
                    f"tutorials/{stem}",
                    mkdocs,
                    f"{stem} has no mkdocs.yml nav entry, so executing it renders nothing",
                )

    def test_known_unrunnable_notebooks_are_excluded(self) -> None:
        """Pin the exclusions whose reasons are documented, so they stay excluded.

        mlx_handover needs Apple Silicon (MLX is macOS-only) and cannot run on
        the Linux runner at all. protein_quality_assessment minimizes a
        53-residue protein and times out on shared CI CPUs. Either one added to
        the list would block every docs deploy.
        """
        rendered = set(self._rendered())
        for notebook in (
            "examples/ml_loading/mlx_handover.ipynb",
            "examples/interactive_tutorials/protein_quality_assessment.ipynb",
        ):
            with self.subTest(notebook=notebook):
                self.assertNotIn(
                    notebook,
                    rendered,
                    f"{notebook} cannot run in Linux CI; see the reasons in "
                    f".github/rendered-notebooks.txt",
                )

    def test_docs_workflow_consumes_the_list(self) -> None:
        """The list is only a source of truth while the workflow actually reads it.

        Renaming the file, or inlining the paths back into the YAML, would leave
        these tests passing against a file nothing uses.
        """
        workflow = self._read(self.docs_workflow)
        self.assertIn(
            ".github/rendered-notebooks.txt",
            workflow,
            "docs.yml no longer reads .github/rendered-notebooks.txt",
        )
        self.assertIn(
            "--inplace",
            workflow,
            "docs.yml no longer executes notebooks in place, so mkdocs will not see their outputs",
        )

    def test_docs_execution_blanks_the_ci_variable(self) -> None:
        """The docs job must execute notebooks with CI blank.

        GitHub Actions sets CI=true for every step, and six of the rendered
        tutorials branch on it:

            fig.show(renderer="json" if os.getenv("CI") else None)
            IN_CI = bool(os.getenv("CI"));  if not IN_CI: ...

        That branch exists so a test run cannot block on Plotly trying to open a
        browser window, and it suppresses the figures. Measured on
        folding_landscape.ipynb, executing with CI set yields no plotly output at
        all, against one interactive figure with it blank -- so rendering under
        CI publishes these tutorials with their charts missing, which is the
        problem the job exists to fix.
        """
        workflow = self._read(self.docs_workflow)
        execute_step = workflow.split("Execute rendered notebooks", 1)
        self.assertEqual(len(execute_step), 2, "docs.yml has no 'Execute rendered notebooks' step")
        self.assertRegex(
            execute_step[1].split("- name:", 1)[0],
            r"CI:\s*(\"\"|'')",
            "The docs execution step no longer blanks CI, so Plotly figures in the "
            "interactive tutorials would be suppressed on the published site",
        )

    def test_ci_branching_notebooks_are_tested_on_the_render_path(self) -> None:
        """Notebook CI must also exercise the branch the docs build takes.

        Every ordinary step of test_notebooks_colab.yml runs with the CI=true
        that GitHub Actions sets, so for the six tutorials that branch on it,
        those steps prove only the ``if IN_CI:`` path. The docs build blanks CI
        and runs the other one. Without a step covering that, the rule in
        .github/rendered-notebooks.txt would be a half-truth -- CI would prove a
        notebook runs, but not on the path the deploy uses, and a breakage would
        surface as a failed docs release rather than a failed check here.
        """
        workflow = self._read(self.test_workflow)

        # Find the step that blanks CI and read to the end of its block, rather
        # than searching the file as a whole: a mention of either thing in some
        # other step's comment must not satisfy this.
        blocks = re.split(r"\n    - name:", workflow)
        blanking = [b for b in blocks if re.search(r"CI:\s*(\"\"|'')", b)]
        self.assertEqual(
            1,
            len(blanking),
            "Expected exactly one step in test_notebooks_colab.yml to blank CI, "
            f"found {len(blanking)}. Without it, nothing exercises the branch the "
            "docs build takes.",
        )
        self.assertIn(
            ".github/rendered-notebooks.txt",
            blanking[0],
            "The CI-blank step does not derive its notebooks from the rendered "
            "list, so the two can drift apart",
        )

    def test_workflows_execute_on_the_same_python(self) -> None:
        """Both workflows must execute notebooks on the same interpreter.

        test_notebooks_colab.yml is the evidence that a notebook still runs, and
        that evidence only covers the docs build if the two use the same Python.
        On a mismatch, a notebook relying on a version-specific dependency could
        pass every pull-request check and then fail the deploy, which is exactly
        the failure mode the rendered-notebook list exists to prevent.
        """
        pattern = re.compile(r"python-version:\s*['\"]?([\d.]+)")
        versions = {}
        for label, path in (("docs", self.docs_workflow), ("notebooks", self.test_workflow)):
            found = pattern.findall(self._read(path))
            self.assertTrue(found, f"No python-version found in the {label} workflow")
            versions[label] = set(found)

        self.assertEqual(
            versions["docs"],
            versions["notebooks"],
            "docs.yml and test_notebooks_colab.yml disagree on the Python version, "
            "so notebooks are verified on one interpreter and rendered on another",
        )

    def test_mkdocs_does_not_execute_notebooks(self) -> None:
        """mkdocs-jupyter must keep execute: false.

        The whole design rests on outputs already being present by build time.
        Flipping this to true would make mkdocs execute all 48 notebooks itself,
        in an environment where requirements-docs.txt installs no scientific
        dependencies at all -- so every notebook would fail on its first
        ``import synth_pdb``, and ``--strict`` would turn that into a failed
        deploy.
        """
        mkdocs = self._read(self.mkdocs_path)
        self.assertRegex(
            mkdocs,
            r"execute:\s*false",
            "mkdocs-jupyter no longer sets execute: false",
        )
        self.assertNotRegex(
            mkdocs,
            r"execute:\s*true",
            "mkdocs-jupyter is set to execute notebooks during the build, which the "
            "docs environment cannot do",
        )


if __name__ == "__main__":
    unittest.main()
