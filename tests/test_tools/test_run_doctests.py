# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Every documentation example of the package runs in CI, none skipped without a reason

"""``tools/run_doctests.py`` runs every package example, and CI requires it.

The runner finds every tracked package module with a ``>>>`` prompt, refuses a ``+SKIP`` that does
not name the optional framework it waits for, and passes the modules to ``pytest --doctest-modules``.
The ``doctests`` job of ``ci.yml`` runs it and the ``build`` gate requires that job.
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import yaml

from tools import run_doctests

ROOT = Path(__file__).resolve().parents[2]


def test_the_runner_finds_every_example_module() -> None:
    """The found set is exactly the tracked package modules with a prompt."""
    found = run_doctests.example_modules()
    grep = subprocess.run(
        ["git", "grep", "-lE", r"^\s*>>> ", "--", "src/*.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert found == sorted(grep)
    assert "src/sc_neurocore/nir_bridge/__init__.py" in found
    assert "src/sc_neurocore/debug/tracer.py" in found


def test_only_named_optional_framework_examples_skip() -> None:
    """In the package, every ``+SKIP`` belongs to a module named with its optional framework."""
    found = run_doctests.example_modules()
    assert run_doctests.unexplained_skips(found) == []
    for path, framework in run_doctests.OPTIONAL_FRAMEWORK_EXAMPLES.items():
        text = (ROOT / path).read_text(encoding="utf-8")
        assert run_doctests.SKIP.search(text), path
        assert f"import {framework}" in text, (path, framework)


def test_an_unexplained_skip_is_refused(tmp_path: Path) -> None:
    """A module that skips an example without a named framework is reported.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Holds the module.
    """
    module = tmp_path / "src" / "pkg" / "example.py"
    module.parent.mkdir(parents=True)
    module.write_text('"""Doc.\n\n>>> 1 + 1  # doctest: +SKIP\n2\n"""\n', encoding="utf-8")
    assert run_doctests.unexplained_skips(["src/pkg/example.py"], root=tmp_path) == [
        "src/pkg/example.py"
    ]


def test_ci_runs_the_examples_and_the_build_gate_requires_them() -> None:
    """The job installs the frameworks the examples use, runs the runner and gates the build."""
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    steps = jobs["doctests"]["steps"]
    runs = "\n".join(step.get("run", "") for step in steps)
    assert "requirements/ci-torch-cpu.txt" in runs and "python tools/ci_install_dev.py" in runs
    assert steps[-1]["run"] == "python tools/run_doctests.py"
    assert "doctests" in jobs["build"]["needs"]
