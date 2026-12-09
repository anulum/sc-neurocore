# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — deptry's configuration, its review and its CI job agree

"""Every deptry exception has a written verdict, and CI runs deptry in an environment of its own.

``[tool.deptry]`` in ``pyproject.toml`` maps distribution names to modules and lists the findings
that stand on purpose. ``docs/development/dependency_review.md`` gives the verdict behind each of
them. These tests hold the two to each other, hold the direct Studio imports to declared
dependencies, and hold the ``dependency-declarations`` job of ``ci.yml`` to the hash-locked deptry.
"""

from __future__ import annotations

from pathlib import Path
import re
import tomllib

import yaml

ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "docs/development/dependency_review.md"


def _project() -> dict[str, object]:
    """Return ``pyproject.toml`` as a mapping.

    Returns
    -------
    dict
        The parsed project file.
    """
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def _deptry() -> dict[str, object]:
    """Return the ``[tool.deptry]`` table.

    Returns
    -------
    dict
        deptry's configuration.
    """
    tool = _project()["tool"]
    assert isinstance(tool, dict)
    return tool["deptry"]


def _reviewed_names() -> set[str]:
    """Return every backticked name in the first column of the review's tables.

    Returns
    -------
    set of str
        Modules and distributions that have a verdict.
    """
    names: set[str] = set()
    for line in REVIEW.read_text(encoding="utf-8").splitlines():
        if line.startswith("| ") and not line.startswith("|---"):
            first_cell = line.split("|")[1]
            names.update(re.findall(r"`([^`]+)`", first_cell))
    return names


def _extra(name: str) -> list[str]:
    """Return the requirement strings of one optional-dependency extra.

    Parameters
    ----------
    name : str
        The extra.

    Returns
    -------
    list of str
        Its requirements.
    """
    project = _project()["project"]
    assert isinstance(project, dict)
    return project["optional-dependencies"][name]


def test_every_ignored_finding_has_a_verdict_in_the_review() -> None:
    """Each module or distribution an ignore list names appears in a review table."""
    ignores = _deptry()["per_rule_ignores"]
    assert isinstance(ignores, dict)
    assert set(ignores) <= {"DEP001", "DEP002", "DEP003", "DEP004"}
    missing = {name for names in ignores.values() for name in names} - _reviewed_names()
    assert missing == set()


def test_every_name_mapping_is_listed_in_the_review() -> None:
    """Each distribution whose import name differs is named in the review's first table."""
    mapped = set(_deptry()["package_module_name_map"])
    assert mapped - _reviewed_names() == set()


def test_development_extras_are_development_groups() -> None:
    """Tools in the development and documentation extras are never counted as unused."""
    assert _deptry()["optional_dependencies_dev_groups"] == ["dev", "dev-full", "docs"]
    assert _deptry()["known_first_party"] == ["sc_neurocore"]


def test_studio_declares_what_it_imports_directly() -> None:
    """Studio imports anyio, pydantic and starlette itself, so its extra declares them."""
    studio = {re.split(r"[<>=!~\[; ]", requirement)[0] for requirement in _extra("studio")}
    assert {"fastapi", "anyio", "pydantic", "starlette"} <= studio
    for extra in ("nir", "sonata"):
        assert any(requirement.startswith("h5py") for requirement in _extra(extra)), extra


def test_ci_runs_the_locked_deptry_alone_and_gates_the_build() -> None:
    """The job installs only the hash-locked deptry set, runs it on ``src`` and gates the build."""
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    job = jobs["dependency-declarations"]
    assert job["permissions"] == {"contents": "read"}
    assert job["steps"][0]["uses"].startswith("step-security/harden-runner@")
    runs = [str(step.get("run", "")) for step in job["steps"]]
    assert "python -m pip install --require-hashes -r requirements/deptry.txt" in runs
    assert "deptry src" in runs
    assert not any("pip install" in run and "deptry.txt" not in run for run in runs)
    assert "dependency-declarations" in jobs["build"]["needs"]
    lock = (ROOT / "requirements/deptry.txt").read_text(encoding="utf-8")
    assert "deptry==" in lock and "--hash=sha256:" in lock
