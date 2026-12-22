# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The lower bounds of the base dependencies are the versions CI tests

"""Hold ``pyproject.toml``, the lock of the oldest versions, its CI job and the guide to each other."""

from __future__ import annotations

from pathlib import Path
import re
import tomllib
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _lower_bounds(project_file: str) -> dict[str, Version]:
    """Return the lower bound of each base dependency a project file declares."""
    project = tomllib.loads((ROOT / project_file).read_text("utf-8"))["project"]
    bounds: dict[str, Version] = {}
    for text in project["dependencies"]:
        requirement = Requirement(text)
        lower = [Version(s.version) for s in requirement.specifier if s.operator == ">="]
        assert len(lower) == 1, f"{text} needs one lower bound"
        bounds[canonicalize_name(requirement.name)] = lower[0]
    return bounds


def _workflow() -> dict[str, Any]:
    """Return ``ci.yml``."""
    workflow: dict[str, Any] = yaml.safe_load(
        (ROOT / ".github/workflows/ci.yml").read_text("utf-8")
    )
    return workflow


def _job() -> dict[str, Any]:
    """Return the ``minimum-dependencies`` job of ``ci.yml``."""
    jobs = _workflow()["jobs"]
    assert "minimum-dependencies" in jobs["build"]["needs"]
    job: dict[str, Any] = jobs["minimum-dependencies"]
    return job


def test_the_lock_holds_exactly_the_lower_bounds() -> None:
    """Raising a bound without the lock, or the lock without the bound, fails here."""
    lock = (ROOT / "requirements/ci-minimum.txt").read_text("utf-8")
    pins: dict[str, Version] = {
        canonicalize_name(n): Version(v) for n, v in re.findall(r"(?m)^([\w.-]+)==(\S+)", lock)
    }
    bounds = _lower_bounds("pyproject.toml")
    assert {name: pins[name] for name in bounds} == bounds
    assert _lower_bounds("bridge/pyproject.toml") == {"numpy": bounds["numpy"]}


def test_ci_tests_the_base_package_on_that_lock_alone() -> None:
    """The job installs nothing else, runs existing tests, and the build waits for it."""
    runs = [step["run"] for step in _job()["steps"] if "run" in step]
    assert runs[0] == "python -m pip install --require-hashes -r requirements/ci-minimum.txt"
    assert len(runs) == 2
    selected = [word for word in runs[1].split() if word.startswith("tests/")]
    assert len(selected) >= 10
    for pattern in selected:
        assert list(ROOT.glob(pattern)), pattern


def test_the_job_requires_no_lane_that_it_does_not_install() -> None:
    """``ci.yml`` requires the engine and each language lane of its jobs; this one has none."""
    required = {name for name in _workflow()["env"] if name.startswith("SC_NEUROCORE_REQUIRE_")}
    assert "SC_NEUROCORE_REQUIRE_ENGINE" in required
    settings = _job()["steps"][-1]["env"]
    assert {name for name, value in settings.items() if value == "0"} == required


def test_the_guide_states_the_bounds() -> None:
    """The table of supported versions names each base dependency with its bound."""
    guide = (ROOT / "docs/guides/install_profiles.md").read_text("utf-8")
    table = guide[guide.index("## Supported versions") : guide.index("## Python 3.15")]
    stated = {n: Version(v) for n, v in re.findall(r"(?m)^\| `([\w-]+)` \| ([\d.]+) \|", table)}
    assert stated == _lower_bounds("pyproject.toml")
