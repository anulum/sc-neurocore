# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The second type checker runs in CI on the whole package

"""Hold the pyright job to its lock, its configuration and the environment mypy sees."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _jobs() -> dict[str, Any]:
    """Return the jobs of ``ci.yml``."""
    document = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text("utf-8"))
    jobs: dict[str, Any] = document["jobs"]
    return jobs


def _runs(job: dict[str, Any]) -> dict[str, str]:
    """Return the commands of a job by step name."""
    return {step.get("name", ""): step["run"] for step in job["steps"] if "run" in step}


def test_the_job_checks_the_whole_package_and_the_build_waits_for_it() -> None:
    """The step takes the locked tool and names the package root, and nothing softens a failure."""
    jobs = _jobs()
    job = jobs["pyright"]
    assert "pyright" in jobs["build"]["needs"]
    assert _runs(job)["pyright"] == "tools/pyright/node_modules/.bin/pyright src"
    assert not any(step.get("continue-on-error") for step in job["steps"])


def test_the_tool_is_installed_from_its_lock_without_scripts() -> None:
    """The lock pins the version the manifest names, with an integrity digest."""
    assert _runs(_jobs()["pyright"])["Install pyright"] == (
        "npm ci --prefix tools/pyright --ignore-scripts --no-audit --no-fund"
    )
    package = json.loads((ROOT / "tools/pyright/package.json").read_text("utf-8"))
    lock = json.loads((ROOT / "tools/pyright/package-lock.json").read_text("utf-8"))
    locked = lock["packages"]["node_modules/pyright"]
    assert package["devDependencies"] == {"pyright": locked["version"]}
    assert locked["integrity"].startswith("sha512-")


def test_pyright_sees_the_packages_mypy_sees_and_pytorch() -> None:
    """A missing package would turn its types into unknowns, and the checker would pass over them."""
    jobs = _jobs()
    shared, torch = _runs(jobs["pyright"])["Install the package's dependencies"].split("txt\npip ")
    assert f"{shared}txt".split() == _runs(jobs["lint"])["Install tools"].split()
    assert torch.split() == ["install", "--require-hashes", "-r", "requirements/ci-torch-cpu.txt"]


def test_the_configuration_reports_every_error_of_the_basic_mode() -> None:
    """A missing import is a warning, since many are optional; no other rule of the mode is changed."""
    settings = json.loads((ROOT / "pyrightconfig.json").read_text("utf-8"))
    assert settings["typeCheckingMode"] == "basic"
    assert "src" in settings["include"]
    assert {key: value for key, value in settings.items() if key.startswith("report")} == {
        "reportMissingImports": "warning"
    }


def test_no_file_of_the_package_is_left_out() -> None:
    """Every file under ``src`` is checked; an entry that leaves one out is refused."""
    settings = json.loads((ROOT / "pyrightconfig.json").read_text("utf-8"))
    assert {"ignore", "exclude"}.isdisjoint(settings)
