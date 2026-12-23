# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native doctor and local quantum CI admission contracts

"""Keep stochastic_doctor_core builds and hash-locked quantum simulators admitted in CI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from packaging.markers import Marker, default_environment

from tools.ci_workflow_inventory import ci_job
from tools.security_scan.python_dependency_profiles import (
    REQUIRED_PROFILES,
    read_dependency_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
QUANTUM_PROFILE = "requirements/ci-quantum.txt"
EXPECTED_QUANTUM_VERSIONS = {
    "qiskit": "2.6.3",
    "qiskit-aer": "0.18.4",
    "pennylane": "0.45.1",
}
CI_PYTHON_MINORS = ("3.14", "3.15")


def _step_by_name(job: dict[str, Any], name: str) -> dict[str, Any]:
    """Return one named workflow step from ``job``."""
    for step in job["steps"]:
        if isinstance(step, dict) and step.get("name") == name:
            return step
    raise AssertionError(f"Expected step {name!r} in workflow job")


def test_main_ci_test_job_installs_hash_locked_quantum_simulators() -> None:
    """Admit hash-locked local CPU quantum SDKs in the main sharded test job."""
    job = ci_job("test")
    step = _step_by_name(job, "Install package")
    lines = [line.strip() for line in str(step["run"]).splitlines()]

    torch_lock = "python -m pip install --require-hashes --only-binary :all: -r requirements/ci-torch-cpu.txt"
    dev_install = "python tools/ci_install_dev.py"
    quantum_lock = (
        "python -m pip install --require-hashes --only-binary :all: -r requirements/ci-quantum.txt"
    )
    quantum_check = [
        'python -c "',
        "import qiskit, qiskit_aer, pennylane",
        "assert qiskit.__version__ == '2.6.3'",
        "assert qiskit_aer.__version__ == '0.18.4'",
        "assert pennylane.__version__ == '0.45.1'",
        '"',
    ]

    assert lines.index(torch_lock) < lines.index(dev_install) < lines.index(quantum_lock)
    start = lines.index("import qiskit, qiskit_aer, pennylane") - 1
    assert start > lines.index(quantum_lock)
    assert lines[start : start + len(quantum_check)] == quantum_check


def test_main_ci_test_job_builds_and_verifies_stochastic_doctor_core() -> None:
    """Build crates/stochastic_doctor_core locked and expose both Python import paths."""
    job = ci_job("test")
    step = _step_by_name(job, "Build stochastic_doctor_core PyO3 extension")
    run_text = str(step["run"])

    assert (
        "cargo build --release --locked --manifest-path crates/stochastic_doctor_core/Cargo.toml"
        in run_text
    )
    assert "src/sc_neurocore/stochastic_doctor/stochastic_doctor_core${EXT_SUFFIX}" in run_text
    assert "${PLATLIB}/stochastic_doctor_core${EXT_SUFFIX}" in run_text
    assert (
        'python -c "\n'
        "import stochastic_doctor_core\n"
        "from sc_neurocore.stochastic_doctor import stochastic_doctor_core as pkg\n"
        'assert pkg is not None\n"'
    ) in run_text
    assert (REPO_ROOT / "crates" / "stochastic_doctor_core" / "Cargo.lock").is_file()


def test_quantum_ci_profile_is_enrolled_in_locked_dependency_audit() -> None:
    """Keep requirements/ci-quantum.txt audited alongside every other maintained lock."""
    assert QUANTUM_PROFILE in REQUIRED_PROFILES
    profile = read_dependency_profile(REPO_ROOT, QUANTUM_PROFILE)
    assert profile.dependencies
    assert all(dependency.hashes for dependency in profile.dependencies)


@pytest.mark.parametrize("python_minor", CI_PYTHON_MINORS)
def test_quantum_ci_profile_is_consistent_across_all_ci_python_versions(
    python_minor: str,
) -> None:
    """Resolve exact quantum pins with zero conflicts against co-installed CI locks."""
    environment = {key: str(value) for key, value in default_environment().items()}
    environment.update(
        python_version=python_minor,
        python_full_version=f"{python_minor}.0",
        platform_system="Linux",
        sys_platform="linux",
        os_name="posix",
    )

    co_installed = (
        QUANTUM_PROFILE,
        "requirements/ci-dev.txt",
        "requirements/ci-torch-cpu.txt",
        "requirements/security-scanners.txt",
    )
    selected: dict[str, set[str]] = {}
    quantum_active: dict[str, set[str]] = {}
    for profile_path in co_installed:
        profile = read_dependency_profile(REPO_ROOT, profile_path)
        for dependency in profile.dependencies:
            if dependency.marker is None or Marker(dependency.marker).evaluate(environment):
                selected.setdefault(dependency.name, set()).add(dependency.version)
                if profile_path == QUANTUM_PROFILE:
                    quantum_active.setdefault(dependency.name, set()).add(dependency.version)

    conflicts = {name: versions for name, versions in selected.items() if len(versions) > 1}
    assert conflicts == {}
    for package_name, expected_version in EXPECTED_QUANTUM_VERSIONS.items():
        assert quantum_active.get(package_name) == {expected_version}
