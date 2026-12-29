# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Optional-extra CI contract tests

"""Keep every optional-extra CI lane explicit in the workflow and in the public dependency docs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple, cast

from tools.ci_workflow_inventory import ci_job


ENGINE_WHEEL = "test-engine-wheel-py3.14.11"


class OptionalCiLane(NamedTuple):
    """Expected optional-extra CI matrix lane."""

    name: str
    install_extra: str
    requirements: str
    apt_packages: str
    test_selector: str


OPTIONAL_CI_LANES = (
    OptionalCiLane(
        name="annealing",
        install_extra=".[dev,annealing]",
        requirements="requirements/ci-annealing.txt",
        apt_packages="",
        test_selector="tests/test_bridges/test_quantum_annealing_neal_parity.py",
    ),
    OptionalCiLane(
        name="onnx-protobuf",
        install_extra=".[dev]",
        requirements="requirements/ci-dev.txt",
        apt_packages="",
        test_selector="tests/test_export/test_onnx_exporter_protobuf_graph.py",
    ),
    OptionalCiLane(
        name="mpi",
        install_extra=".[dev,mpi]",
        requirements="requirements/ci-mpi.txt",
        apt_packages="libopenmpi-dev openmpi-bin",
        test_selector="tests/test_mpi_runner_real.py tests/test_mpi_driver_real.py",
    ),
    OptionalCiLane(
        name="quantum-cognition",
        install_extra=".[quantum-cognition]",
        requirements="requirements/ci-quantum-cognition.txt",
        apt_packages="",
        test_selector="tests/test_quantum_cognition_ibm_client.py",
    ),
    OptionalCiLane(
        name="jax",
        install_extra=".[jax]",
        requirements="requirements/ci-jax.txt",
        apt_packages="",
        test_selector=(
            "tests/test_jax_*.py tests/test_accel/test_jax_custom_vjp.py "
            "tests/test_brunel_translator_v15_jax.py"
        ),
    ),
)


def _repo_root() -> Path:
    """Return the repository root containing CI and docs."""
    return Path(__file__).resolve().parents[2]


def _job_run_text(job: dict[str, Any]) -> str:
    """Return all shell snippets from a GitHub Actions job."""
    return "\n".join(
        step["run"] for step in job["steps"] if isinstance(step, dict) and "run" in step
    )


def _optional_matrix_rows() -> dict[str, dict[str, str]]:
    """Return the optional-extra CI matrix rows keyed by lane name."""
    job = ci_job("test-optional-extras")
    include = cast(list[dict[str, str]], job["strategy"]["matrix"]["include"])
    return {row["name"]: row for row in include}


def test_optics_extra_ci_job_installs_profile_and_runs_selector() -> None:
    """Ensure the gdsfactory-gated optics path has explicit CI coverage."""
    job = ci_job("test-optics-extra")
    run_text = _job_run_text(job)

    assert job["runs-on"] == "ubuntu-24.04"
    assert job["env"]["PYTHONPATH"] == "src:."
    assert "python tools/ci_install_editable_only.py" in run_text
    assert "python -m pip install --require-hashes -r requirements/ci-optics.txt" in run_text
    assert "python -m pytest tests/test_optics -q -rs" in run_text


def test_optics_job_compares_with_the_engine_of_the_same_run() -> None:
    """The crosstalk tests need the engine, and the workflow never lets them skip it."""
    job = ci_job("test-optics-extra")
    names = [step.get("name") for step in job["steps"]]
    fetched = next(s for s in job["steps"] if s.get("with", {}).get("name") == ENGINE_WHEEL)

    assert job["needs"] == ["test-engine-wheels"]
    assert fetched["with"]["path"] == "${{ runner.temp }}/engine-wheel"
    installed = names.index("Install the matching engine for the crosstalk")
    assert names.index(fetched["name"]) < installed
    assert installed < names.index("Run optics tests with gdsfactory")
    assert "pip install --no-deps engine-wheel/" in job["steps"][installed]["run"]


def test_optional_extra_ci_matrix_runs_import_skipped_selectors() -> None:
    """Ensure import-skipped optional surfaces have explicit CI lanes."""
    job = ci_job("test-optional-extras")
    run_text = _job_run_text(job)
    rows = _optional_matrix_rows()

    assert job["runs-on"] == "ubuntu-24.04"
    assert job["env"]["PYTHONPATH"] == "src:."
    assert job["strategy"]["fail-fast"] is False
    assert "python tools/ci_install_editable_only.py" in run_text
    assert 'python -m pip install --require-hashes -r "${{ matrix.requirements }}"' in run_text
    assert "python -m coverage run -m pytest ${{ matrix.test_selector }} -q -rs" in run_text
    assert "sudo apt-get install -y -qq ${{ matrix.apt_packages }}" in run_text

    for lane in OPTIONAL_CI_LANES:
        assert rows[lane.name]["requirements"] == lane.requirements
        assert rows[lane.name]["apt_packages"] == lane.apt_packages
        assert rows[lane.name]["test_selector"] == lane.test_selector


def test_optics_extra_ci_boundary_is_documented() -> None:
    """Keep the optional-dependency matrix synchronized with the CI lane."""
    matrix_text = (_repo_root() / "docs" / "guides" / "optional_dependency_matrix.md").read_text(
        encoding="utf-8"
    )
    install_profiles = (_repo_root() / "docs" / "guides" / "install_profiles.md").read_text(
        encoding="utf-8"
    )

    assert "test-optics-extra" in matrix_text
    assert ".[dev,optics]" in matrix_text
    assert "tests/test_optics -q -rs" in matrix_text
    assert 'pip install "sc-neurocore[optics]"' in install_profiles


def test_optional_extra_ci_matrix_is_documented() -> None:
    """Keep optional-extra CI lanes synchronized with public dependency docs."""
    matrix_text = (_repo_root() / "docs" / "guides" / "optional_dependency_matrix.md").read_text(
        encoding="utf-8"
    )

    for lane in OPTIONAL_CI_LANES:
        assert f"test-optional-extras ({lane.name})" in matrix_text
        assert lane.install_extra in matrix_text
        assert f"{lane.test_selector} -q -rs" in matrix_text
