# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed resource and dependency boundary tests

"""Exercise install-profile audit reports and CLI admission boundaries."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.studio_linked_installation import changed_installation
from tools.host_limits import time_limit


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_tool() -> Any:
    tool_path = _repo_root() / "tools" / "install_profile_audit.py"
    spec = importlib.util.spec_from_file_location("install_profile_audit", tool_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _project_version(tool: Any) -> str:
    pyproject = (_repo_root() / "pyproject.toml").read_text(encoding="utf-8")
    version = tool.tomllib.loads(pyproject)["project"]["version"]
    assert isinstance(version, str)
    return version


def test_install_profile_audit_reports_trimmed_base_boundary() -> None:
    """Base dependencies and declared installed adapters pass the public audit."""
    tool = _load_tool()

    report = tool.build_install_profile_audit(_repo_root())

    assert report["schema_version"] == tool.INSTALL_PROFILE_AUDIT_SCHEMA_VERSION
    assert report["project"]["name"] == "sc-neurocore"
    # An exhaustive list, so adding a base dependency fails here and forces the
    # judgement that it belongs in the wheel. ``tomli-w`` does: the shipped
    # ``UniversalNeuron.to_toml`` imports it.
    assert report["base_dependencies"] == [
        "numpy>=2.3.2",
        "scipy>=1.16.1",
        "defusedxml>=0.7.1",
        "tomli-w>=1.0",
        "typing-extensions>=4.0,<5",
    ]
    assert report["heavy_dependencies_in_base"] == []
    assert report["polyglot_research_sources_in_wheel"] == []
    assert report["missing_polyglot_runtime_patterns"] == []
    assert report["empty_polyglot_runtime_patterns"] == []
    assert "accel/julia/datasets/shd_cli.jl" in report["polyglot_runtime_files"]
    assert "accel/go/conversion/cshared/main.go" in report["polyglot_runtime_files"]
    assert "accel/mojo/kernels/qcfs.mojo" in report["polyglot_runtime_files"]
    assert {
        "accel/julia/neurons/adaptive_threshold_if.jl",
        "accel/go/adaptive_threshold_if/adaptive_threshold_if.go",
        "accel/go/adaptive_threshold_if/abi.h",
        "accel/mojo/kernels/adaptive_threshold_if.mojo",
        "accel/mojo/adaptive_threshold_if/adaptive_threshold_if.mojo",
    } <= set(report["polyglot_runtime_files"])
    assert "full" in report["optional_extras"]
    assert "license" in report["optional_extras"]
    assert report["offline_hardware_profile"] == {
        "profile": "hdl-offline",
        "pip_install": 'pip install "sc-neurocore[hdl]"',
        "docker_build_arg": "INSTALL_EXTRAS=hdl",
        "vivado_required_for_baseline": False,
        "static_primitive_pattern": "hdl/primitives/*.v",
        "expected_static_primitives": [
            "hdl/primitives/sc_bitstream_encoder.v",
            "hdl/primitives/sc_bitstream_synapse.v",
            "hdl/primitives/sc_dense_layer_core.v",
            "hdl/primitives/sc_dense_matrix_layer.v",
            "hdl/primitives/sc_dotproduct_to_current.v",
            "hdl/primitives/sc_firing_rate_bank.v",
            "hdl/primitives/sc_lif_neuron.v",
            "hdl/primitives/sc_dcls_layer_core.v",
            "hdl/primitives/sc_dcls_tent_kernel.v",
            "hdl/primitives/sc_dcls_axonal_delay.v",
            "hdl/primitives/sc_graph_forward.v",
            "hdl/primitives/sc_softmax_attention.v",
            "hdl/primitives/sc_kuramoto_step.v",
        ],
        "missing_static_primitives": [],
        "conda_run_dependencies_expected": [
            "python >=3.14",
            "numpy >=2.3.2",
            "scipy >=1.16.1",
            "defusedxml >=0.7.1",
            "tomli-w >=1.0",
            "typing-extensions >=4.0,<5",
        ],
        "conda_run_dependencies_recorded": [
            "python >=3.14",
            "numpy >=2.3.2",
            "scipy >=1.16.1",
            "defusedxml >=0.7.1",
            "tomli-w >=1.0",
            "typing-extensions >=4.0,<5",
        ],
        "conda_run_dependencies_missing": [],
        "conda_run_dependencies_unexpected": [],
        "conda_recipe_aligned": True,
        "docker_wheel_build_covers_static_primitives": True,
        "hub_dependency_mirrors": ["mirrors/wheelhouse", "mirrors/huggingface"],
        "hub_air_gapped_contract": {
            "requires_local_dependency_mirrors": True,
            "dependency_mirror_dirs": ["mirrors/wheelhouse", "mirrors/huggingface"],
        },
        "hub_offline_mirror_gate": True,
    }
    assert report["passed"] is True


def test_conda_recipe_tracks_base_install_contract() -> None:
    """The offline recipe preserves base dependencies and HDL resource checks."""
    tool = _load_tool()

    recipe = tool._read_conda_recipe(_repo_root())

    assert recipe["version"] == _project_version(tool)
    assert recipe["run_dependencies"] == [
        "python >=3.14",
        "numpy >=2.3.2",
        "scipy >=1.16.1",
        "defusedxml >=0.7.1",
        "tomli-w >=1.0",
        "typing-extensions >=4.0,<5",
    ]
    assert "sc_neurocore.hdl.resources" in recipe["test_imports"]
    assert any("list_baseline_primitive_rtl" in command for command in recipe["test_commands"])


def test_install_profile_audit_cli_writes_json(tmp_path: Path) -> None:
    """The real audit CLI writes JSON without claiming a measured installation."""
    output = tmp_path / "install_profile_audit.json"
    result = subprocess.run(
        [
            sys.executable,
            str(_repo_root() / "tools" / "install_profile_audit.py"),
            "--repo",
            str(_repo_root()),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=time_limit(20),
        check=False,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["install_measurement"] == {"measured": False}


def _measured_install(tmp_path: Path, source: Path) -> dict[str, Any]:
    """Run the audit with its install measurement where pip has no index to ask.

    pip cannot obtain the build tools there, so the installation fails. The new environment still finds ``source``, its
    dependencies and the metadata of a plotting library through ``PYTHONPATH``, and assertions are switched off in it.
    """
    library = tmp_path / "library"
    metadata = library / "matplotlib-0.0.1.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: matplotlib\nVersion: 0.0.1\n", encoding="utf-8"
    )
    for name in ("numpy", "scipy", "defusedxml", "tomli_w", "typing_extensions"):
        spec = importlib.util.find_spec(name)
        assert spec is not None and spec.origin is not None, name
        module = Path(spec.origin)
        module = module.parent if module.name == "__init__.py" else module
        for entry in (module, module.with_name(f"{name}.libs")):
            if entry.exists():
                (library / entry.name).symlink_to(entry)
    output = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            str(_repo_root() / "tools/install_profile_audit.py"),
            *("--repo", str(_repo_root()), "--measure-install", "--output", str(output)),
        ],
        capture_output=True,
        text=True,
        timeout=time_limit(300),
        check=False,
        env={
            **os.environ,
            "PIP_CONFIG_FILE": os.devnull,
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PIP_NO_INDEX": "1",
            "PYTHONOPTIMIZE": "1",
            "PYTHONPATH": os.pathsep.join([str(source), str(library)]),
        },
    )
    assert result.returncode == 1, result.stdout + result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["passed"] is False
    measurement: dict[str, Any] = report["install_measurement"]
    return measurement


def test_install_measurement_uses_base_install_and_records_diagnostics(tmp_path: Path) -> None:
    """A failed installation keeps the end of what pip said and does not hide the other findings."""
    measurement = _measured_install(tmp_path, _repo_root() / "src")
    assert measurement["command"] == "python -m pip install <repo>"
    assert measurement["install_returncode"] != 0
    assert any("setuptools" in line for line in measurement["install_stderr_tail"])
    assert 0 < len(measurement["install_stderr_tail"]) <= 12
    assert measurement["smoke_returncode"] == 0, measurement["smoke_stderr_tail"]
    version, export_count = measurement["smoke_stdout"]
    assert version == _project_version(_load_tool())
    assert int(export_count) > 0
    packages = {
        package["name"]: package["version"] for package in measurement["installed_packages"]
    }
    assert "pip" in packages
    assert packages["matplotlib"] == "0.0.1"
    assert measurement["installed_package_count"] == len(measurement["installed_packages"])
    assert measurement["heavy_optional_packages_installed"] == ["matplotlib"]
    assert measurement["passed"] is False


def test_the_smoke_refuses_an_impossible_spike_without_assertions(tmp_path: Path) -> None:
    """A model that answers neither zero nor one fails the smoke although assertions are off."""
    fault = "MATNeuron.step = lambda self, current: 7\n"
    source = changed_installation(tmp_path / "damaged", "neurons/models/mat.py", fault)
    measurement = _measured_install(tmp_path, source)
    assert measurement["smoke_returncode"] == 1
    assert measurement["smoke_stdout"] == []
    assert measurement["smoke_stderr_tail"][-1] == "RuntimeError: Invalid MAT spike: 7"
    assert len(measurement["smoke_stderr_tail"]) <= 12


def test_conda_run_list_is_derived_from_project_metadata() -> None:
    """The expected recipe follows ``pyproject.toml``, not a copy of the recipe."""
    tool = _load_tool()

    derived = tool.conda_run_dependencies(
        ">=3.10",
        [
            "numpy>=1.24",
            "tomli>=2.0; python_version < '3.11'",
            "tomli-w>=1.0",
        ],
    )

    assert derived == (
        "python >=3.10",
        "numpy >=1.24",
        "tomli >=2.0  # [py<311]",
        "tomli-w >=1.0",
    )


def test_conda_run_list_rejects_a_marker_with_no_selector() -> None:
    """A marker conda cannot express is reported, never dropped from the recipe."""
    tool = _load_tool()

    with pytest.raises(tool.InstallProfileAuditError, match="no conda selector equivalent"):
        tool.conda_run_dependencies(">=3.10", ["torch>=2.0; platform_system == 'Linux'"])


def test_conda_run_list_rejects_an_unparsable_requirement() -> None:
    """A requirement the audit cannot read stops the audit rather than the row."""
    tool = _load_tool()

    with pytest.raises(tool.InstallProfileAuditError, match="Cannot parse base requirement"):
        tool.conda_run_dependencies(">=3.10", ["<<broken>>"])


def _repo_overlay(destination: Path, *, replace: str | None = None) -> Path:
    """Mirror the repository with symlinks, giving ``conda/`` a real copy.

    The audit reads several trees, so the overlay links them rather than
    copying; only the directory under test is materialised, which keeps the
    fault injection to one file.
    """
    source = _repo_root()
    destination.mkdir()
    for entry in source.iterdir():
        if entry.name == "conda":
            continue
        (destination / entry.name).symlink_to(entry)
    shutil.copytree(source / "conda", destination / "conda")
    if replace is not None:
        recipe = destination / "conda" / "meta.yaml"
        recipe.write_text(recipe.read_text(encoding="utf-8").replace(replace, ""), encoding="utf-8")
    return destination


def test_a_base_dependency_absent_from_the_recipe_breaks_alignment(tmp_path: Path) -> None:
    """Restore the fault this unit fixed and confirm the gate names the missing row."""
    tool = _load_tool()
    repo = _repo_overlay(tmp_path / "repo", replace="    - tomli-w >=1.0\n")

    report = tool.build_install_profile_audit(repo)
    profile = report["offline_hardware_profile"]

    assert profile["conda_run_dependencies_missing"] == ["tomli-w >=1.0"]
    assert profile["conda_run_dependencies_unexpected"] == []
    assert profile["conda_recipe_aligned"] is False
    assert report["passed"] is False


def test_committed_audit_report_matches_a_fresh_derivation() -> None:
    """The recorded report is a derivation, so drift from the metadata is a defect.

    Every field the audit records is computed from committed files — the report
    carries ``install_measurement.measured == False`` — so nothing here depends
    on the machine that ran it. Without this binding the artefact had already
    fallen a base dependency behind ``pyproject.toml``.
    """
    tool = _load_tool()
    artifact = _repo_root() / "benchmarks" / "results" / "install_profile_audit.json"

    recorded = json.loads(artifact.read_text(encoding="utf-8"))
    fresh = tool.build_install_profile_audit(_repo_root())

    assert recorded["install_measurement"] == {"measured": False}
    assert recorded == fresh


@pytest.mark.parametrize(
    "pattern",
    ["accel/julia/neurons/*.jl", "accel/go/**/*.go", "accel/mojo/kernels/*.mojo"],
)
def test_audit_cli_refuses_research_and_broadened_runtime_patterns(
    tmp_path: Path, pattern: str
) -> None:
    """Real metadata cannot extend the installed native boundary to model research."""
    repo = _repo_overlay(tmp_path / "repo")
    metadata = repo / "pyproject.toml"
    text = metadata.read_text(encoding="utf-8")
    metadata.unlink()
    metadata.write_text(
        text.replace('  "juliapkg.json",', f'  "juliapkg.json",\n  "{pattern}",'),
        encoding="utf-8",
    )
    output = tmp_path / "audit.json"
    result = subprocess.run(
        [
            sys.executable,
            str(_repo_root() / "tools/install_profile_audit.py"),
            "--repo",
            str(repo),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=time_limit(20),
        check=False,
    )
    assert result.returncode == 1, result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["polyglot_research_sources_in_wheel"] == [pattern]
    assert report["missing_polyglot_runtime_patterns"] == []


@pytest.mark.parametrize(
    "pattern",
    [
        "accel/julia/datasets/*.jl",
        "accel/julia/neurons/adaptive_threshold_if.jl",
        "accel/go/adaptive_threshold_if/*.go",
        "accel/go/adaptive_threshold_if/abi.h",
        "accel/mojo/kernels/adaptive_threshold_if.mojo",
        "accel/mojo/adaptive_threshold_if/*.mojo",
    ],
)
def test_audit_cli_refuses_a_removed_runtime_pattern(tmp_path: Path, pattern: str) -> None:
    """Removing a required installed adapter pattern makes the real CLI refuse."""
    repo = _repo_overlay(tmp_path / "repo")
    metadata = repo / "pyproject.toml"
    text = metadata.read_text(encoding="utf-8")
    metadata.unlink()
    metadata.write_text(text.replace(f'  "{pattern}",\n', ""), encoding="utf-8")
    output = tmp_path / "audit.json"
    result = subprocess.run(
        [
            sys.executable,
            str(_repo_root() / "tools/install_profile_audit.py"),
            "--repo",
            str(repo),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=time_limit(20),
        check=False,
    )
    assert result.returncode == 1, result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["missing_polyglot_runtime_patterns"] == [pattern]
    assert report["passed"] is False


def test_audit_cli_refuses_missing_packaged_runtime_files(tmp_path: Path) -> None:
    """An actual absent Julia dataset directory fails even with intact metadata."""
    repo = _repo_overlay(tmp_path / "repo")
    # Materialise only ancestors of the directory being removed; other source
    # paths stay linked to the real checkout without changing its files.
    for relative, omitted in [
        ("src", "sc_neurocore"),
        ("src/sc_neurocore", "accel"),
        ("src/sc_neurocore/accel", "julia"),
        ("src/sc_neurocore/accel/julia", "datasets"),
    ]:
        target = repo / relative
        if target.is_symlink():
            target.unlink()
        target.mkdir(exist_ok=True)
        for entry in (_repo_root() / relative).iterdir():
            if entry.name != omitted:
                (target / entry.name).symlink_to(entry)
    output = tmp_path / "audit.json"
    result = subprocess.run(
        [
            sys.executable,
            str(_repo_root() / "tools/install_profile_audit.py"),
            "--repo",
            str(repo),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=time_limit(20),
        check=False,
    )
    assert result.returncode == 1, result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["empty_polyglot_runtime_patterns"] == ["accel/julia/datasets/*.jl"]
    assert report["passed"] is False
