# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Container and hub bundle packaging contract tests

"""Verify Dockerfile, GPU Dockerfile and self-hosted hub bundle build alignment."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from sc_neurocore.hub.bundle import HubBundleConfig, write_hub_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_install_extras_case(dockerfile_text: str) -> str:
    """Extract the ``case "${INSTALL_EXTRAS}" ... esac`` shell block from ``deploy/Dockerfile``.

    Parameters
    ----------
    dockerfile_text : str
        Full text of ``deploy/Dockerfile``.

    Returns
    -------
    str
        Shell script block ready to evaluate under ``bash``.
    """
    match = re.search(
        r"RUN (case \"\$\{INSTALL_EXTRAS\}\" in .*?esac)",
        dockerfile_text,
        flags=re.DOTALL,
    )
    assert match is not None, "Could not locate INSTALL_EXTRAS case block in deploy/Dockerfile"
    return match.group(1).replace("\\\n", "\n")


def _run_install_extras_case(case_block: str, extras: str) -> subprocess.CompletedProcess[str]:
    """Run the extracted ``INSTALL_EXTRAS`` case block with a recording ``pip`` function."""
    script = f'pip() {{ printf "PIP:%s\\n" "$*"; }}\n{case_block}\n'
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        env={"INSTALL_EXTRAS": extras, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )


def test_hub_bundle_install_extras_matches_dockerfile_and_locked_requirements(
    tmp_path: Path,
) -> None:
    """The generated hub Compose ``INSTALL_EXTRAS`` must succeed in ``deploy/Dockerfile``."""
    paths = write_hub_bundle(tmp_path, HubBundleConfig())
    compose_doc = yaml.safe_load(paths["compose"].read_text(encoding="utf-8"))
    hub_extras = compose_doc["x-hub-build"]["args"]["INSTALL_EXTRAS"]
    assert isinstance(hub_extras, str)

    dockerfile_text = (REPO_ROOT / "deploy" / "Dockerfile").read_text(encoding="utf-8")
    case_block = _extract_install_extras_case(dockerfile_text)

    hub_result = _run_install_extras_case(case_block, hub_extras)
    assert hub_result.returncode == 0, hub_result.stderr
    assert "-r requirements/hub.txt" in hub_result.stdout

    for accepted, expected_req in (
        ("", ""),
        ("core", ""),
        ("hdl", "-r requirements/hdl.txt"),
        ("hub", "-r requirements/hub.txt"),
        ("studio", "-r requirements/hub.txt"),
        ("studio,nir", "-r requirements/hub.txt"),
        ("nir,studio", "-r requirements/hub.txt"),
    ):
        proc = _run_install_extras_case(case_block, accepted)
        assert proc.returncode == 0, f"Expected {accepted!r} to succeed: {proc.stderr}"
        if expected_req:
            assert expected_req in proc.stdout
        else:
            assert proc.stdout == ""

    for rejected in ("unknown", "studio;id", "../etc", "studio,hdl"):
        proc = _run_install_extras_case(case_block, rejected)
        assert proc.returncode == 64, f"Expected {rejected!r} to exit 64, got {proc.returncode}"

    hub_lock = (REPO_ROOT / "requirements" / "hub.txt").read_text(encoding="utf-8")
    for package in ("fastapi", "uvicorn", "nir", "h5py"):
        assert re.search(rf"(?m)^{package}(?:\[[^\]]+\])?==", hub_lock) is not None


@pytest.mark.parametrize("name", ["Dockerfile", "Dockerfile.gpu"])
def test_both_images_take_rust_from_the_checked_installer(name: str) -> None:
    """Each image runs the script that checks rustup and reads the version from the manifest.

    Parameters
    ----------
    name : str
        The container file below ``deploy``.
    """
    lines = (REPO_ROOT / "deploy" / name).read_text(encoding="utf-8").splitlines()
    folder = "/opt/rust-setup"
    copied = f"COPY tools/install_container_rust.sh tools/toolchain_manifest.toml {folder}/tools/"
    started = f"RUN bash {folder}/tools/install_container_rust.sh {folder}"
    first_build = next(i for i, line in enumerate(lines) if "maturin build" in line)
    assert lines.index(copied) < lines.index(started) < first_build
    ignored = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert not {"tools", "tools/", "*.toml", "*.sh"} & set(ignored)


def test_gpu_dockerfile_copies_required_build_inputs_and_pins_toolchains() -> None:
    """``deploy/Dockerfile.gpu`` must copy wheel-build inputs and pin maturin and pip."""
    dockerfile_gpu = (REPO_ROOT / "deploy" / "Dockerfile.gpu").read_text(encoding="utf-8")

    assert "maturin build --release --locked --interpreter python3" in dockerfile_gpu
    assert (
        "cmake" in dockerfile_gpu and "clang" in dockerfile_gpu and "libclang-dev" in dockerfile_gpu
    )
    assert "CMAKE_POLICY_VERSION_MINIMUM=3.5" in dockerfile_gpu

    assert 'pip install --no-cache-dir ".[gpu]"' not in dockerfile_gpu
    build_at = dockerfile_gpu.index("RUN python -m build --wheel --no-isolation")
    assert dockerfile_gpu.index("COPY requirements/build.txt ./requirements/build.txt") < build_at
    assert (
        dockerfile_gpu.index("COPY requirements/runtime.txt ./requirements/runtime.txt") < build_at
    )
    assert dockerfile_gpu.index("COPY docs/api/models/ ./docs/api/models/") < build_at

    copy_bench_line = next(
        (line for line in dockerfile_gpu.splitlines() if "./benchmarks/" in line),
        None,
    )
    assert copy_bench_line is not None
    assert dockerfile_gpu.index(copy_bench_line) < build_at
    for bench_file in (
        "benchmarks/bench_ann_to_snn_replay.py",
        "benchmarks/_ann_to_snn_replay_profiles.py",
        "benchmarks/_ann_to_snn_replay_measurement.py",
    ):
        assert bench_file in copy_bench_line

    assert "--require-hashes -r requirements/build.txt" in dockerfile_gpu
    assert "--require-hashes -r requirements/runtime.txt" in dockerfile_gpu
    assert "python -m installer" in dockerfile_gpu
    assert re.search(r"ARG CUPY_VERSION=\d+\.\d+\.\d+", dockerfile_gpu) is not None


def _locked_pins(path: Path) -> dict[str, str]:
    """Return each ``name==version`` pin of a hash-locked requirements file.

    Parameters
    ----------
    path : Path
        A requirements file written by ``uv pip compile`` or ``pip-compile``.

    Returns
    -------
    dict[str, str]
        The pinned version by lower-case distribution name.
    """
    pins: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Za-z0-9_.-]+)==([^\s\\;]+)", line)
        if match is not None:
            pins[match.group(1).lower()] = match.group(2)
    return pins


def test_gpu_dockerfile_installs_cupy_only_from_its_hash_lock() -> None:
    """``deploy/Dockerfile.gpu`` takes CuPy from ``requirements/gpu-cupy.txt`` by hash.

    The lock's CuPy is the Dockerfile's ``CUPY_VERSION`` and its NumPy is the runtime
    lock's, so installing CuPy cannot move the runtime's NumPy, and every pin carries
    a hash.
    """
    dockerfile_gpu = (REPO_ROOT / "deploy" / "Dockerfile.gpu").read_text(encoding="utf-8")
    lock_path = REPO_ROOT / "requirements" / "gpu-cupy.txt"
    install = "--require-hashes --only-binary=:all: -r requirements/gpu-cupy.txt"

    assert install in dockerfile_gpu
    assert '"cupy-cuda12x==${CUPY_VERSION}"' not in dockerfile_gpu
    copy_at = dockerfile_gpu.index("COPY requirements/gpu-cupy.txt ./requirements/gpu-cupy.txt")
    assert copy_at < dockerfile_gpu.index(install)
    assert dockerfile_gpu.index(install) < dockerfile_gpu.index("m.version('cupy-cuda12x')")

    version = re.search(r"ARG CUPY_VERSION=(\d+\.\d+\.\d+)", dockerfile_gpu)
    assert version is not None
    lock = _locked_pins(lock_path)
    runtime = _locked_pins(REPO_ROOT / "requirements" / "runtime.txt")
    assert lock["cupy-cuda12x"] == version.group(1)
    assert lock["numpy"] == runtime["numpy"]

    blocks = re.split(r"\n(?=[A-Za-z0-9_.-]+==)", lock_path.read_text(encoding="utf-8"))
    pinned = [block for block in blocks if re.match(r"^[A-Za-z0-9_.-]+==", block)]
    assert len(pinned) == len(lock)
    assert all("--hash=sha256:" in block for block in pinned)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"image": "sc-neurocore:local\n    privileged: true"},
        {"image": "sc-neurocore:local\rbad"},
        {"image": "sc-neurocore:local bad"},
        {"studio_port": True},
        {"studio_port": False},
        {"cache_dir": "cache:/etc:rw"},
        {"models_dir": "models\n  - /:/host"},
        {"state_dir": "state:ro"},
        {"benchmarks_dir": "bench\rbad"},
        {"identity_file": "id\nfile.json"},
        {"compose_name": "compose\n.yml"},
        {"dependency_mirror_dirs": ("mirrors/wheelhouse:rw",)},
    ],
)
def test_hub_bundle_config_rejects_yaml_and_volume_injection_and_bool_ports(
    kwargs: dict[str, Any],
) -> None:
    """``HubBundleConfig`` must refuse control characters, whitespace in image, colons in paths and bool ports."""
    with pytest.raises(ValueError):
        HubBundleConfig(**kwargs)


def test_hub_bundle_config_accepts_valid_operator_hostname() -> None:
    """Valid DNS hostnames remain accepted alongside loopback and IP literals."""
    cfg = HubBundleConfig(bind_host="studio.internal")
    assert cfg.bind_host == "studio.internal"
