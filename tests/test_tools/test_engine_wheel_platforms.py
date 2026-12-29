# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The Linux engine wheels are built and tested against glibc 2.28

"""Hold the build of the Linux engine wheels to its container, its locked tools and its own test."""

from __future__ import annotations

from pathlib import Path
import platform
import re
import shutil
import subprocess
import tomllib
from typing import Any

import pytest
import yaml

from tools.engine_wheel_smoke import EXPECTED_SPIKES, main, problem, spike_steps
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/install_container_rust.sh"


def _build() -> dict[str, Any]:
    """Return the build settings of the Linux wheels."""
    text = (ROOT / "tools/cibuildwheel.toml").read_text("utf-8")
    settings: dict[str, Any] = tomllib.loads(text)["tool"]["cibuildwheel"]
    return settings


def _jobs() -> dict[str, Any]:
    """Return the jobs of the wheel workflow."""
    text = (ROOT / ".github/workflows/v3-wheels.yml").read_text("utf-8")
    jobs: dict[str, Any] = yaml.safe_load(text)["jobs"]
    return jobs


def test_both_architectures_are_built_against_glibc_2_28() -> None:
    """Each architecture has the same container, and both supported interpreters are built."""
    build = _build()
    images = {key: value for key, value in build["linux"].items() if key.endswith("-image")}
    assert images == {
        "manylinux-x86_64-image": "manylinux_2_28",
        "manylinux-aarch64-image": "manylinux_2_28",
    }
    minors = tomllib.loads((ROOT / "tools/toolchain_manifest.toml").read_text("utf-8"))["python"]
    assert build["build"] == [f"cp{minor.replace('.', '')}-*" for minor in minors["wheel_minors"]]


def test_nothing_is_installed_in_the_container_without_a_digest() -> None:
    """Maturin and the test packages come from hash-locked files, and no build is isolated."""
    build = _build()
    assert build["build-frontend"] == {"name": "build", "args": ["--no-isolation"]}
    for step, lock in (("before-build", "maturin"), ("before-test", "wheels-test")):
        assert (
            f"pip install --require-hashes -r {{project}}/requirements/{lock}.txt" in (build[step])
        )
    assert "--locked" in build["environment"]["MATURIN_PEP517_ARGS"]
    assert build["before-all"] == "bash {project}/tools/install_container_rust.sh {project}"


def test_the_workflow_builds_each_architecture_on_its_own_runner() -> None:
    """The hash-locked builder runs with these settings, and its tags are compared with the symbols."""
    job = _jobs()["build-linux-wheels"]
    assert job["strategy"]["matrix"]["target"] == [
        {"runner": "ubuntu-24.04", "artifact": "ubuntu-24.04"},
        {"runner": "ubuntu-24.04-arm", "artifact": "linux-arm64"},
    ]
    runs = [step.get("run", "") for step in job["steps"]]
    (built,) = [i for i, run in enumerate(runs) if "python -m cibuildwheel" in run]
    assert "install --require-hashes -r requirements/cibuildwheel.txt" in runs[built]
    assert "--config-file tools/cibuildwheel.toml --output-dir dist bridge" in runs[built]
    (compared,) = [i for i, run in enumerate(runs) if "tools/check_manylinux_tag.py" in run]
    assert built < compared


def test_every_wheel_that_is_tested_later_has_a_job_that_builds_it() -> None:
    """The names under which the test job looks for its wheels are the names of the uploads."""
    jobs = _jobs()
    tested = jobs["test-wheels"]
    assert tested["needs"] == ["build-wheels", "build-linux-wheels"]
    built = {
        f"wheel-{os_name}-py{version}"
        for os_name in jobs["build-wheels"]["strategy"]["matrix"]["os"]
        for version in jobs["build-wheels"]["strategy"]["matrix"]["python-version"]
    }
    for step in jobs["build-linux-wheels"]["steps"]:
        name = step.get("with", {}).get("name", "")
        for target in jobs["build-linux-wheels"]["strategy"]["matrix"]["target"]:
            built.add(name.replace("${{ matrix.target.artifact }}", target["artifact"]))
    matrix = tested["strategy"]["matrix"]
    wanted = {f"wheel-{o}-py{v}" for o in matrix["os"] for v in matrix["python-version"]}
    assert wanted < built


def _install(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Run the installation of Rust and return what it did."""
    bash = shutil.which("bash")
    assert bash is not None
    return subprocess.run(
        [bash, str(SCRIPT), *arguments],
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(600),
    )


@pytest.mark.skipif(platform.system() != "Linux", reason="the script runs in a Linux container")
def test_rust_is_not_installed_without_a_version(tmp_path: Path) -> None:
    """Without a project, or with a manifest that names no Rust, nothing is downloaded."""
    assert "usage: install_container_rust.sh PROJECT" in _install().stderr
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/toolchain_manifest.toml").write_text('[go]\nstable = "1.2.3"\n', "utf-8")
    done = _install(str(tmp_path))
    assert done.returncode == 1
    assert "sets no stable Rust" in done.stderr or "no reviewed rustup" in done.stderr


def test_rustup_has_a_digest_for_each_architecture() -> None:
    """The two containers get two different reviewed files."""
    digests = dict(re.findall(r"^  (\w+)\) digest=([0-9a-f]{64}) ;;$", SCRIPT.read_text(), re.M))
    assert digests.keys() == {"x86_64", "aarch64"}
    assert len(set(digests.values())) == 2
    assert "sha256sum --check --strict" in SCRIPT.read_text("utf-8")


def test_the_installed_engine_passes_its_short_check(capsys: pytest.CaptureFixture[str]) -> None:
    """The engine of this environment has the version of the checkout and fires as computed."""
    assert main() == 0
    assert "engine-wheel-smoke:" in capsys.readouterr().out


def test_another_version_or_another_result_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A wheel of another version fails, and so does one whose neuron fires at other steps."""
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.0.1"\n', "utf-8")
    assert main(tmp_path) == 1
    assert "is installed, not 0.0.1" in capsys.readouterr().err
    version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    assert problem(version, EXPECTED_SPIKES) is None
    silent = spike_steps(leak=20, gain=256, current=0, steps=20)
    assert problem(version, silent) == f"spikes at [], not at {EXPECTED_SPIKES}"
