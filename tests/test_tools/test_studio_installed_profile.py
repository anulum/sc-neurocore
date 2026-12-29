# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Release checks for the two installed Studio interpreters

"""Exercise the installed profile command and both release entry points.

The release scripts also run this file under the wheel's interpreter. That
invocation checks real wheels whose filenames and package versions stay the
same, and refuses both ways of exchanging the two environments.
"""

from __future__ import annotations

import json
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[2]
COMMAND = ROOT / "tools/studio_installed_profile.py"
TIME_LIMIT = runpy.run_path(str(ROOT / "tools/host_limits.py"))["time_limit"]


def test_release_steps_require_both_profiles_before_verification() -> None:
    """Resolve both jobs' interpreter, output and Chromium selections in execution order."""
    for workflow, job, engine in (
        ("publish.yml", "build-python-dist", "dist-engine/*.whl"),
        ("release-build.yml", "build-and-verify", '"$RUNNER_TEMP"/studio-native-wheel/*.whl'),
    ):
        spec = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())
        steps = spec["jobs"][job]["steps"]
        prepare = next(step for step in steps if step.get("id") == "installed_profiles")
        commands = prepare["run"].replace("\\\n", "").splitlines()
        assert commands[0].split() == [
            "bash",
            ".github/scripts/prepare-installed-studio.sh",
            "dist/sc_neurocore-*.whl",
            engine,
        ]
        verify = next(
            step for step in steps if "verify-installed-journeys.ts" in step.get("run", "")
        )
        assert "sha256sum --strict --check" in verify["run"]
        assert verify["if"] == "always() && steps.installed_profiles.outcome == 'success'"
        assert not verify.get("continue-on-error")
        allocation = {
            "installed-chromium": ("installed", "base"),
            "installed-training-chromium": ("installed-training", "cpu"),
        }
        for step in steps:
            for line in step.get("run", "").splitlines():
                if "playwright test --config playwright.installed.config.ts" not in line:
                    continue
                assert steps.index(prepare) < steps.index(step) < steps.index(verify)
                assert not step.get("continue-on-error")
                environment, profile = allocation.pop(line.split("--project=")[1])
                assert step["env"]["SC_NEUROCORE_STUDIO_INSTALLED_PYTHON"].endswith(
                    f"/{environment}/bin/python"
                )
                assert step["env"]["SC_NEUROCORE_STUDIO_INSTALLED_TEST_ROOT"].endswith(
                    f"/installed-studio-browser/{profile}"
                )
        assert not allocation
        evidence = next(
            step for step in steps if step.get("with", {}).get("name") == "installed-studio-browser"
        )
        paths = {Path(line).name for line in evidence["with"]["path"].splitlines()}
        assert {
            "wheel.sha256",
            "inventory.json",
            "worker.json",
            "report.json",
            "playwright",
        } <= paths


def test_a_nonisolated_interpreter_cannot_produce_an_inventory(tmp_path: Path) -> None:
    """The actual CLI refuses a run that could import from the current directory."""
    attempt = subprocess.run(
        [sys.executable, COMMAND, "base", ROOT, ROOT],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=TIME_LIMIT(30),
        check=False,
    )
    assert attempt.returncode != 0 and not attempt.stdout
    assert "Use the installed Python with -I" in attempt.stderr


def _refused(python: Path, profile: str, core: Path, engine: Path, reason: str) -> None:
    """Run the same isolated command as the release step and require its specific refusal."""
    attempt = subprocess.run(
        [python, "-I", COMMAND, profile, core, engine],
        cwd=python.parent,
        text=True,
        capture_output=True,
        timeout=TIME_LIMIT(120),
        check=False,
    )
    assert attempt.returncode != 0 and not attempt.stdout, attempt.stdout
    assert reason in attempt.stderr, attempt.stderr


def check_release_installations(root: Path, core: Path, engine: Path) -> None:
    """Check both genuine installations against a wrong profile and a repacked archive.

    Parameters
    ----------
    root : Path
        Directory containing the base and CPU installations and the browser evidence.
    core : Path
        The exact Studio wheel supplied to pip.
    engine : Path
        The exact engine wheel supplied to pip.

    Raises
    ------
    AssertionError
        If the command accepts a swapped profile or a different archive.
    """
    for role, other, prefix, wheel in (
        ("base", "cpu", "installed", core),
        ("cpu", "base", "installed-training", engine),
    ):
        python = root / prefix / "bin/python"
        evidence = root / "installed-studio-browser" / role
        inventory = json.loads((evidence / "inventory.json").read_text())
        assert inventory["profile"] == role and inventory["interpreter"] == str(python)
        _refused(python, other, core, engine, "Unexpected PyTorch availability")
        with tempfile.TemporaryDirectory(dir=root) as temp:
            copy = Path(temp) / wheel.name
            shutil.copyfile(wheel, copy)
            with ZipFile(copy, "a") as archive:
                archive.comment = b"Same members, different archive"
            _refused(
                python,
                role,
                copy if role == "base" else core,
                copy if role == "cpu" else engine,
                "does not come from the supplied wheel",
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The release checks require assertions")
    check_release_installations(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
