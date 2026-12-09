# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Every built distribution is checked before it is installed

"""The CI build checks the distributions' schema, metadata, contents and manylinux promise.

``validate-pyproject``, ``twine check --strict`` and ``check-wheel-contents`` (with the two declared
top-level packages) run on the built sdist and wheels, and ``tools/check_manylinux_tag.py`` refuses
an engine wheel whose manylinux tag promises an older glibc than its symbols need.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tomllib
from typing import Any

import pytest
import yaml

from tools import check_manylinux_tag as check

ROOT = Path(__file__).resolve().parents[2]
WHEEL = "dist/sc_neurocore_engine-4.3.0-cp312-cp312-manylinux_2_39_x86_64.whl"
GOOD: dict[str, Any] = {
    "pure": False,
    "overall_tag": "manylinux_2_39_x86_64",
    "unsupported_isa": False,
    "external_libs": {},
}


def test_a_wheel_that_keeps_its_tag_passes() -> None:
    """The measured tag equals or is older than the claimed one."""
    assert check.platform_tags(WHEEL) == ["manylinux_2_39_x86_64"]
    assert check.problems(WHEEL, GOOD) == []
    newer = WHEEL.replace("manylinux_2_39", "manylinux_2_40")
    assert check.problems(newer, GOOD) == []


@pytest.mark.parametrize(
    ("wheel", "audit", "fragment"),
    [
        (WHEEL.replace("manylinux_2_39", "manylinux_2_17"), GOOD, "promises less"),
        (WHEEL, {**GOOD, "overall_tag": "linux_x86_64"}, "not with a manylinux tag"),
        (
            WHEEL,
            {**GOOD, "external_libs": {"libfoo.so.1": "/usr/lib/libfoo.so.1"}},
            "outside the manylinux",
        ),
        (WHEEL, {**GOOD, "unsupported_isa": True}, "instruction-set"),
        (WHEEL, {**GOOD, "pure": True}, "pure-Python"),
        (WHEEL.replace("manylinux_2_39_x86_64", "linux_x86_64"), GOOD, "not a manylinux tag"),
        (WHEEL.replace("x86_64.whl", "aarch64.whl"), GOOD, "promises less"),
    ],
)
def test_a_broken_promise_is_refused(wheel: str, audit: dict[str, Any], fragment: str) -> None:
    """An older claimed glibc, a plain linux tag, foreign libraries or a wrong architecture fail.

    Parameters
    ----------
    wheel : str
        The wheel name.
    audit : dict of str to Any
        The auditwheel report.
    fragment : str
        Text the problem message carries.
    """
    assert any(fragment in problem for problem in check.problems(wheel, audit))


def test_main_runs_auditwheel_per_wheel() -> None:
    """The CLI audits every wheel and fails when one breaks its promise."""

    def run(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        assert command[:3] == ["auditwheel", "show", "--json"]
        report = GOOD if "manylinux_2_39" in command[3] else {**GOOD, "overall_tag": "linux_x86_64"}
        return subprocess.CompletedProcess(command, 0, json.dumps(report), "")

    assert check.main([WHEEL], run=run) == 0
    assert check.main([WHEEL, WHEEL.replace("2_39", "2_41")], run=run) == 1
    assert check.main([], run=run) == 2


def test_ci_checks_the_distributions_before_the_smoke_install() -> None:
    """The build job runs every check on the built files, before it installs them."""
    steps = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"][
        "build"
    ]["steps"]
    names = [step.get("name") for step in steps]
    checks = steps[names.index("Check the distributions' metadata, contents and platform tag")][
        "run"
    ]
    assert names.index(
        "Check the distributions' metadata, contents and platform tag"
    ) < names.index("Smoke test")
    for command in (
        "python -m pip install --require-hashes -r requirements/packaging-check.txt",
        "validate-pyproject pyproject.toml",
        "twine check --strict dist/*",
        "check-wheel-contents dist/sc_neurocore-*.whl",
        "check-wheel-contents --toplevel sc_neurocore_engine dist/sc_neurocore_engine-*.whl",
        "python tools/check_manylinux_tag.py dist/sc_neurocore_engine-*.whl",
    ):
        assert command in checks, command


def test_the_wheel_declares_exactly_its_two_top_level_packages() -> None:
    """check-wheel-contents refuses any top-level entry beyond the package and its SCPN namespace."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["tool"]["check-wheel-contents"]["toplevel"] == ["sc_neurocore", "scpn_neurocore"]
    for package in ("sc_neurocore", "scpn_neurocore"):
        assert (ROOT / "src" / package / "__init__.py").is_file(), package
