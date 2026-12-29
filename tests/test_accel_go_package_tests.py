# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the Go packages' own tests

"""Run the tests that Go packages carry beside their source, with the race detector."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tools.host_limits import time_limit

GO = Path(__file__).resolve().parents[1] / "src/sc_neurocore/accel/go"


@pytest.mark.parametrize(
    ("module", "package"),
    [
        (".", "./conversion/cshared"),
        (".", "./internal/buffers"),
        ("services/hil_debugger", "."),
    ],
)
def test_the_tests_of_a_go_package_pass(module: str, package: str) -> None:
    """Every case of the package runs, and none reports a race.

    Parameters
    ----------
    module : str
        Folder of the Go module.
    package : str
        The package in it.
    """
    result = subprocess.run(
        ["go", "test", "-race", "-count=1", package],
        cwd=GO / module,
        capture_output=True,
        check=False,
        text=True,
        timeout=time_limit(900),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "no test files" not in result.stdout
