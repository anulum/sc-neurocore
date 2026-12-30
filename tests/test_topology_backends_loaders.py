# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (loaders) from former test_topology_backends.py

"""The parity tests of the topology backends collect on a host without Julia."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from tools.host_limits import time_limit


def test_parity_module_collects_without_a_julia_runtime() -> None:
    """Collecting the backend parity tests never needs an initialised bridge.

    The run that collects every test without asking for Julia leaves JuliaCall
    uninitialised; the parity module decides its Julia skip at collection time.
    """
    repo_root = Path(__file__).resolve().parents[1]
    env = {key: value for key, value in os.environ.items() if key != "SC_NEUROCORE_REQUIRE_JULIA"}
    env["PYTHON_JULIACALL_INIT"] = "no"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/test_topology_backends_backend_parity.py",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=time_limit(300),
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test_julia_parity" in result.stdout
