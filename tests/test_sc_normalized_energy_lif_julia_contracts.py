# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — contracts of the Julia kernel of the normalised energy model

"""Run the Julia tests that lie beside the kernel of the normalised energy model."""

from __future__ import annotations

import subprocess
from pathlib import Path

import sc_neurocore.accel
from tests.julia_runtimes import require_julia_runtime
from tools.host_limits import time_limit


def test_the_julia_contracts_hold() -> None:
    """The kernel refuses an invalid state or drive and a state out of range without a change."""
    julia = Path(sc_neurocore.accel.__file__).parent / "julia"
    contracts = julia / "tests/sc_normalized_energy_lif_contracts.jl"
    result = subprocess.run(
        [require_julia_runtime("1.11"), "--startup-file=no", "--check-bounds=yes", contracts],
        capture_output=True,
        text=True,
        timeout=time_limit(300),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "state and empty-batch validity" in result.stdout
    assert "refused transitions" in result.stdout
