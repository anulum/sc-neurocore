# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the start of an optional Julia kernel

"""A host without a working Julia has no Julia lane, and importing a wrapper starts nothing."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.accel.julia.kernel import JuliaKernel
from tests.julia_requirement import require_julia_package
from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter

_SOURCE = "accel/julia/adc_to_spike/adc_to_spike.jl"

_REFUSAL = """
import json, sys
import sc_neurocore.accel.julia.adc_to_spike as wrapper

started = "juliacall" in sys.modules
try:
    wrapper.adc_to_spike_windows([1] * 8, 16, 8, 8, 8, 1, 256)
except ImportError as refusal:
    print(json.dumps({"started": started, "refusal": str(refusal)}))
"""


def test_a_missing_source_is_named(tmp_path: Path) -> None:
    """The source is looked for before Julia is started."""
    kernel = JuliaKernel(tmp_path / "kernel.jl", "Kernel")
    with pytest.raises(FileNotFoundError, match=f"^kernel.jl is missing at {tmp_path}$"):
        kernel.require()


def test_a_host_without_juliacall_names_the_extra(tmp_path: Path) -> None:
    """The package that starts Julia is not installed."""
    answer = run_in_installation(
        linked_installation(tmp_path / "installed", real_files=["accel/julia/kernel.py"]),
        _REFUSAL,
        interpreter=reduced_interpreter(tmp_path / "environment", withheld=["juliacall"]),
    )
    assert answer == {
        "started": False,
        "refusal": "The Julia backend needs juliacall with a started Julia; install the `julia` extra",
    }


def test_a_julia_that_does_not_start_leaves_the_lane_unavailable(tmp_path: Path) -> None:
    """The executable that the settings name is not there."""
    require_julia_package()
    answer = run_in_installation(
        linked_installation(tmp_path / "installed", real_files=["accel/julia/kernel.py"]),
        _REFUSAL,
        environment={
            "PYTHON_JULIACALL_INIT": "yes",
            "PYTHON_JULIACALL_EXE": str(tmp_path / "absent-julia"),
            "PYTHON_JULIACALL_PROJECT": str(tmp_path),
        },
    )
    assert answer == {
        "started": False,
        "refusal": "Julia did not start. Check the PYTHON_JULIACALL settings",
    }
