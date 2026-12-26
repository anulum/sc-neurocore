# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestDispatch from former test_adc_to_spike_kernel.py

"""The choice of the backend that encodes ADC samples, on this host and on one without any accelerator."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import numpy.testing as npt
import numpy.typing as nptyping
import pytest
from sc_neurocore.sensors import (
    adc_to_spike_kernel as kernel,
)
from sc_neurocore.sensors.adc_to_spike_kernel import (
    adc_to_spike_windows,
    adc_to_spike_windows_q,
    available_backends,
)
from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter
from tools.host_limits import time_limit

_AUTOMATIC = """
import json, sys
from sc_neurocore.sensors import adc_to_spike_kernel as kernel

chosen = sys.argv[1] if len(sys.argv) > 1 else "auto"
result = kernel.adc_to_spike_windows(range(0, 1 << 16, 1 << 11), backend=chosen)
print(json.dumps({"status": kernel.available_backends(), "codes": result.window_values_q.tolist()}))
"""

_BY_NAME = """
import json
from sc_neurocore.sensors import adc_to_spike_kernel as kernel

refusals = {}
for name in ("rust", "julia", "go", "mojo"):
    try:
        kernel.adc_to_spike_windows([0] * 8, backend=name)
    except ImportError as refusal:
        refusals[name] = str(refusal)
print(json.dumps(refusals))
"""


class TestDispatch:
    """Backend dispatch and availability."""

    @staticmethod
    def _samples() -> nptyping.NDArray[np.int64]:
        rng = np.random.default_rng(5)
        return rng.integers(0, 1 << 16, size=8 * 20, dtype=np.int64)

    def test_explicit_python_backend(self) -> None:
        """Explicit Python dispatch returns the bit-true floor result."""
        samples = self._samples()
        ref = adc_to_spike_windows_q(samples)
        out = adc_to_spike_windows(samples, backend="python")
        npt.assert_array_equal(out.window_values_q, ref.window_values_q)

    def test_auto_backend_matches_python(self) -> None:
        """Automatic dispatch preserves all public result arrays exactly."""
        samples = self._samples()
        ref = adc_to_spike_windows_q(samples)
        out = adc_to_spike_windows(samples, backend="auto")
        npt.assert_array_equal(out.window_values_q, ref.window_values_q)
        npt.assert_array_equal(out.spike_counts, ref.spike_counts)
        npt.assert_array_equal(out.polarities, ref.polarities)

    def test_unknown_backend_rejected(self) -> None:
        """Unknown backend names fail closed instead of silently using Python."""
        with pytest.raises(ValueError, match="unknown backend"):
            adc_to_spike_windows([1 << 15] * 8, backend="cuda")

    def test_available_backends_reports_python(self) -> None:
        """Backend probing always reports the Python floor and every known accelerator."""
        status = available_backends()
        assert status["python"] is True
        assert set(status) == set(kernel.FASTEST_FIRST_BACKENDS)


@pytest.fixture(scope="module")
def bare_host(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Lay out the package without built libraries, for an interpreter without the engine and juliacall."""
    root = tmp_path_factory.mktemp("bare-host")
    installation = linked_installation(
        root / "installed",
        real_files=[f"accel/{lane}/adc_to_spike/__init__.py" for lane in ("go", "mojo")],
        withheld=[f"accel/{lane}/adc_to_spike/libadc_to_spike.so" for lane in ("go", "mojo")],
    )
    withheld = ["sc-neurocore-engine", "juliacall"]
    return installation, reduced_interpreter(root / "environment", withheld=withheld)


def test_a_bare_host_encodes_with_the_python_floor(bare_host: tuple[Path, Path]) -> None:
    """Without an accelerator the automatic choice still returns the exact result."""
    installation, interpreter = bare_host
    answer = run_in_installation(installation, _AUTOMATIC, interpreter=interpreter)
    assert answer["status"] == {name: name == "python" for name in kernel.FASTEST_FIRST_BACKENDS}
    floor = adc_to_spike_windows_q(range(0, 1 << 16, 1 << 11))
    assert answer["codes"] == floor.window_values_q.tolist()


def test_a_bare_host_names_what_each_backend_needs(bare_host: tuple[Path, Path]) -> None:
    """A backend that was asked for by name is never replaced by another one."""
    installation, interpreter = bare_host
    refusals = run_in_installation(installation, _BY_NAME, interpreter=interpreter)
    assert set(refusals) == {"rust", "julia", "go", "mojo"}
    assert "sc_neurocore_engine" in refusals["rust"]
    assert "install the `julia` extra" in refusals["julia"]
    for lane in ("go", "mojo"):
        folder = installation / "sc_neurocore/accel" / lane / "adc_to_spike"
        assert refusals[lane].startswith(
            f"libadc_to_spike.so is not built. Run: cd {folder} && {lane} build "
        )


@pytest.mark.parametrize("lane", ["go", "mojo"])
def test_the_named_command_builds_the_library(
    lane: str, bare_host: tuple[Path, Path], request: pytest.FixtureRequest
) -> None:
    """What the refusal tells the user to run makes the backend available."""
    if lane == "mojo":
        request.getfixturevalue("mojo_cli")
    elif shutil.which("go") is None:
        pytest.skip("the Go command is not installed")
    installation, interpreter = bare_host
    refusal = run_in_installation(installation, _BY_NAME, interpreter=interpreter)[lane]
    subprocess.run(
        refusal.partition(" Run: ")[2],
        shell=True,
        check=True,
        capture_output=True,
        timeout=time_limit(300),
    )
    answer = run_in_installation(installation, _AUTOMATIC, lane, interpreter=interpreter)
    assert answer["status"][lane] is True
    floor = adc_to_spike_windows_q(range(0, 1 << 16, 1 << 11))
    assert answer["codes"] == floor.window_values_q.tolist()
