# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestDispatch from former test_dcls_tent_kernel.py

"""Focused suite: TestDispatch from former test_dcls_tent_kernel.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
from sc_neurocore.scpn import (
    dcls_tent_kernel as kernel,
)
from sc_neurocore.scpn.dcls_tent_kernel import (
    available_backends,
    dcls_max_forward_batch,
    dcls_max_forward_batch_q88,
)
from tests.studio_linked_installation import linked_installation
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter


class TestDispatch:
    """Backend dispatch and availability."""

    @staticmethod
    def _workload() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        rng = np.random.default_rng(3)
        n_channels, n_taps = 32, 16
        spikes = (rng.random(n_channels * n_taps) < 0.5).astype(np.uint8)
        weights = rng.integers(-2048, 2048, n_channels * n_taps, dtype=np.int16)
        centres = rng.integers(-128, 2048, n_channels, dtype=np.int16)
        sigmas = rng.integers(1, 2048, n_channels, dtype=np.int16)
        return spikes, weights, centres, sigmas, n_taps

    def test_explicit_python_backend(self) -> None:
        """The Python backend matches the reference."""
        spikes, weights, centres, sigmas, n_taps = self._workload()
        ref = dcls_max_forward_batch_q88(spikes, weights, centres, sigmas, n_taps)
        out = dcls_max_forward_batch(spikes, weights, centres, sigmas, n_taps, backend="python")
        npt.assert_array_equal(out.outputs_q88, ref.outputs_q88)

    def test_auto_backend_matches_python(self) -> None:
        """The automatic backend matches Python."""
        spikes, weights, centres, sigmas, n_taps = self._workload()
        ref = dcls_max_forward_batch_q88(spikes, weights, centres, sigmas, n_taps)
        out = dcls_max_forward_batch(spikes, weights, centres, sigmas, n_taps, backend="auto")
        npt.assert_array_equal(out.outputs_q88, ref.outputs_q88)
        npt.assert_array_equal(out.accumulators_q16_16, ref.accumulators_q16_16)

    def test_unknown_backend_rejected(self) -> None:
        """An unknown backend is rejected."""
        with pytest.raises(ValueError, match="unknown backend"):
            dcls_max_forward_batch([1], [256], [256], [512], 1, backend="cuda")

    def test_available_backends_reports_python(self) -> None:
        """Python is always reported available."""
        status = available_backends()
        assert status["python"] is True
        assert set(status) == set(kernel.FASTEST_FIRST_BACKENDS)


#: Prints which backends run and whether the automatic choice gives the reference's words.
WITHOUT_BACKENDS = """
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from sc_neurocore.scpn.dcls_tent_kernel import (
    available_backends, dcls_max_forward_batch, dcls_max_forward_batch_q88
)
rng = np.random.default_rng(3)
arguments = (
    rng.integers(0, 2, 512, dtype=np.uint8), rng.integers(-2048, 2048, 512, dtype=np.int16),
    rng.integers(-128, 2048, 32, dtype=np.int16), rng.integers(1, 2048, 32, dtype=np.int16), 16
)
chosen, reference = (
    run(*arguments) for run in (dcls_max_forward_batch, dcls_max_forward_batch_q88)
)
print(json.dumps({
    "status": available_backends(),
    "chosen": chosen.accumulators_q16_16.tolist(),
    "reference": reference.accumulators_q16_16.tolist(),
}))
"""


def test_without_a_compiled_backend_the_reference_answers(tmp_path: Path) -> None:
    """No engine and no Julia are installed, one library is not built and one is no library."""
    lanes = [f"accel/{name}/dcls_tent" for name in ("go", "mojo")]
    source = linked_installation(
        tmp_path / "package",
        real_files=[f"{lane}/__init__.py" for lane in lanes],
        withheld=[f"{lane}/libdcls_tent.so" for lane in lanes],
    )
    (source / "sc_neurocore" / lanes[0] / "libdcls_tent.so").write_text("no library")
    python = reduced_interpreter(
        tmp_path / "environment", withheld=["sc-neurocore-engine", "juliacall"]
    )
    answer = run_in_reduced_interpreter(python, WITHOUT_BACKENDS, str(source))
    assert answer["status"] == {
        "rust": False,
        "mojo": False,
        "julia": False,
        "go": False,
        "python": True,
    }
    assert answer["chosen"] == answer["reference"]
    assert len(set(answer["reference"])) > 16
