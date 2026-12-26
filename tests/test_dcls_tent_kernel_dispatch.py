# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestDispatch from former test_dcls_tent_kernel.py

"""Focused suite: TestDispatch from former test_dcls_tent_kernel.py."""

from __future__ import annotations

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
from tests.bare_host import COMPILED_LANES, BareHost, bare_host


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


_AUTOMATIC = """
import json, sys
from sc_neurocore.scpn.dcls_tent_kernel import available_backends, dcls_max_forward_batch
backend = sys.argv[1] if len(sys.argv) > 1 else "auto"
result = dcls_max_forward_batch(
    [1, 1, 1, 0, 1, 0], [256, 128, -64, 256, 128, -64], [256, 256], [512, 512], 3, backend=backend
)
print(json.dumps({"status": available_backends(), "words": result.outputs_q88.tolist()}))
"""
_BY_NAME = """
import json
from sc_neurocore.scpn.dcls_tent_kernel import dcls_max_forward_batch
refusals = {}
for name in ("rust", "julia", "go", "mojo"):
    try:
        dcls_max_forward_batch([1], [256], [0], [512], 1, backend=name)
    except ImportError as error:
        refusals[name] = str(error)
print(json.dumps(refusals))
"""


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BareHost:
    """Lay out a host without the engine, juliacall and the compiled libraries."""
    return bare_host(tmp_path_factory.mktemp("bare-host"), "dcls_tent")


def test_without_a_compiled_backend_the_reference_answers(host: BareHost) -> None:
    """Without an accelerator the automatic choice still returns the exact result."""
    answer = host.run(_AUTOMATIC)
    assert answer["status"] == {name: name == "python" for name in kernel.FASTEST_FIRST_BACKENDS}
    assert answer["words"] == [224, 128]


def test_a_bare_host_names_what_each_backend_needs(host: BareHost) -> None:
    """A backend that was asked for by name is never replaced by another one."""
    refusals = host.run(_BY_NAME)
    assert set(refusals) == {"rust", "julia", *COMPILED_LANES}
    assert "sc_neurocore_engine" in refusals["rust"]
    assert "install the `julia` extra" in refusals["julia"]
    for lane in COMPILED_LANES:
        host.expect_the_command(lane, refusals[lane])


@pytest.mark.parametrize("lane", COMPILED_LANES)
def test_the_named_command_builds_the_library(lane: str, host: BareHost) -> None:
    """What the refusal tells the user to run makes the backend available."""
    host.build(lane, host.run(_BY_NAME)[lane])
    answer = host.run(_AUTOMATIC, lane)
    assert answer["status"][lane] is True
    assert answer["words"] == [224, 128]
