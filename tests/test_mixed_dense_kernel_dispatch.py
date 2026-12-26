# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestDispatch from former test_mixed_dense_kernel.py

"""Focused suite: TestDispatch from former test_mixed_dense_kernel.py."""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pytest
from sc_neurocore.compiler import (
    mixed_dense_kernel as kernel,
)
from sc_neurocore.compiler.mixed_dense_kernel import (
    available_backends,
    mixed_dense_forward_batch,
    mixed_dense_forward_batch_q88_q1616,
)

from tests.bare_host import COMPILED_LANES, BareHost, bare_host

_AUTOMATIC = """
import json, sys
from sc_neurocore.compiler.mixed_dense_kernel import available_backends, mixed_dense_forward_batch
backend = sys.argv[1] if len(sys.argv) > 1 else "auto"
result = mixed_dense_forward_batch([256, 128, -256, 0], [512, 1024], 2, 2, backend=backend)
print(json.dumps({"status": available_backends(), "codes": result.outputs_q1616.tolist()}))
"""
_BY_NAME = """
import json
from sc_neurocore.compiler.mixed_dense_kernel import mixed_dense_forward_batch
refusals = {}
for name in ("rust", "julia", "go", "mojo"):
    try:
        mixed_dense_forward_batch([256], [512], 1, 1, backend=name)
    except ImportError as error:
        refusals[name] = str(error)
print(json.dumps(refusals))
"""


class TestDispatch:
    """Backend dispatch and availability."""

    @staticmethod
    def _workload() -> tuple[np.ndarray, np.ndarray, int, int]:
        rng = np.random.default_rng(11)
        n_outputs, n_inputs, n_batch = 24, 32, 8
        weights = rng.integers(-2048, 2048, n_outputs * n_inputs, dtype=np.int16)
        inputs = rng.integers(-(1 << 18), 1 << 18, n_batch * n_inputs, dtype=np.int32)
        return weights, inputs, n_outputs, n_inputs

    def test_explicit_python_backend(self) -> None:
        """The Python backend matches the reference."""
        weights, inputs, n_outputs, n_inputs = self._workload()
        ref = mixed_dense_forward_batch_q88_q1616(weights, inputs, n_outputs, n_inputs)
        out = mixed_dense_forward_batch(weights, inputs, n_outputs, n_inputs, backend="python")
        npt.assert_array_equal(out.outputs_q1616, ref.outputs_q1616)

    def test_auto_backend_matches_python(self) -> None:
        """The automatic backend matches Python."""
        weights, inputs, n_outputs, n_inputs = self._workload()
        ref = mixed_dense_forward_batch_q88_q1616(weights, inputs, n_outputs, n_inputs)
        out = mixed_dense_forward_batch(weights, inputs, n_outputs, n_inputs, backend="auto")
        npt.assert_array_equal(out.outputs_q1616, ref.outputs_q1616)
        npt.assert_array_equal(out.overflow, ref.overflow)
        npt.assert_array_equal(out.underflow, ref.underflow)

    def test_unknown_backend_rejected(self) -> None:
        """An unknown backend is rejected."""
        with pytest.raises(ValueError, match="unknown backend"):
            mixed_dense_forward_batch([1], [1], 1, 1, backend="cuda")

    def test_available_backends_reports_python(self) -> None:
        """Python is always reported available."""
        status = available_backends()
        assert status["python"] is True
        assert set(status) == set(kernel.FASTEST_FIRST_BACKENDS)


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BareHost:
    """Lay out a host without the engine, juliacall and the compiled libraries."""
    return bare_host(tmp_path_factory.mktemp("bare-host"), "mixed_dense")


def test_a_bare_host_contracts_with_the_python_floor(host: BareHost) -> None:
    """Without an accelerator the automatic choice still returns the exact result."""
    answer = host.run(_AUTOMATIC)
    assert answer["status"] == {name: name == "python" for name in kernel.FASTEST_FIRST_BACKENDS}
    assert answer["codes"] == [[1024, -512]]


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
    assert answer["codes"] == [[1024, -512]]
