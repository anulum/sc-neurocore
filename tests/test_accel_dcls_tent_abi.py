# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — C interface of the compiled DCLS-max tent libraries

"""Call the exported C function of the Go and the Mojo tent kernel directly, as a foreign caller would.

The Python entry point checks a batch before the call. These cases go past it: a refused
call returns its status and leaves every output as it was.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.accel.dcls_tent_contract import DCLS_TENT_ARGTYPES
from sc_neurocore.accel.mojo.isa_baseline import pin_isa
from sc_neurocore.scpn.dcls_tent_kernel import dcls_max_forward_batch_q88
from tools.host_limits import time_limit

Kernel = Callable[..., int]
SPIKES = np.array([[1, 1], [1, 0]], dtype=np.uint8)
WEIGHTS = np.array([[256, 128], [64, 64]], dtype=np.int16)
CENTRES = np.array([0, 0], dtype=np.int16)
SIGMAS = np.array([256, 512], dtype=np.int16)


@pytest.fixture(scope="module", params=["go", "mojo"])
def kernel(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Kernel:
    """Build one library from its source and return the exported function."""
    language = str(request.param)
    target = tmp_path_factory.mktemp(f"{language}-dcls-abi") / "libdcls_tent.so"
    commands = {
        "go": ["go", "build", "-buildmode=c-shared", "-o", str(target), "dcls_tent.go"],
        "mojo": pin_isa(
            ["mojo", "build", "--emit", "shared-lib", "-o", str(target), "dcls_tent.mojo"]
        ),
    }
    subprocess.run(
        commands[language],
        cwd=Path(__file__).resolve().parents[1] / "src/sc_neurocore/accel" / language / "dcls_tent",
        env=dict(os.environ, GOEXPERIMENT="cgocheck2"),
        capture_output=True,
        check=True,
        timeout=time_limit(600),
    )
    function = ctypes.CDLL(str(target)).dcls_max_forward_batch_q88_c
    function.argtypes = list(DCLS_TENT_ARGTYPES)
    function.restype = ctypes.c_int64
    exported: Kernel = function
    return exported


def marked_outputs() -> list[npt.NDArray[Any]]:
    """Return the five output arrays, each filled with a mark that no result has."""
    return [
        np.full(2, 77, dtype=kind) for kind in (np.int16, np.int32, np.uint8, np.int64, np.int16)
    ]


def addresses_of(
    widths: npt.NDArray[np.int16], outputs: list[npt.NDArray[Any]]
) -> list[int | None]:
    """Return the nine addresses in the order of the C function."""
    arrays: list[npt.NDArray[Any]] = [SPIKES, WEIGHTS, CENTRES, widths, *outputs]
    return [array.ctypes.data for array in arrays]


def assert_untouched(outputs: list[npt.NDArray[Any]]) -> None:
    """Every output still holds its mark."""
    assert [array.tolist() for array in outputs] == [[77, 77]] * 5


@pytest.mark.parametrize("missing", range(9))
def test_a_null_buffer_is_refused(kernel: Kernel, missing: int) -> None:
    """Each of the nine addresses may be NULL without the process ending."""
    outputs = marked_outputs()
    addresses = addresses_of(SIGMAS, outputs)
    addresses[missing] = None

    assert kernel(2, 2, *addresses) == 3
    assert_untouched(outputs)


@pytest.mark.parametrize(
    "shape",
    [(0, 2), (2, 0), (-1, 2), (2, -1), (1 << 62, 4), (4, 1 << 62), (1 << 62, 1), (1, 1 << 62)],
)
def test_a_shape_that_no_memory_holds_is_refused(kernel: Kernel, shape: tuple[int, int]) -> None:
    """A product beyond the address range is refused like a size of zero, before any access."""
    outputs = marked_outputs()
    addresses = addresses_of(SIGMAS, outputs)

    assert kernel(*shape, *addresses) == 1
    assert_untouched(outputs)


def test_a_bad_width_in_a_later_channel_changes_no_output(kernel: Kernel) -> None:
    """The first channel would be fine; its results are not written either."""
    outputs = marked_outputs()
    widths = np.array([256, 0], dtype=np.int16)
    addresses = addresses_of(widths, outputs)

    assert kernel(2, 2, *addresses) == 2
    assert_untouched(outputs)


def test_an_accepted_batch_equals_the_python_reference(kernel: Kernel) -> None:
    """The checks change no result."""
    outputs = marked_outputs()
    addresses = addresses_of(SIGMAS, outputs)

    assert kernel(2, 2, *addresses) == 0

    expected = dcls_max_forward_batch_q88(SPIKES, WEIGHTS, CENTRES, SIGMAS, n_taps=2)
    for given, wanted in zip(
        outputs,
        (
            expected.outputs_q88,
            expected.accumulators_q16_16,
            expected.overflow,
            expected.active_tap_counts,
            expected.max_gates_q88,
        ),
        strict=True,
    ):
        np.testing.assert_array_equal(given, wanted)
