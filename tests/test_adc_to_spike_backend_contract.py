# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the contract that every ADC-to-spike backend keeps

"""Every backend of the ADC-to-spike encoder returns what the Python floor returns, or refuses with the same words.

The accelerators are the real ones of this host. A Go or Mojo library that was not built is a skip here and a failure
in the hosted run, which builds both.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.accel.adc_window_contract import adc_window_arguments
from sc_neurocore.sensors.adc_to_spike_kernel import (
    ADCSpikeWindowConfig,
    adc_to_spike_windows,
    adc_to_spike_windows_q,
    available_backends,
)
from tests.julia_requirement import require_julia

_BACKENDS = ("python", "rust", "julia", "go", "mojo")
_INT64 = np.iinfo(np.int64)
_AS_WIDE_AS_ITS_TYPE: Any = np.int16(16)
_SMALL_INTEGERS: dict[str, Any] = {
    "adc_width": np.int8(16),
    "q_int": np.int8(8),
    "q_frac": np.uint8(8),
    "decimation": np.int8(2),
    "threshold_q": np.int16(4),
}


@functools.cache
def _available() -> dict[str, bool]:
    return available_backends()


def _require(backend: str) -> str:
    """Return ``backend``, or skip when this host does not have it and the run does not demand it."""
    switch = {"rust": "ENGINE"}.get(backend, backend.upper())
    if backend == "julia":
        require_julia()
    if not _available()[backend] and os.environ.get(f"SC_NEUROCORE_REQUIRE_{switch}") != "1":
        pytest.skip(f"the {backend} backend is not built on this host")
    return backend


def _rows(samples: npt.ArrayLike, config: ADCSpikeWindowConfig, backend: str) -> list[list[int]]:
    result = adc_to_spike_windows(samples, config, backend=backend)
    assert result.window_values_q.dtype == result.spike_counts.dtype == np.int32
    assert result.polarities.dtype == np.bool_
    return [
        result.window_values_q.tolist(),
        result.spike_counts.tolist(),
        result.polarities.tolist(),
    ]


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    ("samples", "config", "expected"),
    [
        pytest.param(
            [_INT64.min, -1, 0, 1 << 15, (1 << 16) - 1, 1 << 16, _INT64.max],
            ADCSpikeWindowConfig(signed_input=False, decimation=1, threshold_q=1 << 15),
            [
                [-32768, -32768, -32768, 0, 32767, 32767, 32767],
                [1, 1, 1, 0, 0, 0, 0],
                [True, True, True, False, False, False, False],
            ],
            id="offset-binary samples beyond the converter saturate",
        ),
        pytest.param(
            [-1, 1 << 12],
            ADCSpikeWindowConfig(adc_width=12, signed_input=False, decimation=1),
            [[-32768, 32767], [128, 127], [True, False]],
            id="a narrow converter saturates in the wider format",
        ),
        pytest.param(
            [0, 1 << 15, 1 << 16],
            ADCSpikeWindowConfig(adc_width=_AS_WIDE_AS_ITS_TYPE, signed_input=False, decimation=1),
            [[-32768, 0, 32767], [128, 0, 127], [True, False, False]],
            id="a converter width in a type that cannot hold its range",
        ),
        pytest.param(
            [_INT64.min, _INT64.max, (1 << 16) + 5],
            ADCSpikeWindowConfig(decimation=1, threshold_q=1),
            [[0, -1, 5], [0, 1, 5], [False, True, False]],
            id="a two's-complement sample is read from its lowest bits",
        ),
        pytest.param(
            [1 << 61, (1 << 61) - 1],
            ADCSpikeWindowConfig(adc_width=62, q_int=16, q_frac=16, decimation=1, threshold_q=2),
            [[-(1 << 31), (1 << 31) - 1], [1 << 30, (1 << 30) - 1], [True, False]],
            id="the widest converter and the widest format",
        ),
        pytest.param(
            [1 << 15, (1 << 15) - 1],
            ADCSpikeWindowConfig(decimation=1, threshold_q=1 << 70),
            [[-32768, 32767], [0, 0], [True, False]],
            id="no code reaches a threshold beyond 64 bits",
        ),
        pytest.param(
            np.array([[1, 2], [3, 40]], dtype=np.uint64),
            ADCSpikeWindowConfig(decimation=2, threshold_q=1),
            [[2, 22], [2, 22], [False, False]],
            id="samples of another type and shape",
        ),
        pytest.param(
            [3.0, 5.0],
            ADCSpikeWindowConfig(**_SMALL_INTEGERS),
            [[4], [1], [False]],
            id="whole numbers stored as floats and parameters stored as NumPy integers",
        ),
    ],
)
def test_backends_agree_at_the_bounds(
    backend: str, samples: npt.ArrayLike, config: ADCSpikeWindowConfig, expected: list[list[int]]
) -> None:
    """Results at the limits of the converter, of the format and of 64 bits are the exact ones."""
    assert _rows(samples, config, _require(backend)) == expected


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    ("config", "reason"),
    [
        (ADCSpikeWindowConfig(adc_width=1), "adc_width must be greater than one"),
        (ADCSpikeWindowConfig(adc_width=63), "adc_width must be at most 62"),
        (ADCSpikeWindowConfig(q_int=0), "Q-format needs positive integer bits"),
        (ADCSpikeWindowConfig(q_int=8, q_frac=-4), "Q-format needs positive integer bits"),
        (ADCSpikeWindowConfig(q_int=24, q_frac=16), "Q-format codes are 32-bit"),
        (ADCSpikeWindowConfig(decimation=0), "decimation must be positive"),
        (ADCSpikeWindowConfig(threshold_q=-256), "threshold_q must be positive"),
        (
            ADCSpikeWindowConfig(q_int=16, q_frac=16, threshold_q=1),
            "threshold_q must be at least 2 with 32-bit codes",
        ),
    ],
)
def test_backends_refuse_the_same_parameters(
    backend: str, config: ADCSpikeWindowConfig, reason: str
) -> None:
    """A parameter that a compiled kernel would shift or cut wrongly never reaches it."""
    with pytest.raises(ValueError, match=f"^{reason}"):
        adc_to_spike_windows([32767] * 8, config, backend=_require(backend))


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    "samples", [[1.5] * 8, [np.nan] * 8, [1 << 63] * 8, [-(1 << 70)] * 8, [2.0**63] * 8]
)
def test_backends_refuse_samples_that_an_integer_cannot_hold(
    backend: str, samples: list[float]
) -> None:
    """Rounding or wrapping a sample would encode another signal."""
    with pytest.raises(ValueError, match="^ADC samples must be whole numbers from -9223372036854"):
        adc_to_spike_windows(samples, backend=_require(backend))


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("samples", [[], [1, 2, 3]])
def test_backends_refuse_a_run_without_a_window(backend: str, samples: list[int]) -> None:
    """Fewer samples than one window are an error, not an empty answer."""
    with pytest.raises(
        ValueError, match=f"^need at least decimation=8 samples, got {len(samples)}$"
    ):
        adc_to_spike_windows(samples, backend=_require(backend))


@pytest.mark.parametrize("backend", _BACKENDS)
def test_backends_refuse_a_window_longer_than_32_bits_count(backend: str) -> None:
    """No backend has a word of its own for a window that no recording fills."""
    config = ADCSpikeWindowConfig(decimation=1 << 32)
    with pytest.raises(ValueError, match="^need at least decimation=4294967296 samples, got 8$"):
        adc_to_spike_windows([1] * 8, config, backend=_require(backend))


@pytest.mark.parametrize("name", ["adc_width", "q_int", "q_frac", "decimation", "threshold_q"])
def test_a_parameter_that_is_no_integer_is_refused_before_the_run(name: str) -> None:
    """The check of the parameters says it, not the first shift that meets the number."""
    values: dict[str, Any] = {name: 8.0}
    with pytest.raises(TypeError, match="'float' object cannot be interpreted as an integer"):
        ADCSpikeWindowConfig(**values).validate()


def test_the_floor_averages_a_long_window_exactly() -> None:
    """A sum above 2**53 is divided as an integer: a float would round the last case up to the next code."""
    decimation, code = (1 << 22) + 1, (1 << 31) - 4
    samples = np.full(decimation, code, dtype=np.int64)
    samples[: decimation // 2 + 1] -= 1
    config = ADCSpikeWindowConfig(
        adc_width=32, q_int=16, q_frac=16, decimation=decimation, threshold_q=2
    )
    assert adc_to_spike_windows_q(samples, config).window_values_q.tolist() == [code - 1]


def test_the_arguments_of_a_kernel_are_plain_integers() -> None:
    """A narrow NumPy integer would wrap when the kernel's bounds are computed from it."""
    given = {**_SMALL_INTEGERS, "signed_input": np.True_, "threshold_q": 1 << 90}
    arguments = adc_window_arguments(**given)
    assert arguments == (16, 8, 8, 2, 1, (1 << 15) + 1)
    assert {type(value) for value in arguments} == {int}
