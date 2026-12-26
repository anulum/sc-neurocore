# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Go-backed ADC-to-spike encoder (ctypes dispatch)

r"""Python entry point for the Go-compiled ADC-to-spike window encoder.

Build::

    cd src/sc_neurocore/accel/go/adc_to_spike
    PATH=/usr/local/go/bin:$PATH go build -buildmode=c-shared \
        -o libadc_to_spike.so adc_to_spike.go

The ``.so`` is platform-specific and gitignored; the ``.go`` source and the
generated ``.h`` header are tracked. ``_HAS_GO_ADC_TO_SPIKE`` is ``True`` iff this
host can call the shared library at import time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy.typing as npt

from sc_neurocore.accel.adc_window_contract import ADC_WINDOW_ARGTYPES, encode_adc_windows
from sc_neurocore.accel.native_kernel import open_native_kernel

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libadc_to_spike.so",
    "adc_to_spike_windows_c",
    ADC_WINDOW_ARGTYPES,
    build="go build -buildmode=c-shared -o libadc_to_spike.so adc_to_spike.go",
)
_HAS_GO_ADC_TO_SPIKE = _KERNEL.available


def adc_to_spike_windows(
    samples: npt.ArrayLike,
    adc_width: int,
    q_int: int,
    q_frac: int,
    decimation: int,
    signed_input: int,
    threshold_q: int,
) -> dict[str, npt.NDArray[Any]]:
    """Encode ADC samples into spike windows with the Go kernel.

    An :class:`ImportError` says when the library is not there, a :class:`ValueError` when a parameter is out of the
    contract of :mod:`sc_neurocore.accel.adc_window_contract`.

    Parameters
    ----------
    samples : npt.ArrayLike
        Raw ADC samples.
    adc_width : int
        Raw ADC sample width in bits.
    q_int : int
        Q-format integer bits.
    q_frac : int
        Q-format fractional bits.
    decimation : int
        Number of ADC samples averaged into one spike window.
    signed_input : int
        ``1`` for two's-complement samples, ``0`` for offset binary.
    threshold_q : int
        Q-format magnitude that emits one spike.

    Returns
    -------
    dict[str, npt.NDArray[Any]]
        ``window_values_q``, ``spike_counts`` and ``polarities`` arrays, bit-identical to the Python floor.
    """
    return encode_adc_windows(
        _KERNEL.require(),
        samples,
        adc_width,
        q_int,
        q_frac,
        decimation,
        signed_input,
        threshold_q,
    )


__all__ = ["adc_to_spike_windows"]
