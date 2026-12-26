# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia-backed ADC-to-spike encoder (juliacall dispatch)

"""Python entry point for the Julia ADC-to-spike window encoder.

The integer per-window encode is exact, so the Julia backend is bit-identical to
the Rust, Go, Mojo and Python references. Julia boots lazily via ``juliacall``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.adc_window_contract import adc_window_arguments, adc_window_samples
from sc_neurocore.accel.julia.kernel import JuliaKernel

_KERNEL = JuliaKernel(Path(__file__).resolve().parent / "adc_to_spike.jl", "AdcToSpikeAccel")


def adc_to_spike_windows(
    samples: npt.ArrayLike,
    adc_width: int,
    q_int: int,
    q_frac: int,
    decimation: int,
    signed_input: int,
    threshold_q: int,
) -> dict[str, npt.NDArray[Any]]:
    """Encode ADC samples into spike windows with the Julia kernel.

    An :class:`ImportError` says when Julia is not there.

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

    Raises
    ------
    ValueError
        If fewer than ``decimation`` samples are given; a parameter out of the contract of
        :mod:`sc_neurocore.accel.adc_window_contract` is refused as well.
    """
    kernel = _KERNEL.require()
    arguments = adc_window_arguments(
        adc_width, q_int, q_frac, decimation, signed_input, threshold_q
    )
    codes = adc_window_samples(samples, adc_width, signed_input)
    n_windows = codes.size // arguments[3]
    if n_windows == 0:
        raise ValueError(f"need at least decimation={decimation} samples, got {codes.size}")

    window_values: npt.NDArray[np.int32] = np.empty(n_windows, dtype=np.int32)
    spike_counts: npt.NDArray[np.int32] = np.empty(n_windows, dtype=np.int32)
    polarities: npt.NDArray[np.uint8] = np.empty(n_windows, dtype=np.uint8)
    kernel.adc_to_spike_windows_b(codes, *arguments, window_values, spike_counts, polarities)
    return {
        "window_values_q": window_values,
        "spike_counts": spike_counts,
        "polarities": polarities.astype(np.bool_),
    }


__all__ = ["adc_to_spike_windows"]
