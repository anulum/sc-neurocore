# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ADC-to-spike window rate-code — bit-true reference + dispatch

"""Bit-true integer reference for the ADC-to-spike decimating rate-code encoder.

Each decimation window of raw ADC samples is centred and quantised to a Q-format
code, sign-aware averaged, and converted into a deterministic rate code: the
spike count is ``|window| // threshold`` and the polarity is the window sign. This
is the per-window arithmetic of the synthesisable sensor bridge in
``hdl/sensors/adc_to_spike_quantiser.v`` and the cycle-stepped golden model in
``tools/adc_to_spike_reference.py`` (Indiveri 2003 rate coding); the cycle-accurate
handshake/drain FSM stays in that reference, while this kernel is the hot
per-window compute.

The whole path is exact integer arithmetic (sign-aware Q-format rounding,
truncate-toward-zero window averaging, floor-division rate code), so the Python
floor and the Rust, Julia, Go and Mojo backends agree bit-for-bit; the parity
tolerance is exactly zero.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.adc_window_contract import (
    adc_window_arguments,
    adc_window_samples,
    check_adc_window_contract,
)
from sc_neurocore.accel.backend_order import FASTEST_FIRST_BACKENDS
from sc_neurocore.accel.backend_selection import select_backend_order

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


@dataclass(frozen=True)
class ADCSpikeWindowConfig:
    """Fixed-point and decimation contract for the ADC-to-spike encoder.

    Attributes
    ----------
    adc_width : int, default=16
        Raw ADC sample width in bits (2 to 62).
    q_int : int, default=8
        Q-format integer bits (must be positive).
    q_frac : int, default=8
        Q-format fractional bits (must be non-negative); a code has at most
        32 bits, ``q_int + q_frac <= 32``.
    decimation : int, default=8
        Number of ADC samples averaged into one spike window (must be positive).
    signed_input : bool, default=True
        ``True`` if the ADC delivers two's-complement samples, ``False`` for
        offset-binary samples centred at mid-scale.
    threshold_q : int, default=256
        Q-format magnitude that emits one spike (must be positive, and at
        least 2 with 32-bit codes).
    """

    adc_width: int = 16
    q_int: int = 8
    q_frac: int = 8
    decimation: int = 8
    signed_input: bool = True
    threshold_q: int = 256

    def __post_init__(self) -> None:
        """Take NumPy integers as their values: a shift of a narrow one overflows."""
        for name, value in vars(self).items():
            if isinstance(value, np.integer):
                object.__setattr__(self, name, int(value))

    @property
    def q_total(self) -> int:
        """Total Q-format bit width."""
        return self.q_int + self.q_frac

    @property
    def q_min(self) -> int:
        """Most negative representable Q-format code."""
        return -(1 << (self.q_total - 1))

    @property
    def q_max(self) -> int:
        """Most positive representable Q-format code."""
        return (1 << (self.q_total - 1)) - 1

    def validate(self) -> None:
        """Raise :class:`ValueError` if a field is out of the contract of every backend."""
        check_adc_window_contract(
            self.adc_width, self.q_int, self.q_frac, self.decimation, self.threshold_q
        )


@dataclass(frozen=True)
class ADCSpikeWindowResult:
    """Per-window outputs of the ADC-to-spike encoder.

    Each array is indexed by completed decimation window.

    Attributes
    ----------
    window_values_q : npt.NDArray[np.int32]
        Sign-aware averaged Q-format window codes, ``int32``.
    spike_counts : npt.NDArray[np.int32]
        Deterministic per-window spike counts (``|window| // threshold``),
        ``int32``.
    polarities : npt.NDArray[np.bool_]
        ``True`` where the window code is negative, ``bool_``.
    """

    window_values_q: npt.NDArray[np.int32]
    spike_counts: npt.NDArray[np.int32]
    polarities: npt.NDArray[np.bool_]


def quantise_adc(sample: int, config: ADCSpikeWindowConfig) -> int:
    """Centre and quantise one raw ADC sample to a Q-format code.

    Mirrors ``ADCToSpikeReference.quantise_adc``: two's-complement or offset-binary
    centring, Q-format up-shift or sign-aware round-down, then saturation.

    Parameters
    ----------
    sample : int
        Raw ADC sample.
    config : ADCSpikeWindowConfig
        Fixed-point contract.

    Returns
    -------
    int
        Saturated Q-format code.
    """
    sample = operator.index(sample)
    adc_width = config.adc_width
    q_total = config.q_total
    if config.signed_input:
        sign_bit = 1 << (adc_width - 1)
        mask = (1 << adc_width) - 1
        sample &= mask
        centred = sample - (1 << adc_width) if sample & sign_bit else sample
    else:
        centred = sample - (1 << (adc_width - 1))

    if q_total > adc_width:
        rounded = centred << (q_total - adc_width)
    elif adc_width > q_total:
        shift = adc_width - q_total
        half = 1 << (shift - 1)
        rounded = (centred + half) >> shift if centred >= 0 else (centred - half) >> shift
    else:
        rounded = centred
    return max(config.q_min, min(config.q_max, rounded))


def _average_window(total_q: int, config: ADCSpikeWindowConfig) -> int:
    """Sign-aware round-then-truncate window average, mirroring the golden model."""
    half = config.decimation // 2
    magnitude = (abs(total_q) + half) // config.decimation
    averaged = magnitude if total_q >= 0 else -magnitude
    return max(config.q_min, min(config.q_max, averaged))


def adc_to_spike_windows_q(
    samples: npt.ArrayLike,
    config: ADCSpikeWindowConfig | None = None,
) -> ADCSpikeWindowResult:
    """Pure-Python ADC-to-spike window encoder — the bit-true floor reference.

    Parameters
    ----------
    samples : npt.ArrayLike
        Raw ADC samples; the first ``n_windows * decimation`` are consumed.
    config : ADCSpikeWindowConfig | None, default=None
        Fixed-point/decimation contract (defaults to Q8.8, decimation 8).

    Returns
    -------
    ADCSpikeWindowResult
        Per-window averaged codes, spike counts and polarities.

    Raises
    ------
    ValueError
        If the config is invalid, a sample is not a whole 64-bit number or fewer
        than ``decimation`` samples are given.
    """
    adc_width, q_int, q_frac, decimation, signed_input, threshold_q = _config_tuple(
        config if config is not None else ADCSpikeWindowConfig()
    )
    cfg = ADCSpikeWindowConfig(
        adc_width, q_int, q_frac, decimation, bool(signed_input), threshold_q
    )
    sample_arr = adc_window_samples(samples, cfg.adc_width, cfg.signed_input)
    n_windows = int(sample_arr.size) // cfg.decimation
    if n_windows == 0:
        raise ValueError(
            f"need at least decimation={cfg.decimation} samples, got {sample_arr.size}"
        )

    window_values = np.empty(n_windows, dtype=np.int32)
    spike_counts = np.empty(n_windows, dtype=np.int32)
    polarities = np.empty(n_windows, dtype=np.bool_)
    for window in range(n_windows):
        base = window * cfg.decimation
        total = 0
        for offset in range(cfg.decimation):
            total += quantise_adc(int(sample_arr[base + offset]), cfg)
        window_q = _average_window(total, cfg)
        window_values[window] = window_q
        spike_counts[window] = abs(window_q) // cfg.threshold_q
        polarities[window] = window_q < 0

    return ADCSpikeWindowResult(
        window_values_q=window_values,
        spike_counts=spike_counts,
        polarities=polarities,
    )


def _config_tuple(config: ADCSpikeWindowConfig) -> tuple[int, int, int, int, int, int]:
    """Check the config and flatten it into the positional tuple the FFI backends consume."""
    return adc_window_arguments(
        config.adc_width,
        config.q_int,
        config.q_frac,
        config.decimation,
        config.signed_input,
        config.threshold_q,
    )


def _result_from_mapping(payload: Mapping[str, npt.ArrayLike]) -> ADCSpikeWindowResult:
    """Convert a backend dict payload into a typed :class:`ADCSpikeWindowResult`."""
    return ADCSpikeWindowResult(
        window_values_q=np.ascontiguousarray(payload["window_values_q"], dtype=np.int32),
        spike_counts=np.ascontiguousarray(payload["spike_counts"], dtype=np.int32),
        polarities=np.ascontiguousarray(payload["polarities"], dtype=np.bool_),
    )


def _backend_python(samples: npt.ArrayLike, config: ADCSpikeWindowConfig) -> ADCSpikeWindowResult:
    return adc_to_spike_windows_q(samples, config)


def _backend_rust(samples: npt.ArrayLike, config: ADCSpikeWindowConfig) -> ADCSpikeWindowResult:
    from sc_neurocore_engine import py_adc_to_spike_windows

    arguments = _config_tuple(config)
    codes = adc_window_samples(samples, config.adc_width, config.signed_input)
    # The engine counts the samples of a window in 32 bits and has another error for a longer one.
    if codes.size < arguments[3]:
        raise ValueError(f"need at least decimation={arguments[3]} samples, got {codes.size}")
    return _result_from_mapping(py_adc_to_spike_windows(codes, *arguments))


def _backend_julia(samples: npt.ArrayLike, config: ADCSpikeWindowConfig) -> ADCSpikeWindowResult:
    from sc_neurocore.accel.julia.adc_to_spike import adc_to_spike_windows as julia_windows

    return _result_from_mapping(julia_windows(samples, *_config_tuple(config)))


def _backend_go(samples: npt.ArrayLike, config: ADCSpikeWindowConfig) -> ADCSpikeWindowResult:
    from sc_neurocore.accel.go.adc_to_spike import adc_to_spike_windows as go_windows

    return _result_from_mapping(go_windows(samples, *_config_tuple(config)))


def _backend_mojo(samples: npt.ArrayLike, config: ADCSpikeWindowConfig) -> ADCSpikeWindowResult:
    from sc_neurocore.accel.mojo.adc_to_spike import adc_to_spike_windows as mojo_windows

    return _result_from_mapping(mojo_windows(samples, *_config_tuple(config)))


_BACKEND_DISPATCH: dict[
    str, Callable[[npt.ArrayLike, ADCSpikeWindowConfig], ADCSpikeWindowResult]
] = {
    "python": _backend_python,
    "rust": _backend_rust,
    "julia": _backend_julia,
    "go": _backend_go,
    "mojo": _backend_mojo,
}


def available_backends() -> dict[str, bool]:
    """Probe which acceleration backends can run the ADC-to-spike kernel.

    Returns
    -------
    dict[str, bool]
        Mapping of backend name to availability, in fastest-first order. The
        ``python`` floor is always ``True``.
    """
    status: dict[str, bool] = {}
    probe_samples = np.zeros(ADCSpikeWindowConfig().decimation, dtype=np.int64)
    probe_config = ADCSpikeWindowConfig()
    for name in FASTEST_FIRST_BACKENDS:
        if name == "python":
            status[name] = True
            continue
        try:
            _BACKEND_DISPATCH[name](probe_samples, probe_config)
            status[name] = True
        except (ImportError, OSError, RuntimeError):
            status[name] = False
    return status


def adc_to_spike_windows(
    samples: npt.ArrayLike,
    config: ADCSpikeWindowConfig | None = None,
    *,
    backend: str = "auto",
) -> ADCSpikeWindowResult:
    """Encode ADC samples into spike windows through the fastest available backend.

    Parameters
    ----------
    samples : npt.ArrayLike
        Raw ADC samples.
    config : ADCSpikeWindowConfig | None, default=None
        Fixed-point/decimation contract.
    backend : str, default="auto"
        ``"auto"`` (default) selects the fastest available backend in
        :data:`FASTEST_FIRST_BACKENDS` order; a specific name forces that backend.

    Returns
    -------
    ADCSpikeWindowResult
        Bit-identical to the Python floor for every backend.

    Raises
    ------
    ValueError
        If ``backend`` is not a known name; an explicitly requested backend
        that is unavailable raises :class:`ImportError`.
    """
    cfg = config if config is not None else ADCSpikeWindowConfig()
    if backend != "auto":
        if backend not in _BACKEND_DISPATCH:
            raise ValueError(
                f"unknown backend {backend!r}; choose from {('auto', *FASTEST_FIRST_BACKENDS)}"
            )
        return _BACKEND_DISPATCH[backend](samples, cfg)
    *accelerators, _floor = select_backend_order("adc_to_spike_windows_q")
    for name in accelerators:
        try:
            return _BACKEND_DISPATCH[name](samples, cfg)
        except (ImportError, OSError, RuntimeError):
            continue
    return _backend_python(samples, cfg)


__all__ = [
    "FASTEST_FIRST_BACKENDS",
    "ADCSpikeWindowConfig",
    "ADCSpikeWindowResult",
    "adc_to_spike_windows",
    "adc_to_spike_windows_q",
    "available_backends",
    "quantise_adc",
]
