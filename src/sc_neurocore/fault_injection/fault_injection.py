# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Fault Injection & Resilience Benchmarking

"""Monte-Carlo fault injection and resilience benchmarking for SC bitstreams.

Supports bit-flip, stuck-at, Gaussian noise, and dropout fault models
at configurable bit error rates. Includes radiation environment presets
for LEO, GEO, and deep-space applications.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from enum import Enum
from typing import Any, List, Tuple

import numpy as np


class FaultModel(Enum):
    """Fault models that :class:`FaultInjector` applies to a bitstream."""

    BIT_FLIP = "bit_flip"
    STUCK_AT_0 = "stuck_at_0"
    STUCK_AT_1 = "stuck_at_1"
    GAUSSIAN_NOISE = "gaussian_noise"
    DROPOUT = "dropout"


# The value that a faulty bit takes. A flipped bit and a noisy one depend on the bit itself.
_FORCED_BIT = {FaultModel.STUCK_AT_0: 0, FaultModel.STUCK_AT_1: 1, FaultModel.DROPOUT: 0}


def _noise_level(model: FaultModel, ber: float, noise_std: float | None) -> tuple[float, float]:
    """Check the strength of a fault and separate the two quantities.

    Parameters
    ----------
    model : FaultModel
        Fault model that is applied.
    ber : float
        Bit error rate. For Gaussian noise the standard deviation, as before ``noise_std``.
    noise_std : float | None
        Standard deviation of Gaussian noise.

    Returns
    -------
    tuple[float, float]
        Bit error rate and standard deviation; one of them is 0.

    Raises
    ------
    ValueError
        If a value is out of range or does not belong to the model.
    """
    if isinstance(ber, bool) or not isinstance(ber, int | float) or not 0.0 <= ber <= 1.0:
        raise ValueError("ber must be a finite value in [0, 1]")
    if model is not FaultModel.GAUSSIAN_NOISE:
        if noise_std is not None:
            raise ValueError("noise_std belongs to gaussian_noise")
        return float(ber), 0.0
    if noise_std is None:
        if ber:
            warnings.warn(
                "gaussian_noise reads ber as the standard deviation of the noise; "
                "give it as noise_std",
                DeprecationWarning,
                stacklevel=3,
            )
        return 0.0, float(ber)
    if ber:
        raise ValueError("gaussian_noise takes noise_std and no ber")
    if isinstance(noise_std, bool) or not isinstance(noise_std, int | float):
        raise ValueError("noise_std must be a finite value of at least 0")
    if not np.isfinite(noise_std) or noise_std < 0.0:
        raise ValueError("noise_std must be a finite value of at least 0")
    return 0.0, float(noise_std)


@dataclass
class RadiationProfile:
    """Preset radiation environments with typical BER (bit error rate)."""

    name: str
    ber: float  # bit error rate per bit per cycle
    description: str = ""

    def __post_init__(self) -> None:
        """Reject an empty name, a non-string description or a BER outside [0, 1].

        Raises
        ------
        ValueError
            If a field has the wrong type or range.
        """
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if isinstance(self.ber, bool) or not isinstance(self.ber, int | float):
            raise ValueError("ber must be a finite value in [0, 1]")
        if not np.isfinite(float(self.ber)) or float(self.ber) < 0.0 or float(self.ber) > 1.0:
            raise ValueError("ber must be a finite value in [0, 1]")
        if not isinstance(self.description, str):
            raise ValueError("description must be a string")

    @classmethod
    def leo(cls) -> RadiationProfile:
        """Return the low Earth orbit preset (BER 1e-7).

        Returns
        -------
        RadiationProfile
            The preset.
        """
        return cls("LEO", 1e-7, "Low Earth Orbit — moderate radiation belt exposure")

    @classmethod
    def geo(cls) -> RadiationProfile:
        """Return the geostationary orbit preset (BER 5e-6).

        Returns
        -------
        RadiationProfile
            The preset.
        """
        return cls("GEO", 5e-6, "Geostationary — prolonged Van Allen belt exposure")

    @classmethod
    def deep_space(cls) -> RadiationProfile:
        """Return the interplanetary preset (BER 1e-4).

        Returns
        -------
        RadiationProfile
            The preset.
        """
        return cls("Deep Space", 1e-4, "Interplanetary — galactic cosmic rays")

    @classmethod
    def terrestrial(cls) -> RadiationProfile:
        """Return the sea-level preset (BER 1e-10).

        Returns
        -------
        RadiationProfile
            The preset.
        """
        return cls("Terrestrial", 1e-10, "Sea-level — thermal neutron background")


@dataclass
class FaultInjectionResult:
    """Popcounts of one bitstream before and after injection, with the number of bits affected."""

    original_popcount: int
    corrupted_popcount: int
    bits_flipped: int
    bitstream_length: int

    def __post_init__(self) -> None:
        """Reject a negative or non-integer count, or a count above the bitstream length.

        Raises
        ------
        ValueError
            If a field has the wrong type or range.
        """
        for field_name in (
            "original_popcount",
            "corrupted_popcount",
            "bits_flipped",
            "bitstream_length",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{field_name} must be an integer")
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative")
        if self.original_popcount > self.bitstream_length:
            raise ValueError("original_popcount cannot exceed bitstream_length")
        if self.corrupted_popcount > self.bitstream_length:
            raise ValueError("corrupted_popcount cannot exceed bitstream_length")
        if self.bits_flipped > self.bitstream_length:
            raise ValueError("bits_flipped cannot exceed bitstream_length")

    @property
    def probability_original(self) -> float:
        """Return the probability that the original bitstream encodes.

        Returns
        -------
        float
            Its popcount over its length, or 0.0 for an empty bitstream.
        """
        return self.original_popcount / self.bitstream_length if self.bitstream_length > 0 else 0.0

    @property
    def probability_corrupted(self) -> float:
        """Return the probability that the corrupted bitstream encodes.

        Returns
        -------
        float
            Its popcount over its length, or 0.0 for an empty bitstream.
        """
        return self.corrupted_popcount / self.bitstream_length if self.bitstream_length > 0 else 0.0

    @property
    def absolute_error(self) -> float:
        """Return the absolute difference between the two encoded probabilities.

        Returns
        -------
        float
            A value in [0, 1].
        """
        return abs(self.probability_original - self.probability_corrupted)


@dataclass
class ResilienceReport:
    """Error statistics of a Monte-Carlo fault-injection run with one fault model.

    Attributes
    ----------
    fault_model : str
        Value of the :class:`FaultModel`.
    ber : float
        Bit error rate; 0 for Gaussian noise.
    bitstream_length : int
        Bits in each stream.
    num_trials : int
        Number of streams.
    mean_error : float
        Mean of the absolute error of the encoded probability.
    std_error : float
        Standard deviation of that error.
    max_error : float
        Largest error.
    p95_error : float
        95th percentile of the error.
    p99_error : float
        99th percentile of the error.
    mean_bits_flipped : float
        Mean number of bits that changed.
    wall_time_ms : float
        Duration of the run.
    noise_std : float, default=0.0
        Standard deviation of Gaussian noise; 0 for the other models.
    """

    fault_model: str
    ber: float
    bitstream_length: int
    num_trials: int
    mean_error: float
    std_error: float
    max_error: float
    p95_error: float
    p99_error: float
    mean_bits_flipped: float
    wall_time_ms: float
    noise_std: float = 0.0

    def __post_init__(self) -> None:
        """Reject an unknown fault model, a non-finite or out-of-range field, or unordered error percentiles.

        Raises
        ------
        ValueError
            If a field has the wrong type or range, or the mean, P95, P99 and maximum errors are not ordered.
        """
        if not isinstance(self.fault_model, str) or not self.fault_model.strip():
            raise ValueError("fault_model must be a non-empty string")
        valid_fault_models = {member.value for member in FaultModel}
        if self.fault_model not in valid_fault_models:
            raise ValueError("fault_model must reference a known FaultModel value")
        numeric_fields = (
            "ber",
            "mean_error",
            "std_error",
            "max_error",
            "p95_error",
            "p99_error",
            "mean_bits_flipped",
            "wall_time_ms",
            "noise_std",
        )
        for field_name in numeric_fields:
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{field_name} must be numeric")
            if not np.isfinite(float(value)):
                raise ValueError(f"{field_name} must be finite")
        for field_name in ("bitstream_length", "num_trials"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
        if self.ber < 0.0 or self.ber > 1.0:
            raise ValueError("ber must be in [0, 1]")
        for field_name in (
            "mean_error",
            "std_error",
            "max_error",
            "p95_error",
            "p99_error",
            "wall_time_ms",
            "noise_std",
        ):
            if getattr(self, field_name) < 0.0:
                raise ValueError(f"{field_name} must be non-negative")
        if self.mean_bits_flipped < 0.0 or self.mean_bits_flipped > self.bitstream_length:
            raise ValueError("mean_bits_flipped must be in [0, bitstream_length]")
        if self.p95_error < self.mean_error:
            raise ValueError("p95_error must be >= mean_error")
        if self.p99_error < self.p95_error:
            raise ValueError("p99_error must be >= p95_error")
        if self.max_error < self.p99_error:
            raise ValueError("max_error must be >= p99_error")

    def summary(self) -> str:
        """Return a human-readable multi-line summary of the report.

        Returns
        -------
        str
            Fault model, its strength, length, trials, error statistics, mean bits flipped and
            wall time.
        """
        gaussian = self.fault_model == FaultModel.GAUSSIAN_NOISE.value
        strength = f"noise std: {self.noise_std:.2e}" if gaussian else f"BER: {self.ber:.2e}"
        return (
            f"Fault: {self.fault_model}, {strength}, "
            f"N={self.bitstream_length}, Trials={self.num_trials}\n"
            f"  Mean Error: {self.mean_error:.6f} ± {self.std_error:.6f}\n"
            f"  P95: {self.p95_error:.6f}, P99: {self.p99_error:.6f}, "
            f"Max: {self.max_error:.6f}\n"
            f"  Mean Bits Flipped: {self.mean_bits_flipped:.2f}\n"
            f"  Wall Time: {self.wall_time_ms:.2f} ms"
        )


class FaultInjector:
    """Applies configurable faults to SC bitstreams."""

    def __init__(self, seed: int = 42):
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        self.rng = np.random.default_rng(seed)

    def inject(
        self,
        bitstream: np.ndarray[Any, Any],
        model: FaultModel,
        ber: float = 0.0,
        *,
        noise_std: float | None = None,
    ) -> Tuple[np.ndarray[Any, Any], int]:
        """Inject faults into a copy of a bitstream.

        Parameters
        ----------
        bitstream : np.ndarray[Any, Any]
            One-dimensional stream of zeros and ones. Gaussian noise also takes values between.
        model : FaultModel
            Fault model to apply.
        ber : float, default=0.0
            Probability of a fault in each bit. Gaussian noise still reads it as the standard
            deviation when ``noise_std`` is missing, with a :class:`DeprecationWarning`.
        noise_std : float | None, default=None
            Standard deviation of the noise that ``FaultModel.GAUSSIAN_NOISE`` adds before it
            decides each bit at 0.5.

        Returns
        -------
        Tuple[np.ndarray[Any, Any], int]
            The changed stream and the number of bits that changed.

        Raises
        ------
        ValueError
            If the stream, the model or the strength of the fault is not valid.
        """
        if not isinstance(model, FaultModel):
            raise ValueError("model must be a FaultModel")
        ber, noise_std = _noise_level(model, ber, noise_std)
        self._check_stream(bitstream, model)
        if not ber and not noise_std:
            return bitstream.copy(), 0

        n = len(bitstream)
        if model is FaultModel.GAUSSIAN_NOISE:
            noisy = bitstream.astype(np.float64) + self.rng.normal(0, noise_std, n)
            corrupted = (noisy > 0.5).astype(bitstream.dtype)
        else:
            mask = self.rng.random(n) < ber
            corrupted = bitstream.copy()
            if model is FaultModel.BIT_FLIP:
                corrupted[mask] = 1 - corrupted[mask]
            else:
                corrupted[mask] = _FORCED_BIT[model]
        return corrupted, int(np.sum(corrupted != bitstream))

    @staticmethod
    def _check_stream(bitstream: np.ndarray[Any, Any], model: FaultModel) -> None:
        """Refuse a stream that the fault model cannot change.

        Parameters
        ----------
        bitstream : np.ndarray[Any, Any]
            Stream to check.
        model : FaultModel
            Fault model that is applied.

        Raises
        ------
        ValueError
            If the stream has a wrong type, shape or value.
        """
        if not isinstance(bitstream, np.ndarray):
            raise ValueError("bitstream must be a numpy.ndarray")
        if bitstream.ndim != 1:
            raise ValueError("bitstream must be a 1-D array")
        if bitstream.size == 0:
            raise ValueError("bitstream must be non-empty")
        if model is not FaultModel.GAUSSIAN_NOISE:
            if not np.isin(bitstream, [0, 1]).all():
                raise ValueError("discrete fault models require binary bitstreams")
            return
        if not np.issubdtype(bitstream.dtype, np.number):
            raise ValueError("gaussian_noise requires numeric bitstreams")
        if not np.isfinite(bitstream).all():
            raise ValueError("gaussian_noise requires finite bitstream values")
        if (bitstream < 0.0).any() or (bitstream > 1.0).any():
            raise ValueError("gaussian_noise requires values within [0, 1]")

    def inject_at_positions(
        self,
        bitstream: np.ndarray[Any, Any],
        positions: List[int],
    ) -> np.ndarray[Any, Any]:
        """Flip specific bit positions (deterministic injection)."""
        if not isinstance(bitstream, np.ndarray):
            raise ValueError("bitstream must be a numpy.ndarray")
        if bitstream.ndim != 1:
            raise ValueError("bitstream must be a 1-D array")
        if not isinstance(positions, list):
            raise ValueError("positions must be a list of integers")
        seen_positions = set()
        for pos in positions:
            if isinstance(pos, bool) or not isinstance(pos, int):
                raise ValueError("positions must contain integers")
            if pos in seen_positions:
                raise ValueError("positions must be unique")
            seen_positions.add(pos)
            if pos < 0 or pos >= len(bitstream):
                raise ValueError("positions must be within bitstream bounds")

        corrupted = bitstream.copy()
        for pos in positions:
            corrupted[pos] = 1 - corrupted[pos]
        return corrupted


class ResilienceBenchmark:
    """Monte-Carlo resilience benchmarking harness."""

    def __init__(self, seed: int = 42):
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        self.injector = FaultInjector(seed=seed)
        self.rng = np.random.default_rng(seed)

    def _generate_bitstream(self, length: int, probability: float) -> np.ndarray[Any, Any]:
        """Generate a random SC bitstream encoding a given probability."""
        if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
            raise ValueError("length must be a positive integer")
        if isinstance(probability, bool) or not isinstance(probability, int | float):
            raise ValueError("probability must be a finite value in [0, 1]")
        if (
            not np.isfinite(float(probability))
            or float(probability) < 0.0
            or float(probability) > 1.0
        ):
            raise ValueError("probability must be a finite value in [0, 1]")
        return (self.rng.random(length) < probability).astype(np.uint8)

    def run(
        self,
        *,
        fault_model: FaultModel,
        ber: float = 0.0,
        bitstream_length: int = 1024,
        probability: float = 0.5,
        num_trials: int = 1000,
        noise_std: float | None = None,
    ) -> ResilienceReport:
        """Inject faults into random bitstreams and collect the errors.

        Parameters
        ----------
        fault_model : FaultModel
            Fault model to apply.
        ber : float, default=0.0
            Probability of a fault in each bit; see :meth:`FaultInjector.inject`.
        bitstream_length : int, default=1024
            Bits in each stream.
        probability : float, default=0.5
            Share of ones that the streams encode.
        num_trials : int, default=1000
            Number of streams.
        noise_std : float | None, default=None
            Standard deviation of Gaussian noise.

        Returns
        -------
        ResilienceReport
            Statistics of the error of the encoded probability.

        Raises
        ------
        ValueError
            If an argument is out of range or does not belong to the fault model.
        """
        if not isinstance(fault_model, FaultModel):
            raise ValueError("fault_model must be a FaultModel")
        if (
            isinstance(bitstream_length, bool)
            or not isinstance(bitstream_length, int)
            or bitstream_length <= 0
        ):
            raise ValueError("bitstream_length must be a positive integer")
        if isinstance(num_trials, bool) or not isinstance(num_trials, int) or num_trials <= 0:
            raise ValueError("num_trials must be a positive integer")
        if isinstance(probability, bool) or not isinstance(probability, int | float):
            raise ValueError("probability must be a finite value in [0, 1]")
        if (
            not np.isfinite(float(probability))
            or float(probability) < 0.0
            or float(probability) > 1.0
        ):
            raise ValueError("probability must be a finite value in [0, 1]")
        ber, noise_std = _noise_level(fault_model, ber, noise_std)

        errors = []
        bits_flipped_list = []
        start = time.perf_counter()

        for _ in range(num_trials):
            bs = self._generate_bitstream(bitstream_length, probability)
            original_pc = int(np.sum(bs))

            corrupted, n_flipped = self.injector.inject(
                bs, fault_model, ber, noise_std=noise_std if noise_std else None
            )
            corrupted_pc = int(np.sum(corrupted))

            result = FaultInjectionResult(
                original_popcount=original_pc,
                corrupted_popcount=corrupted_pc,
                bits_flipped=n_flipped,
                bitstream_length=bitstream_length,
            )
            errors.append(result.absolute_error)
            bits_flipped_list.append(n_flipped)

        wall_time = (time.perf_counter() - start) * 1000.0
        # One entry is appended per trial, so both arrays have shape
        # (num_trials,). Each entry is a FaultInjectionResult.absolute_error
        # (|p_orig - p_corr|, both in [0, 1] after the popcount<=length checks in
        # FaultInjectionResult.__post_init__) and a bits-flipped count in
        # [0, bitstream_length]; the per-trial post-conditions therefore always
        # hold and need no further runtime re-validation here.
        errors_arr = np.array(errors)
        flipped_arr = np.array(bits_flipped_list, dtype=np.float64)

        return ResilienceReport(
            fault_model=fault_model.value,
            ber=ber,
            bitstream_length=bitstream_length,
            num_trials=num_trials,
            mean_error=float(np.mean(errors_arr)),
            std_error=float(np.std(errors_arr)),
            max_error=float(np.max(errors_arr)),
            p95_error=float(np.percentile(errors_arr, 95)),
            p99_error=float(np.percentile(errors_arr, 99)),
            mean_bits_flipped=float(np.mean(flipped_arr)),
            wall_time_ms=wall_time,
            noise_std=noise_std,
        )

    def sweep_ber(
        self,
        *,
        fault_model: FaultModel,
        ber_range: List[float],
        bitstream_length: int = 1024,
        probability: float = 0.5,
        num_trials: int = 500,
    ) -> List[ResilienceReport]:
        """Run the benchmark for several bit error rates.

        Parameters
        ----------
        fault_model : FaultModel
            Fault model to apply. For Gaussian noise call :meth:`run` with ``noise_std`` instead.
        ber_range : List[float]
            Bit error rates in rising order.
        bitstream_length : int, default=1024
            Bits in each stream.
        probability : float, default=0.5
            Share of ones that the streams encode.
        num_trials : int, default=500
            Number of streams for each rate.

        Returns
        -------
        List[ResilienceReport]
            One report for each rate.

        Raises
        ------
        ValueError
            If the list is empty, not in rising order or holds a value outside [0, 1].
        """
        if not isinstance(fault_model, FaultModel):
            raise ValueError("fault_model must be a FaultModel")
        if not isinstance(ber_range, list) or not ber_range:
            raise ValueError("ber_range must be a non-empty list")
        for ber in ber_range:
            if isinstance(ber, bool) or not isinstance(ber, int | float):
                raise ValueError("ber_range entries must be finite values in [0, 1]")
            if not np.isfinite(float(ber)) or float(ber) < 0.0 or float(ber) > 1.0:
                raise ValueError("ber_range entries must be finite values in [0, 1]")
        if any(ber_range[i] > ber_range[i + 1] for i in range(len(ber_range) - 1)):
            raise ValueError("ber_range must be monotonically non-decreasing")

        return [
            self.run(
                fault_model=fault_model,
                ber=ber,
                bitstream_length=bitstream_length,
                probability=probability,
                num_trials=num_trials,
            )
            for ber in ber_range
        ]
