# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Photonic crosstalk analysis

"""Coupled-mode crosstalk models with an optional Rust execution path."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Tuple, cast

import numpy as np

from ._photonic_types import _require_finite, _require_non_negative, _require_positive

CrosstalkAnalyzer = Callable[..., Mapping[str, object]]
_MAX_GUIDE_INDEX = 2 * sys.maxsize + 1


def _unavailable_analyzer(*_args: object, **_kwargs: object) -> Mapping[str, object]:
    """Raise for an unavailable optional Rust analyzer."""
    raise ImportError("Rust photonic crosstalk backend unavailable")


try:
    from sc_neurocore_engine import sc_neurocore_engine as _engine
    from sc_neurocore_engine.photonics import (
        get_crosstalk_analyzer,
        get_crosstalk_bank_analyzer,
        get_crosstalk_pair_analyzer,
        has_full_photonic_crosstalk_backend,
    )
except ImportError:

    def get_crosstalk_analyzer() -> Callable[..., Any]:
        """Return the optional Rust scalar crosstalk analyzer or raise."""
        raise ImportError("Rust photonic crosstalk backend unavailable")

    def get_crosstalk_bank_analyzer() -> Callable[..., Any]:
        """Return the optional Rust crosstalk-bank analyzer or raise."""
        raise ImportError("Rust photonic crosstalk bank backend unavailable")

    def get_crosstalk_pair_analyzer() -> Callable[..., Any]:
        """Return the optional Rust crosstalk-pair analyzer or raise."""
        raise ImportError("Rust photonic crosstalk pair backend unavailable")

    def has_full_photonic_crosstalk_backend() -> bool:
        """Return whether all optional Rust crosstalk kernels are available."""
        return False


py_ph_analyze_crosstalk: CrosstalkAnalyzer = _unavailable_analyzer
py_ph_analyze_crosstalk_bank: CrosstalkAnalyzer = _unavailable_analyzer
py_ph_analyze_crosstalk_pairs: CrosstalkAnalyzer = _unavailable_analyzer
try:
    py_ph_analyze_crosstalk = cast(CrosstalkAnalyzer, get_crosstalk_analyzer())
    # Earlier wheels expose both calls but can give the opposite isolation verdict.
    _HAS_RUST_PH = has_full_photonic_crosstalk_backend() and getattr(
        _engine, "_resolves_waveguide_contrast", False
    )
except ImportError:
    _HAS_RUST_PH = False

if _HAS_RUST_PH:
    py_ph_analyze_crosstalk_bank = cast(CrosstalkAnalyzer, get_crosstalk_bank_analyzer())
    py_ph_analyze_crosstalk_pairs = cast(CrosstalkAnalyzer, get_crosstalk_pair_analyzer())


def _facade_binding(name: str, default: object) -> object:
    """Read a compatibility binding from the historical facade when loaded."""
    facade = sys.modules.get("sc_neurocore.optics.photonic_emitter")
    return getattr(facade, name, default) if facade is not None else default


def _rust_backend_enabled() -> bool:
    """Return the effective compatibility-controlled Rust backend flag."""
    return bool(_facade_binding("_HAS_RUST_PH", _HAS_RUST_PH))


def _backend_analyzer(name: str, default: CrosstalkAnalyzer) -> CrosstalkAnalyzer:
    """Return a dynamically replaceable compatibility analyzer."""
    return cast(CrosstalkAnalyzer, _facade_binding(name, default))


def _require_index(value: int, name: str) -> None:
    """Require a non-Boolean integer that fits the native unsigned index type."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    if value > _MAX_GUIDE_INDEX:
        raise OverflowError(f"{name} exceeds the native waveguide index range")


def _require_guiding_material(
    core_index: float, cladding_index: float, wavelength_nm: float
) -> None:
    """Require positive finite indices with a higher core index, even for an empty batch."""
    _require_positive(core_index, "core_index")
    _require_positive(cladding_index, "cladding_index")
    if core_index <= cladding_index:
        raise ValueError("core_index must be greater than cladding_index")
    _require_positive(wavelength_nm * 1e-3, "wavelength_nm in micrometres")


def _index_contrast(core: float, clad: float) -> float:
    """Subtract first to resolve even a single step between the two indices."""
    return core * math.sqrt(((core - clad) / core) * (1.0 + clad / core))


def _effective_index_diff(gap_nm: float, wavelength_nm: float, contrast: float) -> float:
    """Compute attenuation without forming a potentially infinite decay length."""
    # Scale down an index contrast of at least one. When scaling up, divide the smaller factor first.
    divide_gap = contrast < 1.0 if wavelength_nm >= 1.0 else gap_nm < contrast
    if divide_gap:
        scaled = (gap_nm / wavelength_nm) * contrast
    else:
        scaled = (contrast / wavelength_nm) * gap_nm
    return 0.1 * math.exp(-math.tau * scaled)


def _power_ratio(coefficient: float, length_um: float) -> float:
    """Return the fraction of power transferred across the coupling length."""
    phase = coefficient * length_um
    _require_finite(phase, "coupling phase")
    return math.sin(phase) ** 2


def _isolation_db(ratio: float) -> float:
    """Convert the coupled power fraction to decibels with the model's noise floor."""
    if ratio < 1e-15:
        return 300.0
    return -10.0 * math.log10(ratio)


@dataclass
class WaveguidePair:
    """Physical contract for one pair of adjacent optical waveguides."""

    waveguide_width_nm: float = 450.0
    gap_nm: float = 200.0
    coupling_length_um: float = 10.0
    core_index: float = 3.48
    cladding_index: float = 1.45
    wavelength_nm: float = 1550.0

    def __post_init__(self) -> None:
        """Validate the coupled-mode domain before numerical evaluation."""
        _require_positive(self.waveguide_width_nm, "waveguide_width_nm")
        _require_non_negative(self.gap_nm, "gap_nm")
        _require_non_negative(self.coupling_length_um, "coupling_length_um")
        _require_guiding_material(self.core_index, self.cladding_index, self.wavelength_nm)
        if self.wavelength_nm * 1e-3 < math.pi * 0.1:
            _require_finite(self.coupling_coefficient * self.coupling_length_um, "coupling phase")

    @property
    def effective_index_diff(self) -> float:
        """Return the Marcatili-form even/odd effective-index difference."""
        contrast = _index_contrast(self.core_index, self.cladding_index)
        return _effective_index_diff(self.gap_nm, self.wavelength_nm, contrast)

    @property
    def coupling_coefficient(self) -> float:
        """Return coupling coefficient κ per micrometre."""
        return math.pi * self.effective_index_diff / (self.wavelength_nm * 1e-3)

    @property
    def coupling_ratio(self) -> float:
        """Return power coupling ratio at the end of the parallel run."""
        return _power_ratio(self.coupling_coefficient, self.coupling_length_um)

    @property
    def isolation_db(self) -> float:
        """Return pair isolation in decibels with a 300 dB numeric ceiling."""
        return _isolation_db(self.coupling_ratio)


class CrosstalkModel:
    """Evaluate evanescent crosstalk between parallel waveguide runs."""

    def __init__(self) -> None:
        self.pairs: List[WaveguidePair] = []

    def add_pair(self, pair: WaveguidePair) -> None:
        """Append one validated waveguide pair to the analyzer batch."""
        if not isinstance(pair, WaveguidePair):
            raise TypeError("pair must be a WaveguidePair")
        self.pairs.append(pair)

    def transfer_matrix(self, pair: WaveguidePair) -> np.ndarray[Any, Any]:
        """Return the two-by-two unitary directional-coupler matrix."""
        if not isinstance(pair, WaveguidePair):
            raise TypeError("pair must be a WaveguidePair")
        kl = pair.coupling_coefficient * pair.coupling_length_um
        cosine = math.cos(kl)
        sine = math.sin(kl)
        return np.array([[cosine, 1j * sine], [1j * sine, cosine]])

    def compute_crosstalk(
        self, pair: WaveguidePair, input_power: Tuple[float, float] = (1.0, 0.0)
    ) -> Tuple[float, float]:
        """Return output power on both waveguides for two input amplitudes."""
        if len(input_power) != 2:
            raise ValueError("input_power must contain exactly two field amplitudes")
        _require_finite(input_power[0], "input_power[0]")
        _require_finite(input_power[1], "input_power[1]")
        transfer = self.transfer_matrix(pair)
        output = transfer @ np.array(input_power, dtype=complex)
        return float(np.abs(output[0]) ** 2), float(np.abs(output[1]) ** 2)

    def worst_case_isolation(self) -> float:
        """Return minimum isolation across registered pairs in decibels."""
        if not self.pairs:
            return float("inf")
        return min(pair.isolation_db for pair in self.pairs)

    def analyze_bank(
        self,
        waveguides: int,
        gap_nm: float,
        coupling_length_um: float,
        wavelength_nm: float = 1550.0,
        core_index: float = 3.48,
        cladding_index: float = 1.45,
    ) -> Dict[str, Any]:
        """Compute isolation over only the pairs present in a uniform waveguide bank.

        Both spacings have diagnostic values. The second spacing contributes to
        the mean, maximum and safety decision only from three waveguides onward.
        """
        _require_index(waveguides, "waveguides")
        if waveguides < 1:
            raise ValueError("waveguides must be >= 1")

        # The binding checks the material and both spacings before evaluation.
        if _rust_backend_enabled():
            analyzer = _backend_analyzer(
                "py_ph_analyze_crosstalk_bank", py_ph_analyze_crosstalk_bank
            )
            return dict(
                analyzer(
                    num_waveguides=waveguides,
                    gap_nm=gap_nm,
                    coupling_length_um=coupling_length_um,
                    wavelength_nm=wavelength_nm,
                    core_index=core_index,
                    cladding_index=cladding_index,
                )
            )

        near = WaveguidePair(
            gap_nm=gap_nm,
            coupling_length_um=coupling_length_um,
            wavelength_nm=wavelength_nm,
            core_index=core_index,
            cladding_index=cladding_index,
        )
        far = WaveguidePair(
            gap_nm=2.0 * gap_nm,
            coupling_length_um=coupling_length_um,
            wavelength_nm=wavelength_nm,
            core_index=core_index,
            cladding_index=cladding_index,
        )

        num_near = waveguides - 1
        num_far = max(0, waveguides - 2)
        total = num_near + num_far
        near_ratio, far_ratio = near.coupling_ratio, far.coupling_ratio
        near_db, far_db = _isolation_db(near_ratio), _isolation_db(far_ratio)
        if total == 0:
            worst, mean_ratio, max_ratio = math.inf, 0.0, 0.0
        elif num_far == 0:
            worst, mean_ratio, max_ratio = near_db, near_ratio, near_ratio
        else:
            worst = min(near_db, far_db)
            mean_ratio = (num_near * near_ratio + num_far * far_ratio) / total
            max_ratio = max(near_ratio, far_ratio)
        return {
            "num_waveguides": waveguides,
            "num_pairs": total,
            "num_near_pairs": num_near,
            "num_far_pairs": num_far,
            "gap_nm": gap_nm,
            "coupling_length_um": coupling_length_um,
            "adjacent_coupling_ratio": near_ratio,
            "adjacent_isolation_db": near_db,
            "next_nearest_coupling_ratio": far_ratio,
            "next_nearest_isolation_db": far_db,
            "worst_isolation_db": worst,
            "mean_coupling_ratio": mean_ratio,
            "max_coupling_ratio": max_ratio,
            "crosstalk_safe": worst > 20.0,
            "backend": "python",
        }

    def analyze_pairs(
        self,
        pair_indices: List[Tuple[int, int]],
        gaps_nm: List[float],
        coupling_lengths_um: List[float],
        wavelength_nm: float = 1550.0,
        core_index: float = 3.48,
        cladding_index: float = 1.45,
    ) -> Dict[str, Any]:
        """Analyze per-pair crosstalk for arbitrary waveguide geometry."""
        pair_count = len(pair_indices)
        if len(gaps_nm) != pair_count or len(coupling_lengths_um) != pair_count:
            raise ValueError(
                f"pair_indices ({pair_count}), gaps_nm ({len(gaps_nm)}) and "
                f"coupling_lengths_um ({len(coupling_lengths_um)}) must be equal length"
            )
        for index, (pair_a, pair_b) in enumerate(pair_indices):
            _require_index(pair_a, f"pair_indices[{index}][0]")
            _require_index(pair_b, f"pair_indices[{index}][1]")
            if pair_a == pair_b:
                raise ValueError(f"pair_indices[{index}] must name two distinct waveguides")

        # The engine checks every dimension before dispatching the first pair.
        if _rust_backend_enabled() and pair_count > 0:
            analyzer = _backend_analyzer(
                "py_ph_analyze_crosstalk_pairs", py_ph_analyze_crosstalk_pairs
            )
            return dict(
                analyzer(
                    pairs_a=[pair_a for pair_a, _ in pair_indices],
                    pairs_b=[pair_b for _, pair_b in pair_indices],
                    gaps_nm=list(gaps_nm),
                    lengths_um=list(coupling_lengths_um),
                    wavelength_nm=wavelength_nm,
                    core_index=core_index,
                    cladding_index=cladding_index,
                )
            )

        _require_guiding_material(core_index, cladding_index, wavelength_nm)
        contrast = _index_contrast(core_index, cladding_index)
        wavelength_um = wavelength_nm * 1e-3
        coefficients: list[float] = []
        ratios: list[float] = []
        for gap, length in zip(gaps_nm, coupling_lengths_um, strict=True):
            _require_non_negative(gap, "gap_nm")
            _require_non_negative(length, "coupling_length_um")
            coefficient = (
                math.pi * _effective_index_diff(gap, wavelength_nm, contrast) / wavelength_um
            )
            coefficients.append(coefficient)
            ratios.append(_power_ratio(coefficient, length))

        return {
            "pair_a": [pair_a for pair_a, _ in pair_indices],
            "pair_b": [pair_b for _, pair_b in pair_indices],
            "gap_nm": list(gaps_nm),
            "coupling_length_um": list(coupling_lengths_um),
            "coupling_coefficient_per_um": coefficients,
            "coupling_ratio": ratios,
            "isolation_db": [_isolation_db(ratio) for ratio in ratios],
            "num_pairs": pair_count,
            "backend": "python",
        }


__all__ = [
    "CrosstalkModel",
    "WaveguidePair",
    "_HAS_RUST_PH",
    "py_ph_analyze_crosstalk",
    "py_ph_analyze_crosstalk_bank",
    "py_ph_analyze_crosstalk_pairs",
]
