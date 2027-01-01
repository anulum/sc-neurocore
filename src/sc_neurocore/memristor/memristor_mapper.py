# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Memristor/Crossbar Variability-Aware SC Mapper

"""Variability-aware memristor crossbar mapper for stochastic computing.

Takes SC bitstreams + per-device conductance variability models (from real
fab data distributions) and emits optimised crossbar-aware SystemVerilog
with compensation LUTs or stochastic encoding that absorbs read/write
noise at design time.

Supports Monte Carlo variability injection for co-simulation, enabling
fab-ready crossbar SC deployment on emerging memristor arrays (Mythic,
Weebit, 2D-material ReRAM, phase-change, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ── Technology Models ────────────────────────────────────────────────


class MemristorTechnology(Enum):
    """Supported memristor fabrication technologies."""

    RERAM_HFOX = "reram_hfox"  # HfOₓ-based ReRAM (Weebit, TSMC)
    RERAM_2D = "reram_2d"  # 2D-material ReRAM (MoS₂, h-BN)
    PCM = "pcm"  # Phase-change memory (GST-based)
    MYTHIC_AMP = "mythic_amp"  # Mythic analog matrix processor
    GENERIC = "generic"


# Empirical variability parameters sourced from published fab data.
# sigma_g = relative conductance σ/μ; sigma_rw = read/write noise σ;
# endurance = max write cycles; retention_s = state retention in seconds.
_TECH_PARAMS: Dict[MemristorTechnology, Dict[str, float]] = {
    MemristorTechnology.RERAM_HFOX: {
        "g_on": 100e-6,  # ON conductance (S)
        "g_off": 1e-6,  # OFF conductance (S)
        "sigma_g": 0.05,  # 5% device-to-device σ/μ
        "sigma_rw": 0.02,  # 2% read/write noise σ/μ
        "endurance": 1e6,
        "retention_s": 3.15e7,  # ~1 year
        "num_levels": 16,
    },
    MemristorTechnology.RERAM_2D: {
        "g_on": 50e-6,
        "g_off": 0.5e-6,
        "sigma_g": 0.08,
        "sigma_rw": 0.03,
        "endurance": 1e8,
        "retention_s": 3.15e8,
        "num_levels": 8,
    },
    MemristorTechnology.PCM: {
        "g_on": 200e-6,
        "g_off": 2e-6,
        "sigma_g": 0.10,
        "sigma_rw": 0.04,
        "endurance": 1e4,
        "retention_s": 3.15e7,
        "num_levels": 32,
    },
    MemristorTechnology.MYTHIC_AMP: {
        "g_on": 80e-6,
        "g_off": 0.8e-6,
        "sigma_g": 0.03,
        "sigma_rw": 0.01,
        "endurance": 1e7,
        "retention_s": 3.15e8,
        "num_levels": 256,
    },
    MemristorTechnology.GENERIC: {
        "g_on": 100e-6,
        "g_off": 1e-6,
        "sigma_g": 0.06,
        "sigma_rw": 0.025,
        "endurance": 1e5,
        "retention_s": 3.15e7,
        "num_levels": 16,
    },
}


@dataclass
class ConductanceModel:
    """Per-device conductance variability model.

    Models both device-to-device (D2D) fabrication variability and
    cycle-to-cycle (C2C) read/write noise as Gaussian distributions.
    """

    technology: MemristorTechnology
    g_on: float = 0.0
    g_off: float = 0.0
    sigma_g: float = 0.0
    sigma_rw: float = 0.0
    num_levels: int = 0

    def __post_init__(self) -> None:
        """Fill any unset conductance parameters from the technology presets."""
        params = _TECH_PARAMS[self.technology]
        if self.g_on <= 0:
            self.g_on = params["g_on"]
        if self.g_off <= 0:
            self.g_off = params["g_off"]
        if self.sigma_g <= 0:
            self.sigma_g = params["sigma_g"]
        if self.sigma_rw <= 0:
            self.sigma_rw = params["sigma_rw"]
        if self.num_levels <= 0:
            self.num_levels = int(params["num_levels"])

    @property
    def dynamic_range(self) -> float:
        """ON/OFF conductance ratio."""
        return self.g_on / self.g_off if self.g_off > 0 else float("inf")

    @property
    def level_step(self) -> float:
        """Conductance step between adjacent levels."""
        return (self.g_on - self.g_off) / max(1, self.num_levels - 1)

    def target_conductance(self, level: int) -> float:
        """Nominal conductance for a given quantisation level."""
        level = max(0, min(self.num_levels - 1, level))
        return self.g_off + level * self.level_step

    def sample_d2d(self, level: int, rng: np.random.Generator) -> float:
        """Sample actual conductance with device-to-device variability."""
        nominal = self.target_conductance(level)
        return float(rng.normal(nominal, nominal * self.sigma_g))

    def sample_rw(self, conductance: float, rng: np.random.Generator) -> float:
        """Apply read/write noise to a conductance value."""
        return float(rng.normal(conductance, abs(conductance) * self.sigma_rw))

    def drift(self, conductance: float, elapsed_s: float, alpha: float = 0.1) -> float:
        """Model conductance drift over time.

        Uses power-law drift: G(t) = G₀ × (t/t₀)^(-α)
        """
        t0 = 1.0
        if elapsed_s <= t0:
            return conductance
        drifted: float = conductance * (elapsed_s / t0) ** (-alpha)
        return drifted

    def thermal_shift(self, conductance: float, temp_c: float, ref_c: float = 25.0) -> float:
        """Temperature-dependent conductance shift.

        Linear TC model: ΔG/G ≈ tc_ppm × ΔT × 1e-6.
        """
        tc_ppm = 1500.0  # typical for metal-oxide ReRAM
        delta_t = temp_c - ref_c
        return conductance * (1.0 + tc_ppm * delta_t * 1e-6)


# ── Sneak-Path Current Model ─────────────────────────────────────────


class SneakPathModel:
    """Estimates sneak-path leakage in passive crossbar arrays.

    In an M×N passive crossbar, selecting cell (r,c) exposes parallel
    leakage paths through unselected devices. Worst-case sneak current
    is proportional to (M+N-2) × G_off.
    """

    @staticmethod
    def worst_case_sneak(rows: int, cols: int, g_off: float, v_read: float = 0.2) -> float:
        """Worst-case sneak current (A) through unselected paths."""
        n_paths = (rows - 1) + (cols - 1)
        return n_paths * g_off * v_read

    @staticmethod
    def signal_to_sneak_ratio(g_on: float, g_off: float, rows: int, cols: int) -> float:
        """Ratio of desired signal current to sneak current."""
        sneak = SneakPathModel.worst_case_sneak(rows, cols, g_off)
        if sneak <= 0:
            return float("inf")
        return (g_on * 0.2) / sneak  # assume 0.2V read


# ── IR-Drop / Wire Resistance ────────────────────────────────────────


@dataclass
class IRDropModel:
    """Models interconnect wire resistance and voltage drop."""

    r_wire_per_cell: float = 2.5  # Ω per cell segment

    def voltage_drop(self, row: int, col: int) -> float:
        """Accumulated IR drop at cell (row, col) from corner."""
        return self.r_wire_per_cell * (row + col) * 1e-3  # mV → V approx

    def effective_conductance(
        self, g_nominal: float, row: int, col: int, v_read: float = 0.2
    ) -> float:
        """Conductance seen at read amplifier after IR drop."""
        v_drop = self.voltage_drop(row, col)
        v_eff = max(0.0, v_read - v_drop)
        return g_nominal * (v_eff / v_read) if v_read > 0 else g_nominal


# ── Stuck-at Fault Model ─────────────────────────────────────────────


@dataclass
class StuckFaultMap:
    """Map of stuck-at ON/OFF devices in a crossbar."""

    rows: int
    cols: int
    stuck_on: List[Tuple[int, int]] = field(default_factory=list)
    stuck_off: List[Tuple[int, int]] = field(default_factory=list)

    @classmethod
    def generate(
        cls,
        rows: int,
        cols: int,
        fault_rate: float = 0.001,
        seed: int = 42,
    ) -> StuckFaultMap:
        """Generate random stuck faults at given rate."""
        rng = np.random.default_rng(seed)
        total = rows * cols
        n_faults = int(total * fault_rate)
        fault_idx = rng.choice(total, size=min(n_faults, total), replace=False)
        on_faults = []
        off_faults = []
        for idx in fault_idx:
            r, c = divmod(int(idx), cols)
            if rng.random() < 0.5:
                on_faults.append((r, c))
            else:
                off_faults.append((r, c))
        return cls(rows, cols, on_faults, off_faults)

    def is_stuck(self, row: int, col: int) -> Optional[str]:
        """Return 'on', 'off', or None."""
        if (row, col) in self.stuck_on:
            return "on"
        if (row, col) in self.stuck_off:
            return "off"
        return None

    @property
    def num_faults(self) -> int:
        """Return the total count of stuck-on and stuck-off devices."""
        return len(self.stuck_on) + len(self.stuck_off)

    @property
    def fault_rate(self) -> float:
        """Return the fraction of crossbar cells that are faulty."""
        total = self.rows * self.cols
        return self.num_faults / total if total > 0 else 0.0


# ── Aging / Drift Model ──────────────────────────────────────────────


@dataclass
class AgingReport:
    """Results of aging simulation."""

    elapsed_s: float
    mean_drift_fraction: float
    max_drift_fraction: float
    levels_shifted: int


class AgingSimulator:
    """Simulates conductance drift over device lifetime."""

    def __init__(self, model: ConductanceModel, alpha: float = 0.1) -> None:
        self.model = model
        self.alpha = alpha

    def simulate(
        self, conductances: np.ndarray[Any, Any], elapsed_s: float
    ) -> Tuple[np.ndarray[Any, Any], AgingReport]:
        """Apply drift to all conductances, return (drifted, report)."""
        drifted = np.zeros_like(conductances)
        for idx in np.ndindex(conductances.shape):
            drifted[idx] = self.model.drift(float(conductances[idx]), elapsed_s, self.alpha)
        abs_drift = np.abs(drifted - conductances)
        rel_drift = abs_drift / np.maximum(np.abs(conductances), 1e-15)
        step = self.model.level_step
        levels_shifted = int(np.sum(abs_drift > step)) if step > 0 else 0
        return drifted, AgingReport(
            elapsed_s=elapsed_s,
            mean_drift_fraction=float(np.mean(rel_drift)),
            max_drift_fraction=float(np.max(rel_drift)),
            levels_shifted=levels_shifted,
        )


# ── Stochastic Encoding Absorption ───────────────────────────────────


def _weight_levels(weights: np.ndarray[Any, Any], num_levels: int) -> np.ndarray[Any, Any]:
    """Return the conductance level of each weight; a weight outside [0, 1] takes the nearest end."""
    if np.isnan(weights).any():
        raise ValueError("weights must not be NaN")
    # Clip first: an integer cannot hold every float.
    levels: np.ndarray[Any, Any] = np.clip(np.round(weights * (num_levels - 1)), 0, num_levels - 1)
    return levels.astype(int)


def _threshold_codes(ratio: np.ndarray[Any, Any], scale: int) -> np.ndarray[Any, Any]:
    """Return the 16-bit thresholds of the ratios of wanted to real conductance."""
    if np.isnan(ratio).any():
        raise ValueError("conductances must not be NaN")
    codes: np.ndarray[Any, Any] = np.clip(np.round(ratio * scale), 0, 65535)
    return codes.astype(np.int32)


class SCAbsorbEncoder:
    """Adjusts SC encoding thresholds to absorb known device variability.

    Instead of compensating post-silicon, pre-distorts the bitstream
    encoding thresholds so that the effective computation matches ideal.
    """

    @staticmethod
    def compute_adjusted_thresholds(
        ideal_weights: np.ndarray[Any, Any],
        actual_conductances: np.ndarray[Any, Any],
        model: ConductanceModel,
        q_bits: int = 8,
    ) -> np.ndarray[Any, Any]:
        """Return Q8.8 adjusted thresholds that absorb device error, at most 65535.

        A weight or a conductance that is NaN raises ``ValueError``.
        """
        levels_ideal = _weight_levels(ideal_weights, model.num_levels)
        g_ideal = np.array(
            [
                [
                    model.target_conductance(int(levels_ideal[i, j]))
                    for j in range(ideal_weights.shape[1])
                ]
                for i in range(ideal_weights.shape[0])
            ]
        )
        ratio = np.where(
            np.abs(actual_conductances) <= 1e-15,
            1.0,
            g_ideal / actual_conductances,
        )
        return _threshold_codes(ratio, 1 << q_bits)


# ── Write-Verify Programming ─────────────────────────────────────────


@dataclass
class WriteVerifyResult:
    """Outcome of iterative write-verify programming."""

    target_level: int
    target_g: float
    achieved_g: float
    iterations: int
    converged: bool


class WriteVerifyProtocol:
    """Iterative program-verify loop for memristor cells."""

    def __init__(
        self,
        model: ConductanceModel,
        max_iterations: int = 10,
        tolerance: float = 0.02,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.max_iter = max_iterations
        self.tolerance = tolerance
        self.rng = np.random.default_rng(seed)

    def program_cell(self, target_level: int) -> WriteVerifyResult:
        """Program a single cell to target level with verify."""
        target_g = self.model.target_conductance(target_level)
        g_current = self.model.sample_d2d(target_level, self.rng)

        for i in range(self.max_iter):
            err = abs(g_current - target_g) / max(abs(target_g), 1e-15)
            if err <= self.tolerance:
                return WriteVerifyResult(target_level, target_g, g_current, i + 1, True)
            correction = (target_g - g_current) * 0.5
            g_current += correction
            g_current = self.model.sample_rw(g_current, self.rng)

        return WriteVerifyResult(target_level, target_g, g_current, self.max_iter, False)


# ── Power / Latency Estimation ───────────────────────────────────────


@dataclass
class CrossbarPowerEstimate:
    """Power and performance estimate for a crossbar tile."""

    rows: int
    cols: int
    read_power_uw: float
    write_power_uw: float
    read_latency_ns: float
    write_latency_ns: float
    area_um2: float


class CrossbarEstimator:
    """Estimates power, latency, and area for crossbar arrays."""

    TECH_POWER = {
        MemristorTechnology.RERAM_HFOX: {
            "read_pw": 0.1,
            "write_pw": 10.0,
            "read_ns": 10,
            "write_ns": 100,
            "cell_um2": 0.04,
        },
        MemristorTechnology.RERAM_2D: {
            "read_pw": 0.05,
            "write_pw": 5.0,
            "read_ns": 5,
            "write_ns": 50,
            "cell_um2": 0.01,
        },
        MemristorTechnology.PCM: {
            "read_pw": 0.2,
            "write_pw": 50.0,
            "read_ns": 20,
            "write_ns": 200,
            "cell_um2": 0.06,
        },
        MemristorTechnology.MYTHIC_AMP: {
            "read_pw": 0.08,
            "write_pw": 8.0,
            "read_ns": 8,
            "write_ns": 80,
            "cell_um2": 0.03,
        },
        MemristorTechnology.GENERIC: {
            "read_pw": 0.15,
            "write_pw": 15.0,
            "read_ns": 15,
            "write_ns": 150,
            "cell_um2": 0.05,
        },
    }

    @classmethod
    def estimate(cls, crossbar: CrossbarArray) -> CrossbarPowerEstimate:
        """Estimate read/write power, latency and area for a crossbar array."""
        p = cls.TECH_POWER[crossbar.technology]
        n = crossbar.num_devices
        return CrossbarPowerEstimate(
            rows=crossbar.rows,
            cols=crossbar.cols,
            read_power_uw=p["read_pw"] * n,
            write_power_uw=p["write_pw"] * n,
            read_latency_ns=p["read_ns"],
            write_latency_ns=p["write_ns"],
            area_um2=p["cell_um2"] * n,
        )


# ── Crossbar Array ───────────────────────────────────────────────────


class CrossbarTopology(Enum):
    """Physical wiring topology of a memristor crossbar array."""

    STANDARD = "standard"  # M×N passive crossbar
    ONE_T_ONE_R = "1t1r"  # 1-transistor-1-resistor
    ONE_S_ONE_R = "1s1r"  # 1-selector-1-resistor
    DIFFERENTIAL = "differential"  # Differential pair crossbar


@dataclass
class CrossbarArray:
    """Physical crossbar array specification."""

    rows: int
    cols: int
    topology: CrossbarTopology = CrossbarTopology.STANDARD
    technology: MemristorTechnology = MemristorTechnology.GENERIC

    @property
    def num_devices(self) -> int:
        """Return the device count, doubling for differential topologies."""
        if self.topology == CrossbarTopology.DIFFERENTIAL:
            return self.rows * self.cols * 2
        return self.rows * self.cols

    @property
    def conductance_model(self) -> ConductanceModel:
        """Return the conductance model for this array's technology."""
        return ConductanceModel(technology=self.technology)


# ── Variability Injection ────────────────────────────────────────────


class VariabilityInjector:
    """Injects fab-realistic conductance variability into weight matrices."""

    def __init__(self, model: ConductanceModel, seed: int = 42) -> None:
        self.model = model
        self.rng = np.random.default_rng(seed)

    def quantize_weights(self, weights: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Map floating-point weights [0, 1] to conductance levels; NaN raises ``ValueError``."""
        return _weight_levels(weights, self.model.num_levels)

    def inject_d2d(self, levels: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Apply device-to-device variability to quantised levels."""
        result = np.zeros_like(levels, dtype=np.float64)
        for idx in np.ndindex(levels.shape):
            result[idx] = self.model.sample_d2d(int(levels[idx]), self.rng)
        return result

    def inject_rw(self, conductances: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Apply read/write noise to conductance values."""
        result = np.zeros_like(conductances, dtype=np.float64)
        for idx in np.ndindex(conductances.shape):
            result[idx] = self.model.sample_rw(float(conductances[idx]), self.rng)
        return result

    def inject_full(
        self, weights: np.ndarray[Any, Any]
    ) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Full pipeline: quantise → D2D → R/W noise. Returns (levels, conductances)."""
        levels = self.quantize_weights(weights)
        g_d2d = self.inject_d2d(levels)
        g_final = self.inject_rw(g_d2d)
        return levels, g_final

    def compute_error(
        self, weights: np.ndarray[Any, Any], conductances: np.ndarray[Any, Any]
    ) -> Dict[str, float]:
        """Compute variability-induced error statistics."""
        levels = self.quantize_weights(weights)
        ideal = np.array(
            [[self.model.target_conductance(int(levels[idx])) for idx in np.ndindex(levels.shape)]]
        ).reshape(levels.shape)
        abs_err = np.abs(conductances - ideal)
        rel_err = abs_err / np.maximum(np.abs(ideal), 1e-15)
        return {
            "mae": float(np.mean(abs_err)),
            "max_abs_err": float(np.max(abs_err)),
            "mean_rel_err": float(np.mean(rel_err)),
            "max_rel_err": float(np.max(rel_err)),
        }


# ── Compensation LUT ─────────────────────────────────────────────────


class CompensationStrategy(Enum):
    """Strategy for compensating memristor conductance non-idealities."""

    NONE = "none"
    LUT = "lut"  # per-device compensation lookup table
    STOCHASTIC_ENCODING = "sc_absorb"  # adjust SC encoding thresholds
    HYBRID = "hybrid"


@dataclass
class CompensationLUT:
    """Per-device compensation lookup table.

    Maps nominal level → compensated threshold to absorb known D2D
    variability at design time (program-verify or digital pre-distortion).
    """

    device_id: Tuple[int, int]
    nominal_levels: np.ndarray[Any, Any]  # shape (num_levels,)
    compensated_thresholds: np.ndarray[Any, Any]  # Q8.8 fixed-point thresholds

    @classmethod
    def build(
        cls,
        device_id: Tuple[int, int],
        model: ConductanceModel,
        measured_g: Optional[np.ndarray[Any, Any]] = None,
    ) -> CompensationLUT:
        """Build compensation LUT from measured or modelled conductances.

        Parameters
        ----------
        device_id : Tuple[int, int]
            Row and column of the device.
        model : ConductanceModel
            The conductances that were wanted.
        measured_g : Optional[np.ndarray[Any, Any]], default=None
            The real conductance of each level; those of the model without it.

        Returns
        -------
        CompensationLUT
            The ratio of wanted to real conductance of each level.

        Raises
        ------
        ValueError
            If the measurement has another number of levels or holds NaN.
        """
        nominal = np.array([model.target_conductance(i) for i in range(model.num_levels)])
        if measured_g is not None:
            if len(measured_g) != model.num_levels:
                raise ValueError(f"need {model.num_levels} conductances, got {len(measured_g)}")
            ratio = nominal / np.maximum(measured_g, 1e-15)
        else:
            ratio = np.ones(model.num_levels)
        thresholds = _threshold_codes(ratio, 256)
        return cls(
            device_id=device_id,
            nominal_levels=np.arange(model.num_levels),
            compensated_thresholds=thresholds,
        )

    @property
    def max_compensation(self) -> float:
        """Maximum compensation ratio (deviation from 1.0)."""
        ratios = self.compensated_thresholds.astype(np.float64) / 256.0
        return float(np.max(np.abs(ratios - 1.0)))


# ── Crossbar Mapping ─────────────────────────────────────────────────


@dataclass
class CrossbarMapping:
    """Mapping of a part of a weight matrix to a crossbar array.

    Attributes
    ----------
    crossbar : CrossbarArray
        The array.
    weight_levels : np.ndarray[Any, Any]
        Programmed level of each cell.
    conductances : np.ndarray[Any, Any]
        Real conductance of each cell in siemens.
    compensation_luts : List[CompensationLUT], default=field(default_factory=list)
        One table for each cell, row by row, or none.
    error_stats : Dict[str, float], default=field(default_factory=dict)
        Errors of the conductances; the keys with ``_compensated`` count the compensation.
    row_offset : int, default=0
        Row of the matrix in the first row of the array.
    col_offset : int, default=0
        Column of the matrix in the first column of the array.
    encoder_thresholds : Optional[np.ndarray[Any, Any]], default=None
        Q8.8 thresholds of the stochastic encoding for each cell, or none.
    """

    crossbar: CrossbarArray
    weight_levels: np.ndarray[Any, Any]
    conductances: np.ndarray[Any, Any]
    compensation_luts: List[CompensationLUT] = field(default_factory=list)
    error_stats: Dict[str, float] = field(default_factory=dict)
    row_offset: int = 0
    col_offset: int = 0
    encoder_thresholds: Optional[np.ndarray[Any, Any]] = None

    @property
    def correction(self) -> np.ndarray[Any, Any]:
        """Factor that the compensation gives each cell, 1 without compensation."""
        factor = np.ones(self.weight_levels.shape)
        if self.compensation_luts:
            levels = self.weight_levels.ravel()
            codes = [
                lut.compensated_thresholds[level]
                for lut, level in zip(self.compensation_luts, levels, strict=True)
            ]
            factor = np.reshape(codes, factor.shape) / 256.0
        if self.encoder_thresholds is not None:
            factor = factor * self.encoder_thresholds / 256.0
        return factor


@dataclass
class MappingResult:
    """Full result of a memristor mapping pass.

    Attributes
    ----------
    mappings : List[CrossbarMapping]
        The arrays.
    total_devices : int
        Number of devices of all arrays.
    total_crossbars : int
        Number of arrays.
    mean_rel_error : float
        Mean relative error of the conductances before compensation.
    max_rel_error : float
        Largest relative error before compensation.
    compensation_strategy : CompensationStrategy
        The strategy.
    mean_rel_error_compensated : float, default=0.0
        Mean relative error that the compensation leaves.
    """

    mappings: List[CrossbarMapping]
    total_devices: int
    total_crossbars: int
    mean_rel_error: float
    max_rel_error: float
    compensation_strategy: CompensationStrategy
    mean_rel_error_compensated: float = 0.0


class MemristorMapper:
    """Maps SC network weight matrices to physical crossbar arrays."""

    def __init__(
        self,
        technology: MemristorTechnology = MemristorTechnology.GENERIC,
        topology: CrossbarTopology = CrossbarTopology.STANDARD,
        max_crossbar_size: int = 256,
        compensation: CompensationStrategy = CompensationStrategy.LUT,
        seed: int = 42,
    ) -> None:
        self.technology = technology
        self.topology = topology
        self.max_size = max_crossbar_size
        self.compensation = compensation
        self.model = ConductanceModel(technology=technology)
        self.injector = VariabilityInjector(self.model, seed)

    def map_weights(self, weights: np.ndarray[Any, Any]) -> MappingResult:
        """Map a weight matrix to crossbar arrays.

        Matrices larger than the largest array are divided into several arrays.

        Parameters
        ----------
        weights : np.ndarray[Any, Any]
            Matrix, or vector for one row, of weights from 0 to 1.

        Returns
        -------
        MappingResult
            The arrays with their levels, drawn conductances and compensation.
        """
        if weights.ndim == 1:
            weights = weights.reshape(1, -1)
        rows, cols = weights.shape
        mappings = [
            self._map_tile(weights[r0 : r0 + self.max_size, c0 : c0 + self.max_size], r0, c0)
            for r0 in range(0, rows, self.max_size)
            for c0 in range(0, cols, self.max_size)
        ]
        stats = [m.error_stats for m in mappings]
        sizes = [m.weight_levels.size for m in mappings]

        def mean(key: str) -> float:
            return float(np.average([s[key] for s in stats], weights=sizes)) if stats else 0.0

        return MappingResult(
            mappings=mappings,
            total_devices=sum(m.crossbar.num_devices for m in mappings),
            total_crossbars=len(mappings),
            mean_rel_error=mean("mean_rel_err"),
            max_rel_error=max((s["max_rel_err"] for s in stats), default=0.0),
            compensation_strategy=self.compensation,
            mean_rel_error_compensated=mean("mean_rel_err_compensated"),
        )

    def _map_tile(self, tile: np.ndarray[Any, Any], r0: int, c0: int) -> CrossbarMapping:
        """Program one array and compensate the devices that were drawn for it."""
        rows, cols = tile.shape
        levels, conductances = self.injector.inject_full(tile)
        mapping = CrossbarMapping(
            crossbar=CrossbarArray(rows, cols, self.topology, self.technology),
            weight_levels=levels,
            conductances=conductances,
            row_offset=r0,
            col_offset=c0,
        )
        if self.compensation in (CompensationStrategy.LUT, CompensationStrategy.HYBRID):
            nominal = np.array(
                [self.model.target_conductance(level) for level in range(self.model.num_levels)]
            )
            for (i, j), level in np.ndenumerate(levels):
                measured = self.injector.rng.normal(nominal, nominal * self.model.sigma_g)
                measured[level] = conductances[i, j]
                lut = CompensationLUT.build((r0 + i, c0 + j), self.model, measured)
                mapping.compensation_luts.append(lut)
        if self.compensation in (
            CompensationStrategy.STOCHASTIC_ENCODING,
            CompensationStrategy.HYBRID,
        ):
            mapping.encoder_thresholds = SCAbsorbEncoder.compute_adjusted_thresholds(
                tile, conductances * mapping.correction, self.model
            )
        left = self.injector.compute_error(tile, conductances * mapping.correction)
        mapping.error_stats = {
            **self.injector.compute_error(tile, conductances),
            "mean_rel_err_compensated": left["mean_rel_err"],
            "max_rel_err_compensated": left["max_rel_err"],
        }
        return mapping


@dataclass
class MonteCarloReport:
    """Results from Monte Carlo variability co-simulation."""

    num_trials: int
    mean_output_error: float
    std_output_error: float
    max_output_error: float
    yield_fraction: float  # fraction of trials within tolerance
    output_distribution: np.ndarray[Any, Any]
    error_histogram: np.ndarray[Any, Any]


class MonteCarloSimulator:
    """Monte Carlo co-simulation with variability injection.

    Runs N trials of a crossbar multiply-accumulate operation with
    independently sampled D2D + R/W variability to estimate output
    error distributions and yield.
    """

    def __init__(
        self,
        model: ConductanceModel,
        num_trials: int = 1000,
        tolerance: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.num_trials = num_trials
        self.tolerance = tolerance
        self.rng = np.random.default_rng(seed)

    def simulate_mac(
        self,
        weights: np.ndarray[Any, Any],
        inputs: np.ndarray[Any, Any],
    ) -> MonteCarloReport:
        """Simulate multiply-accumulate with variability.

        Parameters
        ----------
        weights : np.ndarray[Any, Any]
            Shape (M, N).
            Ideal weight matrix in [0, 1].
        inputs : np.ndarray[Any, Any]
            Shape (N,).
            Input vector in [0, 1].

        Returns
        -------
        MonteCarloReport
            Errors of the outputs over all trials, and the yield.
        """
        ideal_out = weights @ inputs

        outputs = np.zeros((self.num_trials, len(ideal_out)))
        for trial in range(self.num_trials):
            injector = VariabilityInjector(self.model, seed=int(self.rng.integers(0, 2**31)))
            levels, g_actual = injector.inject_full(weights)

            g_ideal = np.array(
                [
                    [
                        self.model.target_conductance(int(levels[i, j]))
                        for j in range(weights.shape[1])
                    ]
                    for i in range(weights.shape[0])
                ]
            )
            scale = np.where(np.abs(g_ideal) > 1e-15, g_actual / g_ideal, 1.0)
            effective_weights = weights * scale
            outputs[trial] = effective_weights @ inputs

        errors = np.abs(outputs - ideal_out[np.newaxis, :])
        mean_err = float(np.mean(errors))
        rel_errors = errors / np.maximum(np.abs(ideal_out[np.newaxis, :]), 1e-15)
        within_tol = np.all(rel_errors < self.tolerance, axis=1)
        yield_frac = float(np.mean(within_tol))

        err_flat = errors.flatten()
        hist, _ = np.histogram(err_flat, bins=50)

        return MonteCarloReport(
            num_trials=self.num_trials,
            mean_output_error=mean_err,
            std_output_error=float(np.std(errors)),
            max_output_error=float(np.max(errors)),
            yield_fraction=yield_frac,
            output_distribution=np.mean(outputs, axis=0),
            error_histogram=hist,
        )


# ── Verilog Emitter ──────────────────────────────────────────────────


_LICENCE = """\
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
"""


class VerilogEmitter:
    """Generates SystemVerilog that computes what the mapped crossbars compute.

    A cell adds its weight to the sum of its row whenever the bit of its column is one. Its
    weight is the programmed one times the ratio of real to wanted conductance, and times the
    factor of the compensation. The sums have ``frac_bits`` fractional bits and follow the bits
    by one clock cycle.

    Parameters
    ----------
    bit_width : int, default=16
        Bits of a weight, a factor and the sum of a row in one array.
    frac_bits : int, default=8
        Fractional bits of them.

    Raises
    ------
    ValueError
        If there are no fractional bits or more than bits.
    """

    def __init__(self, bit_width: int = 16, frac_bits: int = 8) -> None:
        if not 0 < frac_bits <= bit_width:
            raise ValueError(
                f"frac_bits must lie between 1 and bit_width, got {frac_bits} of {bit_width}"
            )
        self.bw = bit_width
        self.frac = frac_bits

    def _cell_codes(
        self, mapping: CrossbarMapping
    ) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Return the fixed-point weight and factor of each cell, or refuse a width too small."""
        model = mapping.crossbar.conductance_model
        levels = mapping.weight_levels
        nominal = model.g_off + levels * model.level_step
        weight = levels / max(1, model.num_levels - 1) * mapping.conductances / nominal
        scale = 1 << self.frac
        cells = np.round(np.maximum(weight, 0.0) * scale).astype(np.int64)
        factors = np.round(mapping.correction * scale).astype(np.int64)
        sums = ((cells * factors + scale // 2) >> self.frac).sum(axis=1)
        largest = int(max(cells.max(), factors.max(), sums.max()))
        if largest >= 1 << self.bw:
            raise ValueError(
                f"the sums of this array need {largest.bit_length()} bits, bit_width is {self.bw}"
            )
        return cells, factors

    def emit_crossbar(
        self,
        mapping: CrossbarMapping,
        module_name: str = "sc_memristor_crossbar",
    ) -> str:
        """Generate SystemVerilog for a single crossbar tile.

        Parameters
        ----------
        mapping : CrossbarMapping
            The array with its cells.
        module_name : str, default="sc_memristor_crossbar"
            Name of the module.

        Returns
        -------
        str
            The module. ``o_mac`` holds the sums, the one of the first row in the lowest
            ``bit_width`` bits.

        Notes
        -----
        An array whose sums can exceed ``bit_width`` raises ``ValueError``.
        """
        cells, factors = self._cell_codes(mapping)
        rows, cols = cells.shape
        bw, wide = self.bw, 2 * self.bw
        compensated = bool(mapping.compensation_luts) or mapping.encoder_thresholds is not None
        lines = [
            f"{_LICENCE}// SC-NeuroCore — Memristor Crossbar ({mapping.crossbar.technology.value})",
            "",
            f"module {module_name} (",
            "    input  logic clk,",
            "    input  logic rst_n,",
            f"    input  logic [{cols - 1}:0] i_bitstream,",
            f"    output logic [{rows * bw - 1}:0] o_mac,",
            "    output logic o_valid",
            ");",
            "",
            f"    // Weights of the cells as they were written (Q{bw - self.frac}.{self.frac})",
        ]
        for (i, j), code in np.ndenumerate(cells):
            lines.append(f"    localparam [{bw - 1}:0] W_{i}_{j} = {bw}'d{code};")
        lines.append("")
        if compensated:
            lines.append(
                "    // Compensation of each cell (comp_lut) and the weight that it leaves"
            )
            zeros = f"{bw}'d0"
            for (i, j), code in np.ndenumerate(factors):
                product = f"{{{zeros}, W_{i}_{j}}} * {{{zeros}, comp_lut_{i}_{j}}}"
                lines += [
                    f"    localparam [{bw - 1}:0] comp_lut_{i}_{j} = {bw}'d{code};",
                    f"    localparam [{bw - 1}:0] C_{i}_{j} = "
                    f"{bw}'(({product} + {wide}'d{(1 << self.frac) // 2}) >> {self.frac});",
                ]
        else:
            lines.append("    // No compensation LUT")
        name = "C" if compensated else "W"
        lines += ["", "    always_ff @(posedge clk or negedge rst_n) begin"]
        lines += ["        if (!rst_n) begin", "            o_valid <= 1'b0;"]
        lines.append("            o_mac <= '0;")
        lines += ["        end else begin", "            o_valid <= 1'b1;"]
        for i in range(rows):
            terms = [f"(i_bitstream[{j}] ? {name}_{i}_{j} : {bw}'d0)" for j in range(cols)]
            lines.append(
                f"            o_mac[{i * bw} +: {bw}] <= "
                + "\n                + ".join(terms)
                + ";"
            )
        return "\n".join([*lines, "        end", "    end", "", "endmodule", ""])

    def emit_top(
        self,
        result: MappingResult,
        module_name: str = "sc_memristor_array",
    ) -> str:
        """Generate the modules of all crossbar tiles and the one that joins them.

        Parameters
        ----------
        result : MappingResult
            The mapped matrix.
        module_name : str, default="sc_memristor_array"
            Name of the joining module. The tiles are called ``{module_name}_tile_0`` and so on.

        Returns
        -------
        str
            A complete source. ``o_mac`` holds the sums of all rows of the matrix, the first in
            the lowest bits. A sum has ``bit_width`` bits, and more when arrays stand side by side.

        Raises
        ------
        ValueError
            If the result holds no array.
        """
        if not result.mappings:
            raise ValueError("there is no crossbar to emit")
        tiles = list(enumerate(result.mappings))
        rows = max(m.row_offset + m.crossbar.rows for m in result.mappings)
        cols = max(m.col_offset + m.crossbar.cols for m in result.mappings)
        parts = {
            row: [
                f"tile_{k}_mac[{(row - m.row_offset) * self.bw} +: {self.bw}]"
                for k, m in tiles
                if 0 <= row - m.row_offset < m.crossbar.rows
            ]
            for row in range(rows)
        }
        width = self.bw + (max(len(p) for p in parts.values()) - 1).bit_length()
        lines = [
            f"{_LICENCE}// SC-NeuroCore — Memristor Array Top ({result.total_crossbars} tiles)",
            "",
            f"module {module_name} (",
            "    input  logic clk,",
            "    input  logic rst_n,",
            f"    input  logic [{cols - 1}:0] i_bitstream,",
            f"    output logic [{rows * width - 1}:0] o_mac,",
            "    output logic o_valid",
            ");",
        ]
        for k, m in tiles:
            last = m.col_offset + m.crossbar.cols - 1
            lines += [
                "",
                f"    logic [{m.crossbar.rows * self.bw - 1}:0] tile_{k}_mac;",
                f"    logic tile_{k}_valid;",
                f"    {module_name}_tile_{k} tile_{k} (",
                "        .clk(clk),",
                "        .rst_n(rst_n),",
                f"        .i_bitstream(i_bitstream[{last}:{m.col_offset}]),",
                f"        .o_mac(tile_{k}_mac),",
                f"        .o_valid(tile_{k}_valid)",
                "    );",
            ]
        lines.append("")
        for row, names in parts.items():
            total = " + ".join(f"{width}'({name})" for name in names) or "'0"
            lines.append(f"    assign o_mac[{row * width} +: {width}] = {total};")
        lines += [
            f"    assign o_valid = {' & '.join(f'tile_{k}_valid' for k, _ in tiles)};",
            "",
            "endmodule",
            "",
        ]
        modules = [self.emit_crossbar(m, f"{module_name}_tile_{k}") for k, m in tiles]
        return "\n".join([*modules, *lines])
