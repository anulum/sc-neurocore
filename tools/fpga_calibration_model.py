# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — FPGA calibration envelopes

"""Fit monotone empirical upper envelopes and verify independent observations."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
import math
from struct import pack
from typing import Literal

import numpy as np
from scipy.optimize import linprog

from tools.fpga_calibration_observations import (
    CaseIdentity,
    Observation,
    ResourceCounts,
    _dense_weights,
)


def calibration_features(case: CaseIdentity) -> tuple[float, ...]:
    """Return the geometry features evaluated by the compiler for this block."""
    if case.family == "dense":
        inputs, neurons, width = map(float, case.geometry)
        return (1.0, inputs, neurons, inputs * neurons, neurons * width)
    if case.family == "lif":
        (width,) = map(float, case.geometry)
        return (1.0, width, width * width)
    if case.family == "synapse":
        (length,) = case.geometry
        if length <= 0:
            raise ValueError("Synapse length must be positive")
        odd_factor_bits = (length // (length & -length)).bit_length()
        needs_division = odd_factor_bits > 1
        return (
            1.0,
            float(length.bit_length()),
            float(needs_division),
            float(odd_factor_bits if needs_division else 0),
        )
    if case.family in {"word_add", "word_sub"}:
        (size,) = case.geometry
        return (1.0, float(size))
    raise ValueError(f"No calibration features for {case.family}")


def dense_vivado_path_features(case: CaseIdentity) -> tuple[float, ...]:
    """Describe the signed dot-product normalisation and neuron word width."""
    inputs, neurons, width = case.geometry
    product_width = width + inputs.bit_length() + 2
    needs_division = bool(inputs & (inputs - 1))
    return (
        *calibration_features(case),
        float(neurons * product_width**2 * needs_division),
        float(neurons * width**2),
    )


@dataclass(frozen=True, slots=True)
class Sample:
    """Measured quantity and its design identity and feature vector."""

    name: str
    features: tuple[float, ...]
    observed: float


@dataclass(frozen=True, slots=True)
class MeasurementSamples:
    """Distinct fitting and validation designs for one observed quantity."""

    training: tuple[Sample, ...]
    validation: tuple[Sample, ...]
    overlapping_validation_rows: int
    unmeasured_rows: int


@dataclass(frozen=True, slots=True)
class GraphShape:
    """A measured geometry with the same operand identity as the Rust graph."""

    family: str
    geometry: tuple[int, ...]
    operand_form: str | None
    signed: bool | None
    constant_bits: int | None
    dense_weight_digest: bytes | None = None


@dataclass(frozen=True, slots=True)
class CoveredShape:
    """Resource coverage and internal timing availability for one shape."""

    graph: GraphShape
    has_internal_path: bool


def _dense_weight_digest(case: CaseIdentity) -> bytes | None:
    if case.family != "dense":
        return None
    if case.name is None or case.weight_pattern is None:
        raise ValueError("A dense calibration design must identify its authored weight pattern")
    inputs, neurons, _ = case.geometry
    weights = _dense_weights(case.weight_pattern, case.name, inputs * neurons)
    # The engine encodes Rate as a signed 16-bit word with eight fractional bits.
    return sha256(b"".join(pack("<h", math.trunc(weight * 256)) for weight in weights)).digest()


def covered_shapes(
    observations: Iterable[Observation], *, timing: Envelope | None
) -> tuple[CoveredShape, ...]:
    """Derive runtime coverage from a fitted cohort's complete observations.

    Only accept a shape with resource evidence for each measured variant. An
    effective period requires a validated timing model and an internal path in
    every variant. Dense designs retain the exact encoded constant weight matrix.
    """
    grouped: dict[GraphShape, list[Observation]] = {}
    for observation in observations:
        case = observation.case
        form = None if case.form is None else case.form.partition("_")[0]
        identity = GraphShape(
            case.family,
            case.geometry,
            form,
            case.signed,
            case.constant_bits,
            _dense_weight_digest(case),
        )
        grouped.setdefault(identity, []).append(observation)
    return tuple(
        CoveredShape(
            shape,
            has_internal_path=timing is not None
            and all(row.internal_period_ns is not None for row in rows),
        )
        for shape, rows in grouped.items()
        if all(row.resources is not None for row in rows)
    )


def measurement_samples(
    observations: Iterable[Observation],
    *,
    features: Callable[[CaseIdentity], tuple[float, ...]],
    quantity: Callable[[Observation], float | None],
) -> MeasurementSamples:
    """Use the frozen fit roles and keep identical emitted RTL out of holdout.

    Repeated observations within a cohort contribute their worst result. An
    overlapping held-out row never adjusts the fitting quantity. Rows without
    the requested measurement remain accounted for separately.
    """
    training: dict[str, Sample] = {}
    validation: dict[str, Sample] = {}
    validation_counts: dict[str, int] = {}
    unmeasured = 0
    for observation in observations:
        observed = quantity(observation)
        if observed is None:
            unmeasured += 1
            continue
        digest = observation.logic_sha256
        if digest is None:
            raise ValueError(f"Observation {observation.index} lacks emitted RTL identity")
        if not math.isfinite(observed) or observed < 0:
            raise ValueError(f"Observation {observation.index} has an invalid measured value")
        feature_vector = features(observation.case)
        prior = training.get(digest) or validation.get(digest)
        if prior is not None and prior.features != feature_vector:
            raise ValueError(f"Emitted RTL {digest} has conflicting calibration features")
        cohort = training if observation.case.role == "fit" else validation
        prior = cohort.get(digest)
        if prior is None or observed > prior.observed:
            cohort[digest] = Sample(digest, feature_vector, observed)
        if cohort is validation:
            validation_counts[digest] = validation_counts.get(digest, 0) + 1
    overlap = training.keys() & validation.keys()
    return MeasurementSamples(
        training=tuple(training[key] for key in sorted(training)),
        validation=tuple(validation[key] for key in sorted(validation.keys() - overlap)),
        overlapping_validation_rows=sum(validation_counts[key] for key in overlap),
        unmeasured_rows=unmeasured,
    )


@dataclass(frozen=True, slots=True)
class Envelope:
    """Nonnegative coefficients of an independently checked static estimate."""

    coefficients: tuple[float, ...]
    fit_count: int
    validation_count: int

    def evaluate(self, features: tuple[float, ...]) -> float:
        """Return the upper estimate for one measured-domain feature vector."""
        if any(not math.isfinite(feature) or feature < 0 for feature in features):
            raise ValueError("Estimate features must be finite and nonnegative")
        try:
            estimate = math.fsum(
                feature * coefficient
                for feature, coefficient in zip(features, self.coefficients, strict=True)
            )
        except OverflowError as error:
            raise ValueError("The envelope cannot estimate this feature vector") from error
        if not math.isfinite(estimate):
            raise ValueError("The envelope estimate is not finite")
        return estimate


@dataclass(frozen=True, slots=True)
class ResourceEnvelopes:
    """Independently checked bounds in the device's native resource units."""

    logic: Envelope
    registers: Envelope
    memory_units: Envelope
    dsps: Envelope
    memory_units_per_block: Literal[1, 2]

    def evaluate(
        self, features: tuple[float, ...], *, logic_features: tuple[float, ...] | None = None
    ) -> ResourceCounts:
        """Round each bound up to the physical allocation granularity."""
        return ResourceCounts(
            logic=math.ceil(
                self.logic.evaluate(features if logic_features is None else logic_features)
            ),
            registers=math.ceil(self.registers.evaluate(features)),
            memory=(math.ceil(self.memory_units.evaluate(features)) / self.memory_units_per_block),
            dsps=math.ceil(self.dsps.evaluate(features)),
        )


def fit_resource_envelopes(
    observations: Sequence[Observation],
    *,
    memory_units_per_block: Literal[1, 2],
    margin: float,
    features: Callable[[CaseIdentity], tuple[float, ...]] = calibration_features,
    logic_features: Callable[[CaseIdentity], tuple[float, ...]] | None = None,
) -> ResourceEnvelopes:
    """Fit and validate one bound per available resource in one graph domain.

    Pass one unit per DP16KD block for ECP5 and two units per BRAM36 tile
    for Vivado. Core counts can qualify even when a timing route failed.
    Supply `logic_features` when the logic envelope uses a different basis.
    """
    if memory_units_per_block not in (1, 2):
        raise ValueError("Memory granularity must be a whole or half block")

    def fit_quantity(
        quantity: Callable[[ResourceCounts], float],
        select_features: Callable[[CaseIdentity], tuple[float, ...]] = features,
    ) -> Envelope:
        def observed(observation: Observation) -> float | None:
            counts = observation.resources
            return None if counts is None else quantity(counts)

        samples = measurement_samples(observations, features=select_features, quantity=observed)
        return fit_upper_envelope(samples.training, samples.validation, margin=margin)

    def memory_units(counts: ResourceCounts) -> float:
        units = float(counts.memory) * memory_units_per_block
        if not units.is_integer():
            raise ValueError("A measured memory count violates the device's allocation granularity")
        return units

    selected_logic_features = features if logic_features is None else logic_features
    return ResourceEnvelopes(
        logic=fit_quantity(lambda counts: counts.logic, selected_logic_features),
        registers=fit_quantity(lambda counts: counts.registers),
        memory_units=fit_quantity(memory_units),
        dsps=fit_quantity(lambda counts: counts.dsps),
        memory_units_per_block=memory_units_per_block,
    )


def fit_internal_timing(
    observations: Iterable[Observation],
    *,
    margin: float,
    features: Callable[[CaseIdentity], tuple[float, ...]] = calibration_features,
) -> Envelope | None:
    """Fit the effective period only when measurements contain internal paths.

    A domain with no observed path has no timing estimate. If any timed
    designs exist, fitting and independent validation paths must both be
    present and all observed periods must fit the bound.
    """
    samples = measurement_samples(
        observations, features=features, quantity=lambda row: row.internal_period_ns
    )
    if not samples.training and not samples.validation:
        return None
    return fit_upper_envelope(samples.training, samples.validation, margin=margin)


def fit_synapse_division_timing(
    observations: Sequence[Observation], *, margin: float
) -> tuple[Envelope, float]:
    """Validate synapse timing with a floor fitted only on constant-division designs."""
    if any(row.case.family != "synapse" for row in observations):
        raise ValueError("A synapse timing floor requires only synapse measurements")
    samples = measurement_samples(
        observations, features=calibration_features, quantity=lambda row: row.internal_period_ns
    )
    division_periods = [sample.observed for sample in samples.training if sample.features[2] > 0]
    if not division_periods:
        raise ValueError("A synapse timing floor requires measured constant-division training")
    floor = margin * max(division_periods)
    if not math.isfinite(floor) or floor <= 0:
        raise ValueError("The constant-division timing floor must be finite and positive")

    def timing_floor(sample: Sample) -> float:
        return floor if sample.features[2] > 0 else 0.0

    return (
        fit_upper_envelope(
            samples.training, samples.validation, margin=margin, minimum_bound=timing_floor
        ),
        floor,
    )


def _validate_samples(samples: Sequence[Sample], width: int) -> None:
    for sample in samples:
        if len(sample.features) != width:
            raise ValueError(f"{sample.name}: feature width differs from the fit")
        if any(not math.isfinite(value) or value < 0 for value in sample.features):
            raise ValueError(f"{sample.name}: features must be finite and nonnegative")
        if not math.isfinite(sample.observed) or sample.observed < 0:
            raise ValueError(f"{sample.name}: recorded observation is invalid")


def _cover_training(envelope: Envelope, training: Sequence[Sample], margin: float) -> Envelope:
    factor = 1.0
    for sample in training:
        if sample.observed == 0:
            continue
        bound = envelope.evaluate(sample.features)
        if bound <= 0:
            raise ValueError(f"{sample.name}: fit yielded no estimate for a positive observation")
        factor = max(factor, sample.observed / bound)
    coefficients = tuple(value * factor * margin for value in envelope.coefficients)
    if not all(math.isfinite(coefficient) for coefficient in coefficients):
        raise ValueError("The calibration margin yields a non-finite coefficient")
    return Envelope(coefficients, envelope.fit_count, envelope.validation_count)


def fit_upper_envelope(
    training: Sequence[Sample],
    validation: Sequence[Sample],
    *,
    margin: float,
    minimum_bound: Callable[[Sample], float] | None = None,
) -> Envelope:
    """Fit the tight mean upper estimate with nonnegative coefficients.

    Parameters
    ----------
    training : Sequence[Sample]
        Designs that may constrain the linear fit.
    validation : Sequence[Sample]
        Independent designs checked after fitting. Their values never enter
        the optimiser or adjust the fitted coefficients.
    margin : float
        Predeclared multiplicative margin, at least one.
    minimum_bound : Callable[[Sample], float] | None, default=None
        Optional training-derived lower limit on the estimate, evaluated by geometry.

    Returns
    -------
    Envelope
        The fitted coefficients and the numbers of observations checked.

    Raises
    ------
    ValueError
        If the samples overlap, the fit is underdetermined, or either cohort
        contains a measured value above the resulting bound.
    """
    if not training or not validation:
        raise ValueError("Both fitting and independent validation observations are required")
    if not math.isfinite(margin) or margin < 1:
        raise ValueError("The calibration margin must be finite and at least one")
    width = len(training[0].features)
    if width == 0 or len(training) < width:
        raise ValueError("Too few measured designs for the selected features")
    samples = (*training, *validation)
    if len({sample.name for sample in samples}) != len(samples):
        raise ValueError("Fitting and validation design identities must be distinct")
    _validate_samples(samples, width)

    design = np.asarray([sample.features for sample in training], dtype=np.float64)
    scale = design.max(axis=0)
    if np.any(scale == 0):
        raise ValueError("The fitting designs do not exercise every feature")
    normalized = design / scale
    if np.linalg.matrix_rank(normalized) != width:
        raise ValueError("The fitting designs do not identify independent coefficients")
    observed = np.asarray([sample.observed for sample in training], dtype=np.float64)
    result = linprog(
        normalized.mean(axis=0),
        A_ub=-normalized,
        b_ub=-observed,
        bounds=(0.0, None),
        method="highs",
    )
    if not result.success:
        raise ValueError(f"Unable to fit a nonnegative upper envelope: {result.message}")
    coefficients = tuple(float(value) for value in np.maximum(result.x, 0.0) / scale)
    if not all(math.isfinite(coefficient) for coefficient in coefficients):
        raise ValueError("The fitted envelope has a non-finite coefficient")
    fit = _cover_training(Envelope(coefficients, len(training), len(validation)), training, margin)
    for sample in samples:
        predicted = fit.evaluate(sample.features)
        if minimum_bound is not None:
            predicted = max(predicted, minimum_bound(sample))
        tolerance = math.ulp(max(1.0, sample.observed, predicted))
        if sample.observed - predicted > tolerance:
            raise ValueError(
                f"{sample.name}: measured {sample.observed:g} exceeds the "
                f"calibrated estimate {predicted:g}"
            )
    return fit
