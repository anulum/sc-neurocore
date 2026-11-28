# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — FPGA calibration model tests

"""Exercise calibration arithmetic and its independent-validation requirements."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal, cast

import numpy as np
import pytest

from tools.fpga_calibration_export import FittedCalibration, fit_calibration, render_calibrations
from tools.fpga_calibration_model import (
    Envelope,
    Sample,
    calibration_features,
    covered_shapes,
    fit_internal_timing,
    fit_resource_envelopes,
    fit_synapse_division_timing,
    fit_upper_envelope,
    measurement_samples,
)
from tools.fpga_calibration_observations import (
    CaseIdentity,
    Observation,
    ResourceCounts,
)


def _features(case: CaseIdentity) -> tuple[float, ...]:
    return (1.0, float(case.geometry[0]))


def _logic(observation: Observation) -> float | None:
    counts = observation.resources
    return None if counts is None else counts.logic


def test_calibration_features_follow_the_compiler_geometry() -> None:
    """Use identical model inputs for the four supported runtime graph forms."""
    for family, geometry, expected in (
        ("dense", (4, 3, 16), (1.0, 4.0, 3.0, 12.0, 48.0)),
        ("lif", (10,), (1.0, 10.0, 100.0)),
        ("synapse", (100,), (1.0, 7.0, 1.0, 5.0)),
        ("synapse", (128,), (1.0, 8.0, 0.0, 0.0)),
        ("word_sub", (16,), (1.0, 16.0)),
    ):
        case = CaseIdentity(family, geometry, "fit", None, None, None, None, None)
        assert calibration_features(case) == expected
    empty_stream = CaseIdentity("synapse", (0,), "fit", None, None, None, None, None)
    with pytest.raises(ValueError, match="Synapse length must be positive"):
        calibration_features(empty_stream)
    with pytest.raises(ValueError, match="No calibration features for recurrent"):
        calibration_features(replace(empty_stream, family="recurrent"))


@pytest.fixture()
def observations() -> tuple[Observation, ...]:
    """Construct a fully known arithmetic control for testing the fitting code."""
    cases = ((8, "fit"), (16, "fit"), (12, "held"))
    return tuple(
        Observation(
            index=index,
            case=CaseIdentity("word_add", (width,), role, None, None, "ports", False, None),
            logic_sha256=f"{index:064x}",
            harness_sha256=None,
            resources=ResourceCounts(width, width // 4, 0.5, 0),
            internal_period_ns=float(width),
            error=None,
        )
        for index, (width, role) in enumerate(cases)
    )


def test_vivado_dense_features_cannot_be_used_for_word_arithmetic(
    observations: tuple[Observation, ...],
) -> None:
    """Keep the width-aware Dense feature set out of the word calibration."""
    with pytest.raises(ValueError, match="require a Vivado Dense cohort"):
        fit_calibration(
            observations,
            part="xc7z020clg400-1",
            toolchain="Vivado 2025.2",
            reference_clock_mhz=100,
            resource_margin=1.2,
            timing_margin=1.2,
            use_dense_vivado_paths=True,
        )


def test_resource_models_preserve_allocation_granularity(
    observations: tuple[Observation, ...],
) -> None:
    """One RAMB18 is half a BRAM36 tile and cannot be half a DP16KD block."""
    bounds = fit_resource_envelopes(observations, memory_units_per_block=2, margin=1.0)
    assert bounds.evaluate((1.0, 12.0)) == ResourceCounts(12, 3, 0.5, 0)
    assert bounds.evaluate((1.0, 12.0), logic_features=(1.0, 16.0)) == ResourceCounts(16, 3, 0.5, 0)
    with pytest.raises(ValueError, match="allocation granularity"):
        fit_resource_envelopes(
            observations, features=_features, memory_units_per_block=1, margin=1.0
        )
    with pytest.raises(ValueError, match="must be a whole or half block"):
        fit_resource_envelopes(
            observations, memory_units_per_block=cast(Literal[1, 2], 3), margin=1.0
        )
    with pytest.raises(ValueError, match="identify independent coefficients"):
        fit_resource_envelopes(
            observations,
            features=lambda _case: (1.0, 8.0),
            memory_units_per_block=2,
            margin=1.0,
        )


def test_absent_timing_does_not_remove_area_and_partial_timing_needs_holdout(
    observations: tuple[Observation, ...],
) -> None:
    """Packed area survives absent paths, while timing requires independent paths."""
    untimed = tuple(replace(row, internal_period_ns=None) for row in observations)
    assert fit_internal_timing(untimed, features=_features, margin=1.0) is None
    assert fit_resource_envelopes(
        untimed, features=_features, memory_units_per_block=2, margin=1.0
    ) == fit_resource_envelopes(
        observations, features=_features, memory_units_per_block=2, margin=1.0
    )
    with pytest.raises(ValueError, match="independent validation"):
        fit_internal_timing((*observations[:2], untimed[2]), features=_features, margin=1.0)
    with pytest.raises(ValueError, match="exceeds the calibrated estimate"):
        fit_internal_timing(
            (*observations[:2], replace(observations[2], internal_period_ns=1000.0)),
            features=_features,
            margin=1.0,
        )


def test_same_rtl_in_both_roles_cannot_influence_the_fit(
    observations: tuple[Observation, ...],
) -> None:
    """A repeated fit design is removed from holdout and keeps its fit-side value."""
    source = observations[0]
    duplicate = replace(
        source,
        index=3,
        case=replace(source.case, role="held"),
        resources=ResourceCounts(1000, 9, 1.0, 1),
    )
    original = measurement_samples(observations, features=_features, quantity=_logic)
    checked = measurement_samples((*observations, duplicate), features=_features, quantity=_logic)
    assert checked.training == original.training
    assert checked.validation == original.validation
    assert checked.overlapping_validation_rows == 1


def test_repeated_routes_keep_the_slowest_period_in_each_cohort(
    observations: tuple[Observation, ...],
) -> None:
    """Multiple routes of the same RTL cannot hide a slower timing result."""
    training, _, held = observations
    repeat = replace(training, index=3, internal_period_ns=4.0)
    fitted = fit_internal_timing((*observations, repeat), margin=1.0)
    assert fitted == fit_internal_timing(observations, margin=1.0)

    slower = replace(held, index=4, internal_period_ns=13.0)
    for rows in ((*observations, slower), (slower, *observations)):
        with pytest.raises(ValueError, match="measured 13 exceeds the calibrated estimate 12"):
            fit_internal_timing(rows, margin=1.0)


def test_timing_cannot_fit_inconsistent_rtl_identity(
    observations: tuple[Observation, ...],
) -> None:
    """A measured period must identify one emitted design and feature vector."""
    training, _, held = observations
    for changed, reason in (
        (replace(held, logic_sha256=None), "lacks emitted RTL identity"),
        (
            replace(held, logic_sha256=training.logic_sha256),
            "has conflicting calibration features",
        ),
        (replace(held, internal_period_ns=float("nan")), "has an invalid measured value"),
    ):
        with pytest.raises(ValueError, match=reason):
            fit_internal_timing((*observations[:2], changed), margin=1.0)


def test_fit_refuses_invalid_or_nonidentifiable_measurements() -> None:
    """Check the numerical fit boundary before a solver can certify bad input."""
    first = Sample("fit_narrow", (1.0, 8.0), 8.0)
    second = Sample("fit_wide", (1.0, 16.0), 16.0)
    held = Sample("held_width", (1.0, 12.0), 12.0)
    for trained, checked, margin, reason in (
        ((first, second), held, 0.99, "margin must be finite and at least one"),
        ((first,), held, 1.0, "Too few measured designs"),
        ((first, second), replace(held, name=first.name), 1.0, "identities must be distinct"),
        ((first, second), replace(held, features=(1.0,)), 1.0, "feature width differs"),
        ((first, second), replace(held, features=(1.0, -1.0)), 1.0, "features must be finite"),
        ((first, second), replace(held, observed=float("inf")), 1.0, "observation is invalid"),
        (
            tuple(replace(row, features=(1.0, 0.0)) for row in (first, second)),
            held,
            1.0,
            "do not exercise every feature",
        ),
    ):
        with pytest.raises(ValueError, match=reason):
            fit_upper_envelope(trained, (checked,), margin=margin)
    fitted = fit_upper_envelope((first, second), (held,), margin=1.0)
    assert fitted.evaluate(held.features) == 12.0
    with pytest.raises(ValueError, match="Estimate features must be finite"):
        fitted.evaluate((1.0, float("nan")))


def test_fit_refuses_bounds_the_solver_or_rust_cannot_represent() -> None:
    """Exercise the live solver and prevent nonrepresentable fitted bounds."""
    for feature, observed, margin, reason in (
        (1.0, 1e-12, 1.0, "fit yielded no estimate for a positive observation"),
        (1.0, 2.0, 1e308, "calibration margin yields a non-finite coefficient"),
        (1.0, 1e30, 1.0, "Unable to fit a nonnegative upper envelope"),
        (1e-310, 2.0, 1.0, "fitted envelope has a non-finite coefficient"),
    ):
        training = Sample("fit", (feature,), observed)
        independent = replace(training, name="held")
        with np.errstate(over="ignore"), pytest.raises(ValueError, match=reason):
            fit_upper_envelope((training,), (independent,), margin=margin)

    oversized = Envelope((1e308, 1e308), fit_count=2, validation_count=1)
    with pytest.raises(ValueError, match="envelope cannot estimate this feature vector"):
        oversized.evaluate((1.0, 1.0))
    with pytest.raises(ValueError, match="envelope estimate is not finite"):
        oversized.evaluate((2.0, 0.0))


def test_division_timing_cannot_be_learned_from_shift_only_routes(
    observations: tuple[Observation, ...],
) -> None:
    """Require constant-division timing data from the actual fitting cohort."""
    with pytest.raises(ValueError, match="only synapse measurements"):
        fit_synapse_division_timing(observations, margin=1.2)
    shift_rows = tuple(
        replace(
            row,
            case=CaseIdentity("synapse", (length,), row.case.role, None, None, None, None, None),
        )
        for row, length in zip(observations, (64, 256, 128), strict=True)
    )
    with pytest.raises(ValueError, match="measured constant-division training"):
        fit_synapse_division_timing(shift_rows, margin=1.2)
    division = replace(shift_rows[0], case=replace(shift_rows[0].case, geometry=(80,)))
    with pytest.raises(
        ValueError, match="constant-division timing floor must be finite and positive"
    ):
        fit_synapse_division_timing(
            (replace(division, internal_period_ns=0.0), *shift_rows[1:]), margin=1.2
        )


def test_covered_forms_follow_resource_and_timing_evidence(
    observations: tuple[Observation, ...],
) -> None:
    """A missing path keeps measured area and a missing area excludes the shape."""
    timing = fit_internal_timing(observations, margin=1.0)
    assert timing is not None
    port = observations[0]
    left = replace(port, case=replace(port.case, form="lhs_ones", constant_bits=255))
    repeat_left = replace(
        left,
        case=replace(left.case, form="lhs_random0", role="held"),
        internal_period_ns=None,
    )
    right = replace(port, case=replace(left.case, form="rhs_ones"))
    unavailable_right = replace(right, resources=None, internal_period_ns=None, error="unmeasured")
    domain = covered_shapes((port, left, repeat_left, right, unavailable_right), timing=timing)
    assert len(domain) == 2
    assert domain[0].graph.operand_form == "ports" and domain[0].has_internal_path
    assert domain[1].graph.operand_form == "lhs" and domain[1].graph.constant_bits == 255
    assert domain[1].has_internal_path is False
    assert not covered_shapes((port,), timing=None)[0].has_internal_path
    dense = replace(
        port,
        case=CaseIdentity("dense", (2, 2, 16), "fit", "dense_fit", "fit", None, None, None),
    )
    folded = replace(
        dense,
        case=replace(dense.case, role="folded", name="dense_folded", weight_pattern="folded"),
        internal_period_ns=None,
    )
    dense_domain = covered_shapes((dense, folded), timing=timing)
    assert len(dense_domain) == 2
    assert dense_domain[0].graph.dense_weight_digest == bytes.fromhex(
        "5608bef4e47f93e189eabd0198409d60c1ba331899be7991846d4e4880a1f599"
    )
    assert dense_domain[0].graph.dense_weight_digest != dense_domain[1].graph.dense_weight_digest
    assert [shape.has_internal_path for shape in dense_domain] == [True, False]
    for recipe, reason in (
        (None, "must identify its authored weight pattern"),
        ("unrecorded", "Unknown calibration weight pattern"),
    ):
        invalid = replace(dense, case=replace(dense.case, weight_pattern=recipe))
        with pytest.raises(ValueError, match=reason):
            covered_shapes((invalid,), timing=timing)


@pytest.fixture()
def fitted_word_calibration(
    observations: tuple[Observation, ...],
) -> FittedCalibration:
    """Fit the common word cohort through the real exporter."""
    return fit_calibration(
        observations,
        part="xc7z020clg400-1",
        toolchain="Vivado 2025.2",
        reference_clock_mhz=100,
        resource_margin=1.0,
        timing_margin=1.0,
    )


def test_export_requires_independent_bounds_and_unique_measured_shapes(
    observations: tuple[Observation, ...], fitted_word_calibration: FittedCalibration
) -> None:
    """Render only measured geometry with validated coefficients and device units."""
    fit = fitted_word_calibration
    generated = render_calibrations((fit,))
    assert generated == render_calibrations((replace(fit, shapes=fit.shapes[::-1]),))
    assert "CalibrationDevice::Zynq7000" in generated
    assert "MemoryUnit::HalfBlock" in generated
    assert "word_shape(WordBinaryOp::Add," in generated
    assert generated.count("DistinctPorts, true)") == len(observations)
    with pytest.raises(ValueError, match="runtime shape is duplicated"):
        render_calibrations((fit, fit))
    with pytest.raises(ValueError, match="no validated internal path"):
        render_calibrations((replace(fit, timing=None),))
    unvalidated = replace(fit.resources.logic, validation_count=0)
    with pytest.raises(ValueError, match="lacks valid independent calibration"):
        render_calibrations((replace(fit, resources=replace(fit.resources, logic=unvalidated)),))

    for invalid, reason in (
        (replace(fit, part="xczu9eg-ffvb1156-2-e"), "No FPGA calibration device"),
        (
            replace(fit, resources=replace(fit.resources, memory_units_per_block=1)),
            "different memory unit",
        ),
        (replace(fit, reference_clock_mhz=0), "Reference clock must be a positive 32-bit integer"),
        (replace(fit, toolchain="Vivado\n2025.2"), "Toolchain provenance must be printable ASCII"),
        (replace(fit, division_timing_floor_ns=6.9), "requires validated synapse timing"),
        (replace(fit, shapes=()), "requires covered graph shapes"),
    ):
        with pytest.raises(ValueError, match=reason):
            render_calibrations((invalid,))


def test_rust_word_shape_requires_exact_operand_identity(
    fitted_word_calibration: FittedCalibration,
) -> None:
    """Keep the target table from admitting a different operation or constant."""
    fitted = fitted_word_calibration
    shape = fitted.shapes[0]
    for invalid, reason in (
        (replace(shape.graph, geometry=(0,)), "Graph geometry must be positive"),
        (replace(shape.graph, signed=None), "Unsupported graph shape"),
        (replace(shape.graph, operand_form="lhs"), "invalid operand identity"),
        (replace(shape.graph, operand_form="rhs", constant_bits=256), "invalid operand identity"),
    ):
        with pytest.raises(ValueError, match=reason):
            render_calibrations((replace(fitted, shapes=(replace(shape, graph=invalid),)),))


def test_rust_table_preserves_graph_family_and_dense_weight_identity(
    fitted_word_calibration: FittedCalibration,
) -> None:
    """Reject malformed outputs before a graph can enter the native table."""
    fitted = fitted_word_calibration
    exemplar = fitted.shapes[0]
    wrong_family = replace(exemplar, graph=replace(exemplar.graph, family="recurrent"))
    dense = replace(
        exemplar,
        graph=replace(exemplar.graph, family="dense", geometry=(2, 2, 16), operand_form=None),
    )
    for shapes, reason in (
        ((wrong_family,), "Unsupported calibration graph family"),
        ((exemplar, dense), "exactly one graph family"),
        ((dense,), "needs its encoded weight digest"),
    ):
        with pytest.raises(ValueError, match=reason):
            render_calibrations((replace(fitted, shapes=shapes),))


def test_lif_only_table_has_no_word_types_or_unmeasured_timing() -> None:
    """Render a qualified area-only table without unrelated Rust imports."""
    rows = tuple(
        Observation(
            index=index,
            case=CaseIdentity("lif", (width,), role, None, None, None, None, None),
            logic_sha256=f"{index:064x}",
            harness_sha256=None,
            resources=ResourceCounts(width, width, 0.0, 0),
            internal_period_ns=None,
            error=None,
        )
        for index, (width, role) in enumerate(((8, "fit"), (12, "fit"), (16, "fit"), (10, "held")))
    )
    fitted = fit_calibration(
        rows,
        part="LFE5U-25F-CABGA381-6",
        toolchain="Yosys and nextpnr",
        reference_clock_mhz=100,
        resource_margin=1.2,
        timing_margin=1.2,
    )
    table = render_calibrations((fitted,))
    assert "lif_shape(10, false)" in table
    assert "internal_period_ns: None" in table
    assert "WordOperands" not in table and "WordBinaryOp" not in table
