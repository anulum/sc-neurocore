# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Resource fitting through the native iCE40 compiler and router

"""Exercise the compiled resource fitter with real graphs and device checks."""

from __future__ import annotations

from functools import partial
import os
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.engine_requirement import require_engine

require_engine()

from sc_neurocore_engine.ir import ScGraph, parse_ir
from sc_neurocore.optimizer import fit_to_target
from tests.test_studio_resource_feedback import TOOL_TIMEOUT_S, real_flow


def _constant_dense(
    weights: list[NDArray[np.float64]], length: int, *, input_scalar: str = "fixed<4,3>"
) -> ScGraph:
    """Build a Dense graph from the supplied constant matrix and stream length."""
    outputs, inputs = weights[0].shape
    values = weights[0].ravel().tolist()
    return parse_ir(f"""sc.graph @fit_dense {{
  %0 = sc.input "pixels" : vec<{input_scalar},{inputs}>
  %1 = sc.constant {values} : vec<fixed<16,3>,{len(values)}>
  %2 = sc.constant 16 : fixed<16,8>
  %3 = sc.constant 256 : fixed<16,8>
  %4 = sc.dense_forward %0, weights=%1, leak=%2, gain=%3, ni={inputs}, nn={outputs}, len={length}, dw=16, input_seed=9029, weight_seed=9030, y_min=0, y_max=300 : vec<bool,{outputs}>
  sc.output "spikes" %4
}}""")


def test_compiled_fit_refuses_ambiguous_target_or_missing_settings() -> None:
    """A compiled graph needs an explicit UP5K target and valid tool settings."""
    weights = [np.ones((3, 1))]
    with pytest.raises(ValueError, match="compiled fitting requires target="):
        fit_to_target([(1, 3)], weights, graph_factory=_constant_dense)
    with pytest.raises(ValueError, match="finite positive timeout_seconds"):
        fit_to_target([(1, 3)], weights, target="ice40:UP5K", graph_factory=_constant_dense)
    with pytest.raises(ValueError, match="finite positive timeout_seconds"):
        fit_to_target(
            [(1, 3)],
            weights,
            target="ice40:UP5K",
            graph_factory=_constant_dense,
            timeout_seconds=True,
        )
    with pytest.raises(ValueError, match="non-negative attempts"):
        fit_to_target(
            [(1, 3)],
            weights,
            target="ice40:UP5K",
            graph_factory=_constant_dense,
            timeout_seconds=TOOL_TIMEOUT_S,
            max_iterations=-1,
        )


@pytest.mark.parametrize(
    ("attempts", "clock", "length"), [(True, 12, 256), (10, True, 256), (10, 12, True)]
)
def test_compiled_fit_refuses_boolean_tool_settings(attempts: int, clock: int, length: int) -> None:
    """A Boolean cannot stand for a candidate count, clock or stream length."""
    with pytest.raises(ValueError, match="non-negative attempts"):
        fit_to_target(
            [(1, 3)],
            [np.ones((3, 1))],
            target="ice40:UP5K",
            graph_factory=_constant_dense,
            timeout_seconds=TOOL_TIMEOUT_S,
            max_iterations=attempts,
            clock_mhz=clock,
            initial_bitstream_length=length,
        )


def test_missing_tools_leave_fit_undetermined(tmp_path: Path) -> None:
    """Missing synthesis tools preserve the original graph and leave counts absent."""
    weights = [np.ones((3, 1))]
    path = os.environ.get("PATH")
    os.environ["PATH"] = str(tmp_path)
    try:
        result = fit_to_target(
            [(1, 3)],
            weights,
            target="ice40:UP5K",
            graph_factory=_constant_dense,
            timeout_seconds=TOOL_TIMEOUT_S,
        )
    finally:
        if path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = path
    assert not result.fits
    assert result.final_luts is None and result.final_logic_cells is None
    summary = result.summary()
    assert "undetermined" in result.reason
    assert "Fits: UNDETERMINED" in summary
    assert "LUTs: unavailable" in summary
    assert result.compiled_graph is not None
    assert result.compiled_graph.to_text() == _constant_dense(weights, 256).to_text()
    assert result.steps == []


@real_flow
def test_already_fitting_graph_keeps_the_baseline() -> None:
    """The original weights and graph are returned when the device checks pass."""
    weights = [np.full((3, 1), 0.75)]
    result = fit_to_target(
        [(1, 3)],
        weights,
        target="ice40:UP5K",
        graph_factory=_constant_dense,
        timeout_seconds=TOOL_TIMEOUT_S,
        max_iterations=0,
    )
    assert result.fits
    assert result.steps == []
    assert result.final_logic_cells is not None
    assert f"Core logic cells: {result.final_logic_cells:,}" in result.summary()
    assert result.compiled_graph is not None
    assert result.compiled_graph.to_text() == _constant_dense(weights, 256).to_text()
    np.testing.assert_array_equal(result.optimized_weights[0], weights[0])


@real_flow
def test_pruned_constant_graph_fits_the_package_capacity_and_clock() -> None:
    """A pin-compatible over-capacity Dense graph fits after pruning constants."""
    weights = [
        np.array([0.125 if i % 2 == 0 else 0.375 + 0.125 * (i % 5) for i in range(32)]).reshape(
            32, 1
        )
    ]
    before = weights[0].copy()
    result = fit_to_target(
        [(1, 32)],
        weights,
        target="ice40:UP5K",
        graph_factory=_constant_dense,
        timeout_seconds=TOOL_TIMEOUT_S,
    )
    assert result.fits, result.summary()
    (step,) = result.steps
    assert step.action.startswith("Prune")
    assert step.logic_cells_before is not None and step.logic_cells_before > result.target_luts
    assert step.logic_cells_after is not None and step.logic_cells_after < result.target_luts
    assert result.final_logic_cells == step.logic_cells_after
    assert result.routing_evidence is not None
    assert result.routing_evidence["verdict"] == "pass"
    assert result.compiled_graph is not None
    assert (
        result.compiled_graph.to_text() == _constant_dense(result.optimized_weights, 256).to_text()
    )
    np.testing.assert_array_equal(result.optimized_weights[0][::2], 0.0)
    np.testing.assert_array_equal(result.optimized_weights[0][1::2], before[1::2])
    np.testing.assert_array_equal(weights[0], before)


@real_flow
def test_fewer_cells_do_not_waive_the_package_pin_limit() -> None:
    """An otherwise usable route cannot make an oversized port interface fit."""
    weights = [np.array([0.125 if i % 2 == 0 else 0.75 for i in range(22)]).reshape(22, 1)]
    result = fit_to_target(
        [(1, 22)],
        weights,
        target="ice40:UP5K",
        graph_factory=partial(_constant_dense, input_scalar="rate"),
        timeout_seconds=TOOL_TIMEOUT_S,
        max_iterations=7,
    )
    assert not result.fits
    assert result.steps == []
    assert result.routing_evidence is not None
    assert result.routing_evidence["verdict"] == "violation"
    assert "40 port bits for 39 SG48 pins" in repr(result.routing_evidence["checks"])
    np.testing.assert_array_equal(result.optimized_weights[0], weights[0])
