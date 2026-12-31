# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for strict dimensional checking in EquationNeuron

"""Authored equations with units are checked before they run or reach hardware."""

from __future__ import annotations

from pathlib import Path

import pint
import pytest

from sc_neurocore.compiler.equation_compiler import equation_to_fpga
from sc_neurocore.neurons import _units as units
from sc_neurocore.neurons._units import DimensionalError
from sc_neurocore.neurons.equation_builder import from_equations
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

UNIT_REGISTRY = pint.UnitRegistry()
MEGAOHM = 1e6 * UNIT_REGISTRY.ohm


def test_strict_units_accept_dimensionally_coherent_equation() -> None:
    """A leaky neuron with coherent units runs, fires and keeps its voltage in millivolts."""
    neuron = from_equations(
        "dv/dt = (-(v - E_L) + R * I) / tau_m",
        threshold="v > v_threshold",
        reset="v = v_reset",
        params={
            "E_L": -65.0 * UNIT_REGISTRY.millivolt,
            "R": 100.0 * MEGAOHM,
            "tau_m": 10.0 * UNIT_REGISTRY.millisecond,
        },
        init={"v": -65.0 * UNIT_REGISTRY.millivolt},
        constants={
            "v_threshold": -50.0 * UNIT_REGISTRY.millivolt,
            "v_reset": -65.0 * UNIT_REGISTRY.millivolt,
        },
        dt=0.1 * UNIT_REGISTRY.millisecond,
        units="strict",
        input_unit=1.0 * UNIT_REGISTRY.nanoampere,
    )

    spikes = sum(neuron.step(I=2.0 * UNIT_REGISTRY.nanoampere) for _ in range(200))
    state = neuron.get_state()

    assert spikes > 0
    assert str(state["v"].units) == "millivolt"


def test_strict_units_reject_incoherent_tau_dimension() -> None:
    """A time constant with the dimension of a voltage is refused."""
    with pytest.raises(DimensionalError):
        from_equations(
            "dv/dt = (-(v - E_L) + R * I) / tau_m",
            threshold="v > v_threshold",
            reset="v = v_reset",
            params={
                "E_L": -65.0 * UNIT_REGISTRY.millivolt,
                "R": 100.0 * MEGAOHM,
                "tau_m": 10.0 * UNIT_REGISTRY.picoampere / UNIT_REGISTRY.nanosiemens,
            },
            init={"v": -65.0 * UNIT_REGISTRY.millivolt},
            constants={
                "v_threshold": -50.0 * UNIT_REGISTRY.millivolt,
                "v_reset": -65.0 * UNIT_REGISTRY.millivolt,
            },
            dt=0.1 * UNIT_REGISTRY.millisecond,
            units="strict",
            input_unit=1.0 * UNIT_REGISTRY.nanoampere,
        )


def test_default_units_path_stays_numeric() -> None:
    """Without strict units the state is a plain number."""
    neuron = from_equations(
        "dv/dt = -(v - v_rest) / tau_m + I",
        params={"v_rest": 0.0, "tau_m": 10.0},
        init={"v": 0.0},
        dt=0.1,
        units="none",
    )

    for _ in range(50):
        neuron.step(I=1.0)

    assert isinstance(neuron.get_state()["v"], float)


def test_strict_units_require_input_unit_when_input_is_referenced() -> None:
    """An equation that reads the input needs the unit of the input."""
    with pytest.raises(ValueError, match="input_unit"):
        from_equations(
            "dv/dt = (-(v - E_L) + R * I) / tau_m",
            params={
                "E_L": -65.0 * UNIT_REGISTRY.millivolt,
                "R": 100.0 * MEGAOHM,
                "tau_m": 10.0 * UNIT_REGISTRY.millisecond,
            },
            init={"v": -65.0 * UNIT_REGISTRY.millivolt},
            dt=0.1 * UNIT_REGISTRY.millisecond,
            units="strict",
        )


def test_strict_units_reject_non_boolean_threshold_expression() -> None:
    """A threshold that is a quantity and no comparison is refused."""
    with pytest.raises(ValueError, match="Threshold expression must evaluate to a boolean"):
        from_equations(
            "dv/dt = (-(v - E_L) + R * I) / tau_m",
            threshold="v",
            params={
                "E_L": -65.0 * UNIT_REGISTRY.millivolt,
                "R": 100.0 * MEGAOHM,
                "tau_m": 10.0 * UNIT_REGISTRY.millisecond,
            },
            init={"v": -65.0 * UNIT_REGISTRY.millivolt},
            dt=0.1 * UNIT_REGISTRY.millisecond,
            units="strict",
            input_unit=1.0 * UNIT_REGISTRY.nanoampere,
        )


def test_strict_units_reject_dimensionally_invalid_reset_expression() -> None:
    """A reset that gives a voltage the value of a time is refused."""
    with pytest.raises(DimensionalError):
        from_equations(
            "dv/dt = (-(v - E_L) + R * I) / tau_m",
            threshold="v > v_threshold",
            reset="v = tau_m",
            params={
                "E_L": -65.0 * UNIT_REGISTRY.millivolt,
                "R": 100.0 * MEGAOHM,
                "tau_m": 10.0 * UNIT_REGISTRY.millisecond,
            },
            init={"v": -65.0 * UNIT_REGISTRY.millivolt},
            constants={"v_threshold": -50.0 * UNIT_REGISTRY.millivolt},
            dt=0.1 * UNIT_REGISTRY.millisecond,
            units="strict",
            input_unit=1.0 * UNIT_REGISTRY.nanoampere,
        )


def test_build_quantity_namespace_clip_preserves_units() -> None:
    """Clipping a voltage gives a voltage."""
    namespace = units.build_quantity_namespace()
    clipped = namespace["clip"](
        5.0 * UNIT_REGISTRY.millivolt,
        -1.0 * UNIT_REGISTRY.millivolt,
        2.0 * UNIT_REGISTRY.millivolt,
    )

    assert clipped.magnitude == 2.0
    assert str(clipped.units) == "millivolt"


def test_validate_quantity_expression_reports_unknown_symbol() -> None:
    """A name that nobody defined is reported."""
    env = units.build_quantity_namespace()
    env["v"] = 1.0 * UNIT_REGISTRY.millivolt

    with pytest.raises(ValueError, match="Unknown symbol"):
        units.validate_quantity_expression("missing_symbol + v", env, label="unknown symbol")


def test_validate_quantity_expression_rejects_scalar_when_quantity_is_expected() -> None:
    """A plain number is refused where a voltage is expected."""
    env = units.build_quantity_namespace()

    with pytest.raises(DimensionalError):
        units.validate_quantity_expression(
            "2.0",
            env,
            expected_quantity=1.0 * UNIT_REGISTRY.millivolt,
            label="scalar result",
        )


def test_require_pint_raises_dependency_error_when_backend_is_missing(tmp_path: Path) -> None:
    """Where pint is not installed, strict units are refused with the extra that brings it."""
    python = reduced_interpreter(tmp_path / "plain", withheld=["pint"])
    script = """
import json
from sc_neurocore.exceptions import SCDependencyError
from sc_neurocore.neurons._units import require_pint
try:
    require_pint()
except SCDependencyError as error:
    print(json.dumps({"refused": str(error)}))
"""
    refused = run_in_reduced_interpreter(python, script)["refused"]
    assert "pint is not available. Install with: pip install sc-neurocore[units]" in refused


def test_require_quantity_rejects_non_quantity_under_strict_units() -> None:
    """A plain number is no quantity under strict units."""
    with pytest.raises(ValueError, match="must be a pint Quantity"):
        units.require_quantity(1.0, "current")


def test_numeric_helper_paths_return_dimensionless_quantities() -> None:
    """Plain numbers go through the helper functions as dimensionless quantities."""
    namespace = units.build_quantity_namespace()

    sigmoid_hi = namespace["sigmoid"](1000.0)
    sigmoid_lo = namespace["sigmoid"](-1000.0)
    clipped = namespace["clip"](3.0, 0.0, 1.0)

    assert 0.99 <= float(sigmoid_hi.magnitude) <= 1.0
    assert 0.0 <= float(sigmoid_lo.magnitude) <= 0.01
    assert float(clipped.magnitude) == 1.0
    assert str(clipped.units) == "dimensionless"


def test_equation_to_fpga_accepts_strict_unit_checked_equation() -> None:
    """An equation with coherent units compiles, and its parameters reach the hardware module."""
    neuron, verilog = equation_to_fpga(
        "dx/dt = -x / tau",
        threshold="x > x_threshold",
        reset="x = x_reset",
        params={"tau": 10.0 * UNIT_REGISTRY.millisecond},
        init={"x": 1.0 * UNIT_REGISTRY.dimensionless},
        constants={
            "x_threshold": 2.0 * UNIT_REGISTRY.dimensionless,
            "x_reset": 0.0 * UNIT_REGISTRY.dimensionless,
        },
        dt=0.1 * UNIT_REGISTRY.millisecond,
        units="strict",
        module_name="strict_unit_decay",
        data_width=32,
        fraction=24,
    )

    assert neuron.units == "strict"
    assert "module strict_unit_decay" in verilog
    assert "parameter signed [31:0] P_TAU" in verilog
    assert "P_X_THRESHOLD" in verilog
    assert "P_X_RESET" in verilog


def test_equation_to_fpga_rejects_strict_unit_mismatch_before_rtl_emit() -> None:
    """An equation with incoherent units is refused before any hardware is written."""
    with pytest.raises(DimensionalError):
        equation_to_fpga(
            "dx/dt = -x / tau",
            params={"tau": 10.0 * UNIT_REGISTRY.millivolt},
            init={"x": 1.0 * UNIT_REGISTRY.dimensionless},
            dt=0.1 * UNIT_REGISTRY.millisecond,
            units="strict",
            module_name="bad_units",
            data_width=32,
            fraction=24,
        )


def test_strict_units_validate_an_expression_before_evaluating_it() -> None:
    """An expression that reaches for a private attribute is refused before it is evaluated."""
    # The strict-units check evaluated each expression before the neuron's AST
    # allowlist existed; a dunder chain reached eval and only failed later on
    # its dimensions. It is now refused by the allowlist itself.
    with pytest.raises(ValueError, match="Dunder attribute access '__class__' blocked"):
        from_equations(
            "dv/dt = (-(v - E_L)).__class__ / tau_m",
            threshold="v > v_threshold",
            reset="v = v_reset",
            params={"E_L": -65.0 * UNIT_REGISTRY.millivolt, "tau_m": 10.0 * UNIT_REGISTRY.ms},
            init={"v": -65.0 * UNIT_REGISTRY.millivolt},
            constants={
                "v_threshold": -50.0 * UNIT_REGISTRY.millivolt,
                "v_reset": -65.0 * UNIT_REGISTRY.millivolt,
            },
            dt=0.1 * UNIT_REGISTRY.millisecond,
            units="strict",
        )


@pytest.mark.parametrize(
    "expression",
    ["().__class__", "__import__('os')", "exec('1')", "[x for x in (1,)]", "lambda: 1"],
)
def test_the_quantity_sink_refuses_what_the_allowlist_refuses(expression: str) -> None:
    """The evaluation of quantities refuses the same constructs as the equations themselves."""
    from sc_neurocore.neurons._units import build_quantity_namespace, validate_quantity_expression

    with pytest.raises(ValueError, match="Unsafe AST node|Blocked function|Dunder attribute"):
        validate_quantity_expression(expression, build_quantity_namespace(), label="probe")


@pytest.mark.parametrize(
    "expression", ["'{0.__class__.__mro__}'.format(v)", "'{0[__builtins__]}'.format(g)"]
)
def test_the_quantity_sink_refuses_format_string_traversal(expression: str) -> None:
    """A format string cannot be used to reach other objects."""
    from sc_neurocore.neurons._units import build_quantity_namespace, validate_quantity_expression

    with pytest.raises(ValueError, match="Blocked string constant|Blocked attribute .format"):
        validate_quantity_expression(expression, build_quantity_namespace(), label="probe")
