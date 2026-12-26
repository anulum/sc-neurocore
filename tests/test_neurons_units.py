# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the optional pint dimensional-unit helpers

"""Contracts for the optional pint-based dimensional-unit helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.neurons import _units
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

_UR = _units.UNIT_REGISTRY


@pytest.mark.parametrize("fn_name", ["exp", "log", "sin", "cos", "tanh", "sinh", "cosh", "sigmoid"])
def test_namespace_math_functions_reduce_dimensionless_quantities(fn_name: str) -> None:
    """Each transcendental in the quantity namespace consumes a dimensionless quantity."""
    namespace = _units.build_quantity_namespace()

    result = namespace[fn_name](1.5 * _UR.dimensionless)

    assert _units.is_quantity(result)


def test_sqrt_handles_dimensional_quantity_and_plain_float() -> None:
    """_sqrt roots a dimensional quantity (carrying units) and a bare float."""
    assert _units._sqrt(4.0 * _UR.metre).magnitude == pytest.approx(2.0)
    assert _units._sqrt(9.0).magnitude == pytest.approx(3.0)


def test_validate_expression_evaluates_and_checks_expected_units() -> None:
    """validate_quantity_expression evaluates an expression and verifies expected units."""
    namespace = _units.build_quantity_namespace()
    env = {"x": 2.0 * _UR.dimensionless, **namespace}

    assert _units.is_quantity(_units.validate_quantity_expression("exp(x)", env, label="t"))

    checked = _units.validate_quantity_expression(
        "x", {"x": 3.0 * _UR.metre}, expected_quantity=1.0 * _UR.metre, label="t"
    )
    assert checked.magnitude == pytest.approx(3.0)


def test_validate_expression_rejects_non_quantity_against_expected() -> None:
    """A bare number cannot satisfy an expected dimensional quantity."""
    with pytest.raises(_units.DimensionalError):
        _units.validate_quantity_expression(
            "x", {"x": 5.0}, expected_quantity=1.0 * _UR.metre, label="t"
        )


def test_validate_expression_maps_unknown_symbol_to_value_error() -> None:
    """An unknown symbol is reported as a ValueError naming the label."""
    with pytest.raises(ValueError, match="Unknown symbol"):
        _units.validate_quantity_expression("mystery", {}, label="t")


def test_validate_expression_propagates_dimensional_error() -> None:
    """A dimensional mismatch during evaluation propagates as DimensionalError."""
    with pytest.raises(_units.DimensionalError):
        _units.validate_quantity_expression(
            "a + b", {"a": 1.0 * _UR.metre, "b": 1.0 * _UR.second}, label="t"
        )


def test_validate_expression_wraps_other_errors() -> None:
    """A non-name, non-dimensional evaluation error is wrapped as a ValueError."""
    with pytest.raises(ValueError, match="Could not evaluate"):
        _units.validate_quantity_expression("1 / 0", {}, label="t")


def test_namespace_math_functions_accept_bare_floats() -> None:
    """A bare float passes through _dimensionless_magnitude's non-quantity branch."""
    namespace = _units.build_quantity_namespace()

    assert _units.is_quantity(namespace["exp"](0.0))


def test_clip_handles_quantity_and_plain_float() -> None:
    """_clip bounds a dimensional quantity in its own units and a bare float."""
    bounded_q = _units._clip(5.0 * _UR.metre, 1.0 * _UR.metre, 3.0 * _UR.metre)
    assert bounded_q.magnitude == pytest.approx(3.0)

    bounded_f = _units._clip(5.0, 1.0, 3.0)
    assert bounded_f.magnitude == pytest.approx(3.0)


def test_quantity_to_base_normalises_units() -> None:
    """quantity_to_base reduces a quantity to SI base units."""
    base = _units.quantity_to_base(2.0 * _UR.kilometre)
    assert base.magnitude == pytest.approx(2000.0)


def test_require_quantity_rejects_non_quantity() -> None:
    """require_quantity rejects a value that is not a pint Quantity under strict units."""
    with pytest.raises(ValueError, match="must be a pint Quantity"):
        _units.require_quantity(5.0, "weight")


def test_without_pint_strict_units_are_refused_and_plain_numbers_work(tmp_path: Path) -> None:
    """The refusal names the extra to install, and no value counts as a quantity.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an interpreter in which pint is not installed.
    """
    python = reduced_interpreter(tmp_path / "plain", withheld=["pint"])
    answer = run_in_reduced_interpreter(
        python,
        "import json\n"
        "from sc_neurocore.exceptions import SCDependencyError\n"
        "from sc_neurocore.neurons import _units\n"
        "from sc_neurocore.neurons.equation_builder import from_equations\n"
        "def neuron(**options):\n"
        "    return from_equations('dv/dt = I - v / tau', threshold='v > 1', reset='v = 0',\n"
        "        params={'tau': 10.0}, dt=0.5, **options)\n"
        "plain = neuron()\n"
        "spikes = [int(plain.step(I=1.0)) for _ in range(6)]\n"
        "try:\n"
        "    neuron(units='strict')\n"
        "except SCDependencyError as error:\n"
        "    refusal = str(error)\n"
        "print(json.dumps({'spikes': spikes, 'refusal': refusal, 'pint': _units.HAS_PINT,\n"
        "    'quantity': _units.is_quantity(1.0),\n"
        "    'mismatch': issubclass(_units.DimensionalError, ValueError)}))",
    )
    assert answer["pint"] is answer["quantity"] is False
    assert answer["mismatch"] is True
    assert answer["refusal"] == (
        "pint is not available. Install with: pip install sc-neurocore[units]"
    )
    # v runs 0.5, 0.975, 1.42625 and starts again at 0.
    assert answer["spikes"] == [0, 0, 1, 0, 0, 1]
