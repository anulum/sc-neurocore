# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Jansen–Rit accelerator dispatch contracts

"""Cover selection, validation, and malformed-native-result boundaries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.accel import jansen_rit as backends

_PARAMETERS = (
    0.1,
    0.2,
    0.3,
    -0.4,
    -0.1,
    0.5,
    3.25,
    22.0,
    100.0,
    50.0,
    135.0,
    2.5,
    6.0,
    0.56,
    0.0001,
)


def test_an_unknown_backend_is_refused() -> None:
    """The name is refused before anything is computed."""
    with pytest.raises(ValueError, match="unknown Jansen–Rit backend"):
        backends.simulate_jansen_rit(*_PARAMETERS, [220.0], backend="fortran")


def test_input_shape_and_finiteness_are_fail_closed() -> None:
    """A table and a value that is not finite are refused by their reason."""
    with pytest.raises(ValueError, match="one-dimensional"):
        backends.simulate_jansen_rit(*_PARAMETERS, np.zeros((2, 2)), backend="python")
    with pytest.raises(ValueError, match="finite"):
        backends.simulate_jansen_rit(*_PARAMETERS, [220.0, np.nan], backend="python")


def test_python_floor_is_always_available() -> None:
    """Python is always there, an unknown name never."""
    assert backends.backend_available("python")
    assert not backends.backend_available("unknown")


@pytest.mark.parametrize("key", ("y0", "eeg"))
def test_result_validator_rejects_wrong_trace_shape(key: str) -> None:
    """A trace has one value for each step."""
    result: dict[str, Any] = dict(
        backends.simulate_python(*_PARAMETERS, np.asarray([120.0, 220.0]))
    )
    result[key] = np.zeros(1)
    with pytest.raises(FloatingPointError, match="malformed"):
        backends.normalise_result(result, n_steps=2, initial=_PARAMETERS[:6])


def test_result_validator_rejects_nonfinite_trace() -> None:
    """One value that is not finite refuses the whole result."""
    result: dict[str, Any] = dict(
        backends.simulate_python(*_PARAMETERS, np.asarray([120.0, 220.0]))
    )
    result["y4"] = np.asarray([0.0, np.inf])
    with pytest.raises(FloatingPointError, match="non-finite y4"):
        backends.normalise_result(result, n_steps=2, initial=_PARAMETERS[:6])


def test_result_validator_rejects_missing_trace() -> None:
    """A result without one of its traces is not a result."""
    result: dict[str, Any] = dict(
        backends.simulate_python(*_PARAMETERS, np.asarray([120.0, 220.0]))
    )
    del result["y0"]
    with pytest.raises(FloatingPointError, match="invalid y0 trace"):
        backends.normalise_result(result, n_steps=2, initial=_PARAMETERS[:6])


def test_result_validator_enforces_eeg_identity() -> None:
    """The output is the difference of the two postsynaptic potentials."""
    result: dict[str, Any] = dict(
        backends.simulate_python(*_PARAMETERS, np.asarray([120.0, 220.0]))
    )
    result["eeg"] = np.asarray(result["eeg"]) + 1.0
    with pytest.raises(FloatingPointError, match="EEG trace disagrees"):
        backends.normalise_result(result, n_steps=2, initial=_PARAMETERS[:6])


def test_result_validator_enforces_final_trace_consistency() -> None:
    """The final state is the end of the trace."""
    result: dict[str, Any] = dict(
        backends.simulate_python(*_PARAMETERS, np.asarray([120.0, 220.0]))
    )
    result["y2_final"] = float(result["y2_final"]) + 1.0
    with pytest.raises(FloatingPointError, match="y2_final disagrees"):
        backends.normalise_result(result, n_steps=2, initial=_PARAMETERS[:6])


def test_result_validator_rejects_missing_or_nonfinite_final_state() -> None:
    """Every final value is there and finite."""
    missing: dict[str, Any] = dict(
        backends.simulate_python(*_PARAMETERS, np.asarray([120.0, 220.0]))
    )
    del missing["y0_final"]
    with pytest.raises(FloatingPointError, match="invalid y0_final"):
        backends.normalise_result(missing, n_steps=2, initial=_PARAMETERS[:6])

    nonfinite: dict[str, Any] = dict(
        backends.simulate_python(*_PARAMETERS, np.asarray([120.0, 220.0]))
    )
    nonfinite["y3_final"] = np.inf
    with pytest.raises(FloatingPointError, match="non-finite y3_final"):
        backends.normalise_result(nonfinite, n_steps=2, initial=_PARAMETERS[:6])
