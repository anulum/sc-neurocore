# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — valid batches of the rate-adaptation and McKean models for their tests
"""What the tests of the rate-adaptation and McKean models share: valid arguments and what the models refuse."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RateModelBatch:
    """One valid batch of a model.

    Attributes
    ----------
    parameters : dict[str, float]
        State and parameters by name, in the order in which the Go and Mojo wrappers take them.
    traces : dict[str, list[float]]
        Input traces by name, in the order of the arguments of every wrapper.
    """

    parameters: dict[str, float]
    traces: dict[str, list[float]]


BATCHES = {
    "benda_herz": RateModelBatch(
        {
            "a": 0.4,
            "phase": 0.99,
            "onset_gain": 55.0,
            "rheobase": 0.2,
            "adaptation_slope": 0.12,
            "tau_a": 80.0,
            "dt": 0.25,
        },
        {"currents": [4.0, 0.0, 9.0, 2.5]},
    ),
    "sc_stochastic_rate_adaptation": RateModelBatch(
        {
            "a": 0.7,
            "f_max": 180.0,
            "beta": 0.12,
            "i_half": 4.0,
            "tau_a": 90.0,
            "delta_a": 0.4,
            "dt": 1.5,
        },
        {"currents": [12.0, 0.0, 30.0, 25.0], "uniforms": [0.0, 0.9, 0.2, 0.3]},
    ),
    "mckean": RateModelBatch(
        {"v": 0.1, "w": -0.05, "a": 0.3, "lambda_": 1.5, "mu": 2.0, "b": 0.02, "dt": 0.2},
        {"currents": [3.0, 0.0, 3.0, -0.2]},
    ),
}


@dataclass(frozen=True)
class RefusedBatch:
    """A batch whose arguments are all valid and whose recurrence reaches a state that the model refuses.

    Attributes
    ----------
    model : str
        One of the models in :data:`BATCHES`.
    changed : dict[str, float]
        State and parameters that differ from the defaults of the model.
    current : float
        The drive of the step that is refused.
    lanes : tuple[str, ...], default=("python", "rust", "julia", "go", "mojo")
        The backends that notice it.
    """

    model: str
    changed: dict[str, float]
    current: float
    lanes: tuple[str, ...] = ("python", "rust", "julia", "go", "mojo")


_WITHOUT_ENGINE = ("python", "julia", "go", "mojo")

#: The compiled engine looks only at the end of a Runge-Kutta step, not at the stages within it.
REFUSED = {
    "Benda-Herz phase beyond one event in a step": RefusedBatch("benda_herz", {}, 1.0e8),
    "Benda-Herz onset rate beyond the numbers": RefusedBatch(
        "benda_herz", {"onset_gain": 1.0e200}, 1.0e300
    ),
    "Benda-Herz adaptation beyond the numbers": RefusedBatch(
        "benda_herz", {"onset_gain": 1.0e150, "adaptation_slope": 1.0e10}, 1.0e300
    ),
    "Benda-Herz adaptation below zero within a step": RefusedBatch(
        "benda_herz", {"a": 1.0, "tau_a": 0.1, "dt": 0.3}, 0.0, _WITHOUT_ENGINE
    ),
    "Benda-Herz effective current beyond the numbers": RefusedBatch(
        "benda_herz", {"a": 1.7e308, "adaptation_slope": 0.0}, -1.7e308, _WITHOUT_ENGINE
    ),
    "SC rate adaptation beyond the numbers": RefusedBatch(
        "sc_stochastic_rate_adaptation", {"f_max": 1.0e200, "delta_a": 1.0e200}, 100.0
    ),
    "SC rate adaptation below zero within a step": RefusedBatch(
        "sc_stochastic_rate_adaptation",
        {"a": 10.0, "tau_a": 1.0, "delta_a": 0.0, "dt": 10.0},
        0.0,
        _WITHOUT_ENGINE,
    ),
    "McKean voltage beyond its bound": RefusedBatch("mckean", {}, 1.0e9),
    "McKean voltage beyond the numbers": RefusedBatch("mckean", {}, 1.0e308),
    "McKean recovery beyond its bound": RefusedBatch(
        "mckean", {"v": 1.0, "b": 2.0e9, "dt": 1.0e-3}, 0.0
    ),
}

__all__ = ["BATCHES", "REFUSED", "RateModelBatch", "RefusedBatch"]
