# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — valid and refused batches of the threshold neuron models for their tests
"""What the tests of the adaptive-threshold and sigma-delta models share: their batches."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThresholdModelBatch:
    """Batches of one model.

    Attributes
    ----------
    label : str
        How the refusals of the model name it.
    parameters : dict[str, float]
        Valid states and parameters, in the order in which the native wrappers take them.
    drive : list[float]
        An input that makes the model emit at least one event.
    traces : dict[str, str]
        Name of each state trace, with the name of its row in the source of the Go kernel.
    finals : dict[str, str]
        Name of each final state, with the name of its address in the source of the Go kernel.
    refused : dict[str, float]
        One value for each parameter that has one out of its range.
    leaves : dict[str, tuple[dict[str, float], list[float]]]
        Batches that drive the valid model out of its range: changed parameters and the input.
    """

    label: str
    parameters: dict[str, float]
    drive: list[float]
    traces: dict[str, str]
    finals: dict[str, str]
    refused: dict[str, float]
    leaves: dict[str, tuple[dict[str, float], list[float]]]


BATCHES = {
    "non_resetting_lif": ThresholdModelBatch(
        label="MAT(1)",
        parameters={
            "v": 1.0,
            "theta": 0.5,
            "refractory_remaining": 0.25,
            "omega": 18.0,
            "tau_m": 6.0,
            "tau_theta": 40.0,
            "alpha": 7.0,
            "resistance": 45.0,
            "refractory_period": 1.5,
            "dt": 0.5,
        },
        drive=[2.0] * 8,
        traces={"voltages": "voltages", "theta": "thresholds", "refractory": "refractory"},
        finals={
            "v_final": "vFinalPtr",
            "theta_final": "thetaFinalPtr",
            "refractory_final": "refractoryFinalPtr",
        },
        refused={
            "v": 201.0,
            "theta": -1.0,
            "refractory_remaining": 1.75,
            "omega": 2.0e9,
            "tau_m": 0.0,
            "tau_theta": 0.0,
            "alpha": 2.0e9,
            "resistance": 0.0,
            "refractory_period": -1.0,
            "dt": 0.0,
        },
        leaves={
            "voltage": ({}, [2.0, 1.0e9]),
            "threshold after an event": (
                {"theta": 1.0e9, "omega": -1.0e9, "tau_theta": 1e300},
                [2.0],
            ),
        },
    ),
    "sc_non_resetting_adaptive_lif": ThresholdModelBatch(
        label="SC adaptive LIF",
        parameters={
            "v": -64.0,
            "theta": -51.0,
            "v_rest": -66.0,
            "theta_rest": -49.0,
            "delta_theta": 4.0,
            "tau_m": 9.0,
            "tau_theta": 45.0,
            "r_m": 1.25,
            "dt": 1.0,
        },
        drive=[60.0] * 8,
        traces={"voltages": "voltages", "theta": "thresholds"},
        finals={"v_final": "vFinalPtr", "theta_final": "thetaFinalPtr"},
        refused={"delta_theta": -1.0, "tau_m": 0.0, "tau_theta": 0.0, "r_m": -1.0, "dt": 0.0},
        leaves={
            "steady voltage": ({"r_m": 1.0e308}, [0.0, 20.0]),
            "threshold after an event": (
                {"v": 1.7e308, "theta": 1.5e308, "theta_rest": 1.5e308, "delta_theta": 1.0e308},
                [0.0],
            ),
        },
    ),
    "mat": ThresholdModelBatch(
        label="MAT",
        parameters={
            "v": 1.0,
            "theta1": 0.5,
            "theta2": 0.75,
            "refractory_remaining": 0.25,
            "omega": 18.0,
            "tau_m": 6.0,
            "tau_1": 12.0,
            "tau_2": 180.0,
            "alpha_1": 9.0,
            "alpha_2": 3.0,
            "resistance": 45.0,
            "refractory_period": 1.5,
            "dt": 0.5,
        },
        drive=[2.0] * 12,
        traces={
            "voltages": "voltages",
            "theta1": "theta1Trace",
            "theta2": "theta2Trace",
            "refractory": "refractoryTrace",
        },
        finals={
            "v_final": "vFinalPtr",
            "theta1_final": "theta1FinalPtr",
            "theta2_final": "theta2FinalPtr",
            "refractory_final": "refractoryFinalPtr",
        },
        refused={
            "v": 201.0,
            "theta1": -1.0,
            "theta2": -1.0,
            "refractory_remaining": 1.75,
            "omega": 2.0e9,
            "tau_m": 0.0,
            "tau_1": 0.0,
            "tau_2": 0.0,
            "alpha_1": 2.0e9,
            "alpha_2": 2.0e9,
            "resistance": 0.0,
            "refractory_period": -1.0,
            "dt": 0.0,
        },
        leaves={
            "voltage": ({}, [2.0, 1.0e9]),
            "fast threshold after an event": (
                {"theta1": 1.0e9, "omega": -1.0e9, "tau_1": 1.0e300},
                [2.0],
            ),
            "slow threshold after an event": (
                {"theta2": 1.0e9, "omega": -1.0e9, "tau_2": 1.0e300},
                [2.0],
            ),
        },
    ),
    "sc_resetting_mat": ThresholdModelBatch(
        label="SC resetting-MAT",
        parameters={
            "v": -68.0,
            "theta1": 0.5,
            "theta2": 0.75,
            "v_rest": -69.0,
            "v_reset": -71.0,
            "v_threshold_base": -52.0,
            "tau_m": 9.0,
            "tau_1": 12.0,
            "tau_2": 180.0,
            "h1": 4.0,
            "h2": 2.0,
            "resistance": 1.25,
            "dt": 0.5,
        },
        drive=[60.0] * 12,
        traces={"voltages": "voltages", "theta1": "theta1Trace", "theta2": "theta2Trace"},
        finals={
            "v_final": "vFinalPtr",
            "theta1_final": "theta1FinalPtr",
            "theta2_final": "theta2FinalPtr",
        },
        refused={
            "v": 101.0,
            "theta1": -1.0,
            "theta2": -1.0,
            "v_reset": -201.0,
            "tau_m": 0.0,
            "tau_1": 0.0,
            "tau_2": 0.0,
            "h1": 2.0e9,
            "h2": 2.0e9,
            "resistance": 0.0,
            "dt": 0.0,
        },
        leaves={
            "voltage": ({}, [60.0, 1.0e9]),
            "fast threshold after an event": (
                {"theta1": 1.0e9, "v_threshold_base": -1.1e9, "tau_1": 1.0e300},
                [60.0],
            ),
            "slow threshold after an event": (
                {"theta2": 1.0e9, "v_threshold_base": -1.1e9, "tau_2": 1.0e300},
                [60.0],
            ),
        },
    ),
    "sigma_delta": ThresholdModelBatch(
        label="SigmaDelta",
        parameters={
            "sigma": 0.25,
            "reconstruction": -0.125,
            "delta": 0.75,
            "tau_reconstruction": 8.0,
            "dt": 0.5,
        },
        drive=[1.0] * 8,
        traces={"sigma": "sigmas", "reconstruction": "reconstructions"},
        finals={"sigma_final": "sigmaFinalPtr", "reconstruction_final": "reconstructionFinalPtr"},
        refused={
            "sigma": 2.0e12,
            "reconstruction": 2.0e12,
            "delta": 0.0,
            "tau_reconstruction": 0.0,
            "dt": 0.0,
        },
        leaves={
            "integral": ({}, [1.0, 1.0e13]),
            "feedback after an event": (
                {
                    "sigma": 1.0e12,
                    "reconstruction": 1.0e12 - 1.0,
                    "delta": 2.0,
                    "tau_reconstruction": 1.0e300,
                },
                [0.0],
            ),
        },
    ),
    "sc_sigma_delta_accumulator": ThresholdModelBatch(
        label="SC SigmaDelta",
        parameters={"sigma": 0.25, "v_threshold": 1.5},
        drive=[1.0] * 8,
        traces={"sigma": "sigmas"},
        finals={"sigma_final": "sigmaFinalPtr"},
        refused={"v_threshold": 0.0},
        leaves={"accumulator": ({"sigma": 1.0e308}, [0.0, 1.7e308])},
    ),
}


__all__ = ["BATCHES", "ThresholdModelBatch"]
