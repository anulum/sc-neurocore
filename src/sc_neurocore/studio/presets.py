# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Curated preset experiments for Studio

"""Curated Studio preset experiments and preset action lookup helpers."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, NotRequired, TypedDict


class _PresetAction(TypedDict):
    """Authoring fields for a curated preset action."""

    id: str
    label: str
    endpoint: str
    method: NotRequired[str]
    payload_template: dict[str, Any]
    objective: NotRequired[str]
    target_error_percent: NotRequired[float]
    evidence_boundary: NotRequired[str]


class _Preset(TypedDict):
    """Curated experiment and its optional authored simulation inputs."""

    id: str
    title: str
    description: str
    mode: str
    current: float
    duration: float
    protocol: str
    suggested_view: NotRequired[str]
    model_name: NotRequired[str]
    equations: NotRequired[list[str]]
    threshold: NotRequired[str]
    reset: NotRequired[str]
    params: NotRequired[dict[str, float]]
    init: NotRequired[dict[str, float]]
    dt: NotRequired[float]
    studio_actions: NotRequired[list[_PresetAction]]


_CURATED_PRESETS: tuple[_Preset, ...] = (
    {
        "id": "threshold",
        "title": "Threshold Behaviour",
        "description": "The input current rises steadily. Below threshold the membrane follows it without a spike; above, the neuron fires, and the stronger the input, the shorter the intervals. The transition is sharp in IF models, smooth in conductance models.",
        "mode": "ode",
        "equations": ["dv/dt = -(v - E_L) / tau_m + I / C"],
        "threshold": "v > -50",
        "reset": "v = -65",
        # Rheobase 7.5: the ramp to 15 crosses it halfway (first spike near
        # 120 ms). With C = 1 the rheobase was 1.5 and it fired from 20 ms.
        "params": {"E_L": -65.0, "tau_m": 20.0, "C": 10.0},
        "init": {"v": -65.0},
        "dt": 0.1,
        "duration": 200.0,
        "current": 15.0,
        "protocol": "ramp",
        "suggested_view": "trace",
    },
    {
        "id": "type1_vs_type2",
        "title": "Type I vs Type II Excitability",
        "description": "Type I neurons (e.g., QIF/theta) can fire at arbitrarily low rates near threshold. Type II neurons (e.g., HH) jump to a minimum frequency. Compare using f-I curves.",
        "mode": "model",
        "model_name": "HodgkinHuxleyNeuron",
        "current": 8.0,
        "duration": 300.0,
        "protocol": "constant",
        "suggested_view": "fi-curve",
    },
    {
        "id": "adaptation",
        "title": "Spike-Frequency Adaptation",
        "description": "The AdEx model shows decreasing firing rate over time due to the adaptation current w. The first ISI is shorter than later ones. Visible in the ISI histogram as a rightward tail.",
        "mode": "model",
        "model_name": "AdExNeuron",
        "current": 500.0,
        "duration": 500.0,
        "protocol": "step",
        "suggested_view": "isi",
    },
    {
        "id": "bursting",
        "title": "Bursting Patterns",
        "description": "The Hindmarsh-Rose model produces characteristic burst-pause-burst patterns. The phase portrait shows the slow variable z driving transitions between quiescent and active states.",
        "mode": "model",
        "model_name": "HindmarshRoseNeuron",
        "current": 3.0,
        # Include recurring burst/pause cycles after the initial adapting train.
        "duration": 4000.0,
        "protocol": "constant",
        "suggested_view": "phase",
    },
    {
        "id": "refractory",
        "title": "Refractory Period",
        "description": "After a spike, the HH model enters a refractory period where no stimulus can trigger another spike. Use pulse current to probe recovery: short inter-pulse intervals fail, longer ones succeed.",
        "mode": "model",
        "model_name": "HodgkinHuxleyNeuron",
        "current": 20.0,
        "duration": 100.0,
        "protocol": "pulse",
        "suggested_view": "trace",
    },
    {
        "id": "resonance",
        "title": "Subthreshold Resonance",
        "description": "Some neurons respond most to inputs near a frequency of their own. In this generalised integrate-and-fire (GIF) model a slow current w pulls the membrane back after every change. A current step makes v ring at about 16 Hz before it settles, and no spike occurs. An input near that frequency moves v more than a constant input of the same size.",
        "mode": "ode",
        "equations": ["dv/dt = -g_L * (v - E_L) - g_w * w + I", "dw/dt = (v - E_L - w) / tau_w"],
        "threshold": "v > -50",
        "reset": "v = -65",
        "params": {"E_L": -65.0, "g_L": 0.02, "g_w": 1.0, "tau_w": 100.0},
        "init": {"v": -65.0, "w": 0.0},
        "dt": 0.1,
        "current": 1.0,
        "duration": 1000.0,
        "protocol": "step",
        "suggested_view": "trace",
    },
    {
        "id": "fitzhugh_oscillator",
        "title": "Relaxation Oscillation",
        "description": "The FitzHugh-Nagumo model is a 2D reduction of HH. The phase portrait reveals the limit cycle: fast voltage jumps along the v-nullcline, slow recovery along the w-nullcline.",
        "mode": "ode",
        "equations": ["dv/dt = v - v**3 / 3 - w + I", "dw/dt = epsilon * (v + a - b * w)"],
        "threshold": "",
        "reset": "",
        "params": {"epsilon": 0.08, "a": 0.7, "b": 0.8},
        "init": {"v": -1.0, "w": -0.5},
        "dt": 0.1,
        "duration": 400.0,
        "current": 0.5,
        "protocol": "constant",
        "suggested_view": "phase",
    },
    {
        "id": "fpga_precision",
        "title": "Float vs Q8.8 Precision",
        "description": "Compare float64 simulation with Q8.8 fixed-point (the format used in FPGA synthesis). Small quantisation errors accumulate over time. Use the Precision tab to see the error trace.",
        "mode": "ode",
        "equations": ["dv/dt = -(v - E_L) / tau_m + I / C"],
        "threshold": "v > -50",
        "reset": "v = -65",
        "params": {"E_L": -65.0, "tau_m": 10.0, "C": 1.0},
        "init": {"v": -65.0},
        "dt": 0.1,
        "duration": 200.0,
        "current": 30.0,
        "protocol": "constant",
        "suggested_view": "precision",
        "studio_actions": [
            {
                "id": "auto_tune_adaptive_precision",
                "label": "Auto-Tune for a 6% Error Bound",
                "method": "POST",
                "endpoint": "/api/adaptive-precision/auto-tune",
                "objective": "minimal_luts_under_error_target",
                "target_error_percent": 6.0,
                "payload_template": {
                    "layer_weights": [[[0.2, 0.4], [0.6, 0.8]], [0.3, 0.7]],
                    "layer_names": ["input", "readout"],
                    "target_error_percent": 6.0,
                    "min_bits": 4,
                    "max_bits": 16,
                    "min_length": 32,
                    "max_length": 4096,
                    "confidence": 0.95,
                },
            },
            {
                "id": "generate_adaptive_precision_formal_bundle",
                "label": "Generate Formal Bundle",
                "method": "POST",
                "endpoint": "/api/adaptive-precision/formal-bundle",
                "evidence_boundary": (
                    "bundle_generation_only_no_symbiyosys_execution_no_silicon_claim"
                ),
                "payload_template": {
                    "layer_weights": [[[0.2, 0.4], [0.6, 0.8]], [0.3, 0.7]],
                    "layer_names": ["input", "readout"],
                    "target_error_percent": 6.0,
                    "module_name": "adaptive_precision_plan",
                },
            },
        ],
    },
    {
        "id": "chaos",
        "title": "Chaotic Spiking",
        "description": "With b = 0.18 the Chialvo map is chaotic: two runs that start almost alike soon differ, spikes come at irregular times and the intervals between them spread widely. The phase portrait shows a strange attractor. With the model's own b = 0.6 the same map is periodic.",
        "mode": "model",
        "model_name": "ChialvoMapNeuron",
        "params": {"b": 0.18},
        "current": 0.0,
        "duration": 500.0,
        "protocol": "constant",
        "suggested_view": "phase",
    },
    {
        "id": "hardware_spinnaker",
        "title": "Neuromorphic Hardware: SpiNNaker",
        "description": "SpiNNaker machines update their neurons in software once per millisecond. The model keeps that step, so every spike falls on a whole millisecond and a constant input gives equal intervals. Compare its discrete course with the smooth HH model.",
        "mode": "model",
        "model_name": "SpiNNakerLIFNeuron",
        "current": 50.0,
        "duration": 200.0,
        "protocol": "constant",
        "suggested_view": "trace",
    },
)

#: Detached snapshot for Python tools that inspect every curated experiment.
PRESETS: list[dict[str, Any]] = [deepcopy(dict(preset)) for preset in _CURATED_PRESETS]


def list_presets() -> list[dict[str, Any]]:
    """Return public metadata for all curated Studio presets.

    Returns
    -------
    list[dict[str, Any]]
        Preset summaries in catalogue order, with their suggested view.
    """
    return [
        {
            "id": p["id"],
            "title": p["title"],
            "description": p["description"],
            "suggested_view": p.get("suggested_view", "trace"),
        }
        for p in _CURATED_PRESETS
    ]


def _find_preset(preset_id: str) -> _Preset | None:
    """Find an authored preset without exposing its stored data."""
    return next((preset for preset in _CURATED_PRESETS if preset["id"] == preset_id), None)


def get_preset(preset_id: str) -> dict[str, Any] | None:
    """Return a detached copy of a curated preset.

    Parameters
    ----------
    preset_id : str
        Catalogue identifier of the experiment.

    Returns
    -------
    dict[str, Any] or None
        A copy of the definition, including nested action inputs, or None
        if the identifier is not registered.
    """
    preset = _find_preset(preset_id)
    return deepcopy(dict(preset)) if preset is not None else None


def get_preset_actions(preset_id: str) -> list[dict[str, Any]]:
    """Return detached action definitions for a curated preset.

    Parameters
    ----------
    preset_id : str
        Catalogue identifier of the experiment.

    Returns
    -------
    list[dict[str, Any]]
        Copies of the preset's actions in their declared order, or an empty
        list if the preset is unknown or defines no actions.
    """
    preset = _find_preset(preset_id)
    if preset is None:
        return []
    return [deepcopy(dict(action)) for action in preset.get("studio_actions", [])]


def get_preset_action(preset_id: str, action_id: str) -> dict[str, Any] | None:
    """Return a detached action definition for a curated preset.

    Parameters
    ----------
    preset_id : str
        Catalogue identifier of the experiment.
    action_id : str
        Action identifier scoped to the selected preset.

    Returns
    -------
    dict[str, Any] or None
        A copy of the selected action and its payload, or None if absent.
    """
    actions = get_preset_actions(preset_id)
    return next((action for action in actions if action["id"] == action_id), None)


def list_preset_action_catalog() -> list[dict[str, Any]]:
    """Return the route-facing catalogue of preset action identifiers.

    Returns
    -------
    list[dict[str, Any]]
        Preset and action identifiers with their endpoint and method in
        catalogue order.
    """
    return [
        {
            "preset_id": preset["id"],
            "action_id": action["id"],
            "endpoint": action["endpoint"],
            "method": action.get("method"),
        }
        for preset in _CURATED_PRESETS
        for action in preset.get("studio_actions", [])
    ]
