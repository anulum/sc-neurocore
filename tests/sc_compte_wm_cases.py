# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — states, steps and runs that no runtime of the working-memory network accepts
"""Give the tests of every working-memory runtime the same refused states, inputs and run bounds."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.network import SCCompteWMNetworkState, SCCompteWMStimulus

#: A window of 699,098 timesteps of 0.02 ms. The division gives the next binary64 value below it.
LONG_WINDOW_MS = 13981.96

_ENVELOPE = "^refractory/channel state lies outside the safety envelope$"
_COUNTER = "^state step_index is outside the executable uint64 range$"
_EXCITATORY = "^excitatory voltage lies outside the safety envelope$"
_INHIBITORY = "^inhibitory voltage lies outside the safety envelope$"

#: Field of the state, what stands there instead (one number goes to the last cell) and the refusal.
REFUSED_STATES: tuple[tuple[str, object, str], ...] = (
    ("step_index", True, _COUNTER),
    ("step_index", -1, _COUNTER),
    ("step_index", (1 << 64) - 1, _COUNTER),
    ("v_exc_mv", 100.5, _EXCITATORY),
    ("v_exc_mv", -200.5, _EXCITATORY),
    ("v_inh_mv", 100.5, _INHIBITORY),
    ("v_inh_mv", -200.5, _INHIBITORY),
    ("refractory_exc_ms", -0.5, _ENVELOPE),
    ("refractory_inh_ms", -0.5, _ENVELOPE),
    ("external_ampa_exc", 1.5e6, _ENVELOPE),
    ("external_ampa_inh", 1.5e6, _ENVELOPE),
    ("recurrent_nmda", -0.5, _ENVELOPE),
    ("recurrent_nmda_rise", 1.5e6, _ENVELOPE),
    ("recurrent_gabaa", -0.5, _ENVELOPE),
    ("recurrent_nmda", 1.5, "^recurrent NMDA gates must remain bounded by one$"),
    ("v_exc_mv", math.nan, r"^v_exc_mv must be a finite .*array with shape \(2048,\)$"),
    (
        "recurrent_gabaa",
        math.inf,
        r"^recurrent_gabaa must be a finite .*array with shape \(512,\)$",
    ),
    ("v_exc_mv", np.full(2047, -70.0), r"^v_exc_mv must be a finite .*with shape \(2048,\)$"),
    ("v_inh_mv", np.full(512, -70, dtype=np.int64), "^v_inh_mv must be a finite .*float64 array "),
)

#: Keyword arguments of ``step`` and the refusal.
REFUSED_STEPS: tuple[tuple[dict[str, Any], str], ...] = (
    (
        {"external_exc_events": np.zeros(2048, dtype=np.int64)},
        "^explicit external event arrays must be supplied together$",
    ),
    (
        {
            "external_exc_events": np.zeros(2047, dtype=np.int64),
            "external_inh_events": np.zeros(512, dtype=np.int64),
        },
        r"^external_exc_events must be an integer array with shape \(2048,\)$",
    ),
    (
        {
            "external_exc_events": np.zeros(2048, dtype=np.int64),
            "external_inh_events": np.zeros(512, dtype=np.float64),
        },
        r"^external_inh_events must be an integer array with shape \(512,\)$",
    ),
    (
        {
            "external_exc_events": np.zeros(2048, dtype=np.int64),
            "external_inh_events": np.full(512, -1, dtype=np.int64),
        },
        "^external_inh_events must contain .*non-negative event counts$",
    ),
    (
        {
            "external_exc_events": np.full(2048, 2**64 - 1, dtype=np.uint64),
            "external_inh_events": np.zeros(512, dtype=np.int64),
        },
        "^external_exc_events must contain bounded non-negative event counts$",
    ),
    (
        {"direct_exc_current_pa": [0.0]},
        r"^direct_exc_current_pa must be finite with shape \(2048,\)$",
    ),
    (
        {"direct_exc_current_pa": np.full(2048, np.inf)},
        r"^direct_exc_current_pa must be finite with shape \(2048,\)$",
    ),
    *(
        (
            {"direct_exc_current_pa": np.where(np.arange(2048) == 5, current, 0.0)},
            r"^direct_exc_current_pa must lie between -9e\+09 and 9e\+09 pA$",
        )
        for current in (9.1e9, -9.1e9, 1.7e308)
    ),
)

_NO_DURATION = "^duration_ms must be finite and positive$"
_NO_STEPS = "^duration_ms must be an integral number of network timesteps$"
_NO_WINDOW = "^statistics_window_ms must be finite and positive$"
_NO_WINDOW_STEPS = "^statistics_window_ms must be an integral number of timesteps$"

_STEP_AT_THE_BOUND = math.ulp(9.0e9)
#: Duration, statistics window, stimuli and the refusal of a run at 0.02 ms for one timestep.
REFUSED_RUNS: tuple[tuple[float, float | None, tuple[SCCompteWMStimulus, ...], str], ...] = (
    (math.nan, 0.02, (), _NO_DURATION),
    (math.inf, 0.02, (), _NO_DURATION),
    (0.0, 0.02, (), _NO_DURATION),
    (0.03, 0.02, (), _NO_STEPS),
    (1.0e-13, 0.02, (), _NO_STEPS),
    (1.0e300, 0.02, (), _NO_STEPS),
    (1.0e308, 0.02, (), _NO_STEPS),
    (0.02, math.nan, (), _NO_WINDOW),
    (0.02, -0.02, (), _NO_WINDOW),
    (0.02, 0.03, (), _NO_WINDOW_STEPS),
    (0.02, 1.0e-13, (), _NO_WINDOW_STEPS),
    (0.02, 1.0e300, (), _NO_WINDOW_STEPS),
    (0.02, 1.0e308, (), _NO_WINDOW_STEPS),
    (
        0.02,
        None,
        (SCCompteWMStimulus(0.02, 0.02, 1.0),),
        "^stimulus epochs must lie within the requested run$",
    ),
    (
        0.06,
        0.02,
        (
            SCCompteWMStimulus(0.0, 0.04, 5.0e9, kind="global_current", center_deg=None),
            SCCompteWMStimulus(0.02, 0.04, 5.0e9),
        ),
        r"^stimuli must not add up to more than 9e\+09 pA at one time$",
    ),
    (
        0.04,
        0.02,
        # A single-precision sum loses the last pA. No step may run before the refusal.
        tuple(
            SCCompteWMStimulus(0.02, 0.02, current, kind="global_current", center_deg=None)
            for current in np.asarray([8e9, 1e9, 1.0], dtype=np.float32)
        ),
        r"^stimuli must not add up to more than 9e\+09 pA at one time$",
    ),
    (
        0.12,
        0.02,
        # These epochs overlap by the difference between the two representations of 0.1.
        (
            SCCompteWMStimulus(0.0, np.asarray([0.1], dtype=np.float32)[0], 8e9),
            SCCompteWMStimulus(0.1, 0.02, 2e9),
        ),
        r"^stimuli must not add up to more than 9e\+09 pA at one time$",
    ),
    (
        0.02,
        0.02,
        # Added up one by one, as a cell does it, each of the small currents is rounded up.
        tuple(
            SCCompteWMStimulus(0.0, 0.02, current, kind="global_current", center_deg=None)
            for current in (9.0e9 - 2 * _STEP_AT_THE_BOUND, *[0.6 * _STEP_AT_THE_BOUND] * 3)
        ),
        r"^stimuli must not add up to more than 9e\+09 pA at one time$",
    ),
)


def with_fault(state: SCCompteWMNetworkState, field: str, value: object) -> SCCompteWMNetworkState:
    """Put a value that is not allowed into a state.

    Parameters
    ----------
    state : SCCompteWMNetworkState
        A valid state; it is changed in place.
    field : str
        Name of the field.
    value : object
        What stands there afterwards. One number goes into the last cell of an array.

    Returns
    -------
    SCCompteWMNetworkState
        The same state.
    """
    if field == "step_index" or isinstance(value, np.ndarray):
        setattr(state, field, value)
    else:
        getattr(state, field)[-1] = value
    return state


def no_events() -> dict[str, npt.NDArray[np.int64]]:
    """Return the arguments of a step without any external input.

    Returns
    -------
    dict[str, npt.NDArray[np.int64]]
        One zero for each cell of both populations.
    """
    return {
        "external_exc_events": np.zeros(2048, dtype=np.int64),
        "external_inh_events": np.zeros(512, dtype=np.int64),
    }


__all__ = [
    "LONG_WINDOW_MS",
    "REFUSED_RUNS",
    "REFUSED_STATES",
    "REFUSED_STEPS",
    "no_events",
    "with_fault",
]
