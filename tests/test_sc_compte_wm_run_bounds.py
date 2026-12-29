# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the size of a working-memory run and of its statistics window in timesteps
"""Count the timesteps of a run and of its window, and refuse spans that hold no whole number."""

from __future__ import annotations

import pytest

from sc_neurocore.network import SCCompteWMNetworkSpec, SCCompteWMStimulus
from sc_neurocore.network.sc_compte_wm_network import sc_compte_wm_run_steps
from tests.sc_compte_wm_cases import LONG_WINDOW_MS, REFUSED_RUNS


def test_both_sizes_are_counted_in_timesteps() -> None:
    """The window is that of the protocol, 500 ms, unless another one is given."""
    spec = SCCompteWMNetworkSpec()
    assert sc_compte_wm_run_steps(spec, 0.02) == (1, 25_000)
    assert sc_compte_wm_run_steps(spec, 0.1, statistics_window_ms=0.04) == (5, 2)
    assert sc_compte_wm_run_steps(SCCompteWMNetworkSpec(dt_ms=0.05), 1.0) == (20, 10_000)


def test_every_decimal_span_has_its_exact_size() -> None:
    """Spans up to 20 seconds with two decimals hold their number of steps of 0.02 ms."""
    spec = SCCompteWMNetworkSpec()
    assert sc_compte_wm_run_steps(spec, LONG_WINDOW_MS) == (699_098, 25_000)
    wrong = [
        steps
        for steps in range(97, 1_000_001, 97)
        if sc_compte_wm_run_steps(spec, steps * 2 / 100, statistics_window_ms=0.02) != (steps, 1)
    ]
    assert wrong == []


@pytest.mark.parametrize("steps", [1, 699_098, 50_000_000])
def test_half_a_timestep_more_is_refused(steps: int) -> None:
    """The tolerance for rounding does not grow into a tolerance for broken numbers."""
    spec = SCCompteWMNetworkSpec()
    with pytest.raises(ValueError, match="^duration_ms must be an integral number of network "):
        sc_compte_wm_run_steps(spec, (2 * steps + 1) / 100)


@pytest.mark.parametrize(("duration", "window", "stimuli", "refusal"), REFUSED_RUNS)
def test_a_span_without_whole_steps_is_refused(
    duration: float, window: float | None, stimuli: tuple[SCCompteWMStimulus, ...], refusal: str
) -> None:
    """The refusal names the bound that does not fit."""
    with pytest.raises(ValueError, match=refusal):
        sc_compte_wm_run_steps(
            SCCompteWMNetworkSpec(), duration, stimuli=stimuli, statistics_window_ms=window
        )


def test_a_stimulus_may_end_with_the_run() -> None:
    """An epoch up to the last moment of the run is inside it."""
    stimulus = SCCompteWMStimulus(0.06, 0.04, 1.0)
    assert sc_compte_wm_run_steps(SCCompteWMNetworkSpec(), 0.1, stimuli=(stimulus,))[0] == 5


def test_strong_stimuli_may_follow_one_another() -> None:
    """Only the currents of one moment add up, and an epoch does not hold its last moment."""
    stimuli = tuple(SCCompteWMStimulus(start, 0.02, 9.0e9) for start in (0.0, 0.02, 0.04))
    assert sc_compte_wm_run_steps(SCCompteWMNetworkSpec(), 0.06, stimuli=stimuli)[0] == 3


def test_very_many_stimuli_are_checked_quickly() -> None:
    """The check does not compare every stimulus with every other one where all fit together."""
    stimuli = (SCCompteWMStimulus(0.0, 0.02, 1.0),) * 200_000
    assert sc_compte_wm_run_steps(SCCompteWMNetworkSpec(), 0.02, stimuli=stimuli)[0] == 1
