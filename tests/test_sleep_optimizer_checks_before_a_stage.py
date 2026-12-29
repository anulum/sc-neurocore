# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the sleep optimiser before it knows a stage

"""What the optimiser answers without a session, with too few samples and with a flat signal."""

from __future__ import annotations

import numpy as np

from sc_neurocore.sleep import SleepOptimizer, SleepOptimizerConfig, SleepStage


def test_samples_outside_a_session_are_left_out() -> None:
    """Neither one sample nor an array counts before the start or after the end."""
    optimizer = SleepOptimizer("insomnia_relief", SleepOptimizerConfig(stage_check_interval=4))
    optimizer.add_sample(0.1)
    optimizer.add_samples(np.ones(16))
    assert optimizer.get_state()["sample_count"] == 0
    assert optimizer.check_and_adapt() is None
    optimizer.start_session()
    optimizer.add_samples(np.ones(4))
    assert optimizer.check_and_adapt() is not None
    history = optimizer.stop_session()
    optimizer.add_samples(np.ones(4))
    assert optimizer.check_and_adapt() is None
    assert optimizer.get_history() == history
    assert len(history) == 1


def test_a_check_with_too_few_samples_counts_as_awake() -> None:
    """The detector needs 128 samples; the first check comes after 64 and has no band powers."""
    optimizer = SleepOptimizer("insomnia_relief", SleepOptimizerConfig(stage_check_interval=64))
    optimizer.start_session()
    slow_wave = np.sin(2.0 * np.pi * 2.0 * np.arange(128) / 256.0)
    optimizer.add_samples(slow_wave[:64])
    first = optimizer.check_and_adapt()
    optimizer.add_samples(slow_wave[64:])
    second = optimizer.check_and_adapt()
    assert first is not None and second is not None
    assert (first.current_stage, first.band_powers) == (SleepStage.WAKE, {})
    assert second.current_stage is SleepStage.N3
    assert max(second.band_powers, key=lambda band: second.band_powers[band]) == "delta"


def test_a_flat_signal_counts_as_awake() -> None:
    """An electrode without a signal has no power in any band and resembles no stage of sleep."""
    optimizer = SleepOptimizer("insomnia_relief", SleepOptimizerConfig(stage_check_interval=256))
    optimizer.start_session()
    optimizer.add_samples(np.zeros(256))
    tick = optimizer.check_and_adapt()
    assert tick is not None
    assert tick.current_stage is SleepStage.WAKE
    assert set(tick.band_powers.values()) == {0.0}
