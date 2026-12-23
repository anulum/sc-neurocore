# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Times of the spikes that the sensor fusion puts out

"""The fusion puts every spike at the time that its own recording gives it."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.fusion import ModalityConfig, MultiModalFusion


def spikes_at(steps: int, *at: int) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """Give a recording of one channel with spikes at the named steps."""
    train = np.zeros((steps, 1))
    train[list(at)] = 1.0
    return train


def fused_steps(
    dt_us: float, output_dt_us: float, duration_us: float, steps: int, *at: int
) -> list[int]:
    """Fuse one recording and return the output steps that hold a spike."""
    fuser = MultiModalFusion([ModalityConfig("sensor", 1, dt_us)], output_dt_us=output_dt_us)
    return np.flatnonzero(fuser.fuse({"sensor": spikes_at(steps, *at)}, duration_us)).tolist()


def test_two_sensors_that_see_one_moment_spike_in_one_row() -> None:
    """A fast and a slow sensor see the same event 6 ms after the start."""
    fuser = MultiModalFusion(
        [ModalityConfig("fast", 1, 500.0), ModalityConfig("slow", 1, 2000.0)], output_dt_us=2000.0
    )
    fused = fuser.fuse({"fast": spikes_at(20, 11), "slow": spikes_at(5, 2)}, duration_us=10_000.0)
    assert fused.tolist() == [[0, 0], [0, 0], [1, 1], [0, 0], [0, 0]]


@pytest.mark.parametrize(
    ("dt_us", "output_dt_us", "steps", "at", "expected"),
    [
        (1000.0, 1000.0, 10, 3, 3),
        (500.0, 1000.0, 20, 6, 3),
        (500.0, 1000.0, 20, 7, 3),
        (2000.0, 1000.0, 5, 1, 3),
        (0.1, 0.3, 30, 2, 0),
        (0.1, 0.3, 30, 3, 1),
    ],
)
def test_a_spike_stands_in_the_step_in_which_its_own_step_ends(
    dt_us: float, output_dt_us: float, steps: int, at: int, expected: int
) -> None:
    """Equal, faster, slower and inexact time steps."""
    assert fused_steps(dt_us, output_dt_us, 10 * output_dt_us, steps, at) == [expected]


def test_a_short_recording_is_followed_by_silence() -> None:
    """A recording of 5 ms keeps its times in an output of 10 ms."""
    assert fused_steps(1000.0, 1000.0, 10_000.0, 5, 1, 4) == [1, 4]


def test_a_long_recording_is_cut() -> None:
    """Spikes after the duration are left out, the others keep their times."""
    assert fused_steps(1000.0, 1000.0, 5_000.0, 10, 1, 4, 5, 9) == [1, 4]


def test_an_empty_recording_is_silent() -> None:
    """A recording without steps gives zeros."""
    assert fused_steps(1000.0, 1000.0, 5_000.0, 0) == []


def test_every_sensor_is_divided_by_its_own_maximum() -> None:
    """Counts of different size end between 0 and 1, and the caller's matrix stays as it is."""
    fuser = MultiModalFusion([ModalityConfig("a", 1, 1000.0), ModalityConfig("b", 1, 1000.0)])
    a, b = np.array([[2.0], [4.0]]), np.array([[10.0], [5.0]])
    assert fuser.fuse({"a": a, "b": b}, 2000.0).tolist() == [[0.5, 1.0], [1.0, 0.5]]
    assert a.tolist() == [[2.0], [4.0]]


@pytest.mark.parametrize("shape", [(5, 3), (5, 1), (5,)])
def test_a_matrix_with_other_channels_is_refused(shape: tuple[int, ...]) -> None:
    """The message names the sensor, its channels and the shape."""
    fuser = MultiModalFusion([ModalityConfig("audio", 2, 1000.0)])
    with pytest.raises(ValueError, match=r"^'audio' needs a matrix with 2 channels, not the shape"):
        fuser.fuse({"audio": np.ones(shape)}, 5000.0)


@pytest.mark.parametrize("step", [0.0, -1.0, float("nan"), float("inf")])
def test_a_time_step_that_is_no_length_is_refused(step: float) -> None:
    """The step of a sensor and the step of the output are both checked."""
    with pytest.raises(ValueError, match="time step must be positive"):
        MultiModalFusion([ModalityConfig("audio", 2, step)])
    with pytest.raises(ValueError, match="time step must be positive"):
        MultiModalFusion([ModalityConfig("audio", 2, 1000.0)], output_dt_us=step)
