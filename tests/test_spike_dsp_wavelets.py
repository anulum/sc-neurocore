# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the time scales of spike trains

"""The Haar transform of spike trains and the marks of activity."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.spike_dsp import spike_haar_transform, spike_wavelet_decompose


def _trains(shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    """Return random trains with a spike in three of ten steps."""
    return (np.random.default_rng(7).random(shape) < 0.3).astype(np.int8)


@pytest.mark.parametrize("shape", [(1,), (100,), (100, 1), (100, 4)])
@pytest.mark.parametrize("scales", [0, 1, 5, 8])
def test_the_parts_add_up_to_the_train(shape: tuple[int, ...], scales: int) -> None:
    """Also when the longest mean is longer than the train."""
    trains = _trains(shape)
    parts = spike_haar_transform(trains, scales)
    assert len(parts) == scales + 1
    assert {part.shape for part in parts} == {shape}
    assert np.allclose(sum(parts), trains, atol=1e-12)


def test_a_detail_is_half_the_difference_of_two_neighbouring_means() -> None:
    """After the start, scale j compares the last 2**j steps with the 2**j before them."""
    train = _trains((200,)).astype(float)
    details = spike_haar_transform(train, 4)[:-1]
    for scale, detail in enumerate(details):
        width = 2**scale
        for step in range(2 * width - 1, 200):
            last = train[step - width + 1 : step + 1].mean()
            before = train[step - 2 * width + 1 : step - width + 1].mean()
            assert detail[step] == pytest.approx((last - before) / 2, abs=1e-12)


def test_a_constant_train_has_no_details() -> None:
    """Nothing changes, so all of it is in the mean, from the first step on."""
    *details, mean = spike_haar_transform(np.ones(50), 4)
    assert not np.any(details)
    assert np.all(mean == 1.0)


def test_no_part_knows_a_later_step() -> None:
    """The transform of the beginning is the beginning of the transform."""
    train = _trains((64,))
    whole = spike_haar_transform(train, 3)
    begun = spike_haar_transform(train[:40], 3)
    for one, other in zip(whole, begun, strict=True):
        assert np.allclose(one[:40], other, atol=1e-12)


def test_the_marks_of_one_spike_last_as_long_as_the_window() -> None:
    """Scale 0 is the mean over three steps; scale 1 the difference to the mean over six."""
    train = np.zeros(20, dtype=np.int8)
    train[8] = 1
    short, long = spike_wavelet_decompose(train, n_scales=2, base_window=3)
    assert np.flatnonzero(short).tolist() == [8, 9, 10]
    assert np.flatnonzero(long).tolist() == [8, 9, 10, 11, 12, 13]


@pytest.mark.parametrize("shape", [(100,), (100, 1), (100, 4)])
def test_the_marks_have_the_shape_of_the_trains(shape: tuple[int, ...]) -> None:
    """One array of zeros and ones for each scale."""
    marks = spike_wavelet_decompose(_trains(shape), n_scales=3)
    assert [mark.shape for mark in marks] == [shape] * 3
    assert {int(value) for mark in marks for value in np.unique(mark)} == {0, 1}


def test_a_silent_train_has_no_marks() -> None:
    """Nothing exceeds half of a mean of 0."""
    assert not np.any(spike_wavelet_decompose(np.zeros(30), n_scales=3))


def test_no_scale_gives_no_marks() -> None:
    """The list is as long as the number of scales, also for 0."""
    assert spike_wavelet_decompose(np.ones(5), n_scales=0) == []


def test_scales_and_windows_that_mean_nothing_are_refused() -> None:
    """A number of scales below 0 and a window without a step."""
    with pytest.raises(ValueError, match="n_scales must be at least 0"):
        spike_haar_transform(np.ones(5), -1)
    with pytest.raises(ValueError, match="n_scales must be at least 0"):
        spike_wavelet_decompose(np.ones(5), n_scales=-1)
    with pytest.raises(ValueError, match="base_window at least 1"):
        spike_wavelet_decompose(np.ones(5), base_window=0)
