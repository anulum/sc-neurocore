# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the phase-locking value

"""The phase-locking value against phases that are known exactly."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import phase_locking_value

#: Ten whole periods of a 10 Hz cosine; sample ``k`` has the phase ``2 pi k / 100``.
LFP = np.cos(2 * np.pi * np.arange(1000) / 100)


def _train(*samples: int) -> np.ndarray[Any, Any]:
    """Return a train with a spike at the given samples of every period."""
    train = np.zeros(1000, dtype=np.uint8)
    for sample in samples:
        train[sample::100] = 1
    return train


class TestPhaseLockingValue:
    """The phase-locking value of spikes to an LFP."""

    @pytest.mark.parametrize("sample", [0, 10, 25, 60, 99])
    def test_one_phase_gives_one(self, sample: int) -> None:
        """Spikes at one phase of every period give 1, whichever phase it is."""
        assert phase_locking_value(_train(sample), LFP) == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize(
        ("samples", "expected"),
        [
            ((0, 25), np.sqrt(0.5)),
            ((10, 20), np.cos(np.pi / 10)),
            ((0, 50), 0.0),
            ((5, 30, 55, 80), 0.0),
        ],
    )
    def test_several_phases_give_the_length_of_their_mean(
        self, samples: tuple[int, ...], expected: float
    ) -> None:
        """Two phases with the angle d between them give cos(d / 2); opposite phases give 0."""
        assert phase_locking_value(_train(*samples), LFP) == pytest.approx(expected, abs=1e-12)

    def test_an_offset_of_the_signal_changes_nothing(self) -> None:
        """A constant added to the LFP leaves the value as it is."""
        train = _train(0, 25)
        assert phase_locking_value(train, LFP + 7.0) == pytest.approx(np.sqrt(0.5), abs=1e-12)

    def test_a_constant_signal_is_refused(self) -> None:
        """A constant signal has no phase."""
        with pytest.raises(ValueError, match="constant"):
            phase_locking_value(_train(0), np.full(1000, 3.0))
