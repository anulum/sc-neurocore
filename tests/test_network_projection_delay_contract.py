# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What a projection's delay means, and what it runs

"""The delay a projection runs is not always the delay it was asked for.

``Projection`` takes a delay in **timesteps** and rounds a non-integral request
to whole steps. That was undocumented and unpinned, and the object reported the
request rather than the rounding, so a run could be recorded with a delay it
never used — a Brunel configuration asking for 1.5 steps runs 2.

These cases pin the rounding, including its half-to-even edge, and hold
``delay_steps`` to reporting what the buffers were actually built for.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.network import Population, Projection


def _projection(delay: float | np.ndarray[Any, Any]) -> Projection:
    """Build a small all-to-all projection with the given delay.

    Parameters
    ----------
    delay : float or numpy.ndarray
        The delay to request, in timesteps.

    Returns
    -------
    Projection
        The projection.
    """
    source = Population("SCLapicqueLIFNeuron", 3, label="src")
    target = Population("SCLapicqueLIFNeuron", 3, label="tgt")
    return Projection(source, target, weight=1.0, probability=1.0, delay=delay, seed=1)


class TestUniformDelayRounding:
    """Rounding of a single uniform delay to whole timesteps."""

    @pytest.mark.parametrize(
        ("requested", "executed"),
        [
            (0, 0),
            (1.0, 1),
            (2.0, 2),
            (3.7, 4),
            (0.4, 1),
            (1.5, 2),
            (2.5, 2),
        ],
    )
    def test_the_executed_delay_is_whole_steps(self, requested: float, executed: int) -> None:
        """The executed delay is the requested delay rounded to whole steps."""
        assert _projection(requested).delay_steps == executed

    def test_a_half_step_rounds_to_even_so_one_and_a_half_and_two_and_a_half_agree(self) -> None:
        """Half steps round to even, so 1.5 and 2.5 execute the same delay."""
        # Not a curiosity: 1.5 and 2.5 are a step apart and run identically.
        assert _projection(1.5).delay_steps == _projection(2.5).delay_steps

    def test_a_delay_smaller_than_half_a_step_still_occupies_one(self) -> None:
        """A non-zero delay below half a step still occupies one step."""
        # A spike that is delayed at all cannot arrive in the step it was
        # emitted, so 0.4 is one step rather than none.
        assert _projection(0.4).delay_steps == 1

    def test_no_delay_occupies_no_steps(self) -> None:
        """A zero delay occupies no steps."""
        assert _projection(0).delay_steps == 0

    def test_the_requested_value_is_kept_and_differs_from_what_runs(self) -> None:
        """The requested delay stays readable beside the executed one."""
        # Both are readable on purpose. Recording the wrong one is how a run
        # gets published with a delay it did not use.
        projection = _projection(1.5)

        assert projection.delay == pytest.approx(1.5)
        assert projection.delay_steps == 2

    def test_the_buffer_is_built_for_the_executed_delay(self) -> None:
        """The delay buffer depth equals the executed delay."""
        projection = _projection(3.7)

        assert projection.max_delay == projection.delay_steps


class TestPerSynapseDelays:
    """Rounding and validation of per-synapse delay arrays."""

    def test_each_synapse_is_rounded_to_whole_steps(self) -> None:
        """Each per-synapse delay is rounded to whole steps."""
        projection = _projection(np.array([0.4, 1.5, 2.5, 3.7] + [1.0] * 5, dtype=np.float64))

        assert list(np.asarray(projection.delay_steps)[:4]) == [0, 2, 2, 4]

    def test_the_maximum_is_the_largest_executed_delay(self) -> None:
        """The maximum delay is the largest executed per-synapse delay."""
        projection = _projection(np.array([0.4, 1.5, 2.5, 3.7] + [1.0] * 5, dtype=np.float64))

        assert projection.max_delay == 4

    def test_a_length_mismatch_is_refused(self) -> None:
        """A delay array whose length differs from the synapse count is refused."""
        with pytest.raises(ValueError, match="must match"):
            _projection(np.array([1.0, 2.0], dtype=np.float64))


class TestRefusedDelays:
    """A delay that no run can have is refused, and none is put in its place."""

    @pytest.mark.parametrize("delay", [-1.0, -1e-9, np.nan, np.inf, -np.inf])
    def test_a_uniform_delay(self, delay: float) -> None:
        """It is named in the refusal."""
        with pytest.raises(ValueError, match=f"finite and not negative, got {delay}"):
            _projection(delay)

    @pytest.mark.parametrize("delay", [-1.0, -1e-9, np.nan, np.inf, -np.inf])
    def test_one_among_the_synapses(self, delay: float) -> None:
        """The delays of the other synapses do not hide it."""
        with pytest.raises(ValueError, match=f"finite and not negative, got {delay}"):
            _projection(np.array([1.0] * 4 + [delay] + [2.0] * 4))

    def test_one_that_no_memory_holds(self) -> None:
        """It does not become a synapse without delay."""
        with pytest.raises((ValueError, OverflowError, MemoryError)):
            _projection(np.array([1.0] * 8 + [1e19]))


PER_SYNAPSE = np.arange(9) % 4


class TestDelayState:
    """What is on its way through a delay can be read and put into an equal projection."""

    @pytest.mark.parametrize("delay", [0.0, 3.0, PER_SYNAPSE], ids=["none", "uniform", "each"])
    def test_an_equal_projection_goes_on_with_it(self, delay: float | np.ndarray[Any, Any]) -> None:
        """Both deliver the same currents from there on."""
        first, second = _projection(delay), _projection(delay)
        spikes = np.random.default_rng(3).integers(0, 2, (12, 3), dtype=np.int8)
        for row in spikes[:7]:
            first.propagate(row)
        second.restore_delay_state(first.delay_state())
        delivered = [first.propagate(row).tolist() for row in spikes[7:]]
        assert [second.propagate(row).tolist() for row in spikes[7:]] == delivered
        assert any(map(any, delivered))

    @pytest.mark.parametrize("delay", [2.0, PER_SYNAPSE], ids=["uniform", "each"])
    def test_the_state_is_a_copy(self, delay: float | np.ndarray[Any, Any]) -> None:
        """Neither the reader nor the projection it goes to shares the buffer."""
        first, second = _projection(delay), _projection(delay)
        read = first.delay_state()
        assert read is not None
        second.restore_delay_state(read)
        read[0][:] = 5.0
        assert not first.has_pending
        assert not second.has_pending

    def test_a_projection_without_delay_has_none(self) -> None:
        """Nothing is under way where a spike arrives at the next step."""
        assert _projection(0.0).delay_state() is None

    @pytest.mark.parametrize(
        ("own", "other"),
        [(0.0, 2.0), (2.0, 0.0), (2.0, 3.0), (PER_SYNAPSE, 2.0)],
        ids=["none and two", "two and none", "two and three", "each and two"],
    )
    def test_the_state_of_other_delays_is_refused(
        self, own: float | np.ndarray[Any, Any], other: float | np.ndarray[Any, Any]
    ) -> None:
        """The buffers have other lengths, so the state would be read at a wrong place."""
        with pytest.raises(ValueError, match="belongs to a projection with other delays"):
            _projection(own).restore_delay_state(_projection(other).delay_state())

    @pytest.mark.parametrize("row", [-1, 2])
    def test_a_row_outside_the_buffer_is_refused(self, row: int) -> None:
        """The buffer has a row for each step of the delay."""
        projection = _projection(2.0)
        with pytest.raises(ValueError, match="belongs to a projection with other delays"):
            projection.restore_delay_state((np.zeros((2, 3)), row))
