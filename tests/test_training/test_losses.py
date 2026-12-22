# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spiking loss tests

"""Losses and firing-rate penalties compared with their definitions."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest

pytest.importorskip("torch")

import torch

from sc_neurocore.training import (
    membrane_loss,
    spike_count_loss,
    spike_l1_loss,
    spike_l2_loss,
    spike_rate_loss,
)

_COUNTS = [[6.0, 1.0, 2.0], [0.0, 3.0, 5.0]]
_TARGETS = torch.tensor([0, 1])


@pytest.mark.parametrize("loss", [spike_count_loss, membrane_loss])
def test_a_classification_loss_is_the_cross_entropy_of_its_logits(
    loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> None:
    """The value is the mean surprise of the right class under a softmax."""
    logits = torch.tensor(_COUNTS, dtype=torch.float64, requires_grad=True)

    value = loss(logits, _TARGETS)

    expected = 0.0
    for row, target in zip(_COUNTS, (0, 1)):
        expected += math.log(sum(math.exp(x) for x in row)) - row[target]
    assert value.item() == pytest.approx(expected / 2)
    assert torch.autograd.gradcheck(lambda x: loss(x, _TARGETS), (logits,))


@pytest.mark.parametrize("target_rate", [0.0, 0.8, 1.0])
def test_the_rate_loss_compares_each_class_with_its_wanted_rate(target_rate: float) -> None:
    """The right class should fire at the target rate, the others share the rest."""
    counts = torch.tensor(_COUNTS, dtype=torch.float64, requires_grad=True)

    value = spike_rate_loss(counts, _TARGETS, n_timesteps=8, target_rate=target_rate)

    squares = [
        (count / 8 - (target_rate if j == target else (1 - target_rate) / 2)) ** 2
        for row, target in zip(_COUNTS, (0, 1))
        for j, count in enumerate(row)
    ]
    assert value.item() == pytest.approx(sum(squares) / 6)
    assert torch.autograd.gradcheck(lambda x: spike_rate_loss(x, _TARGETS, 8), (counts,))


def test_the_rate_loss_vanishes_at_the_wanted_pattern_only() -> None:
    """Eight spikes in ten steps meet the default target; a single class has no others."""
    assert spike_rate_loss(torch.tensor([[1.0, 8.0, 1.0]]), torch.tensor([1]), 10) < 1e-12
    assert spike_rate_loss(torch.tensor([[8.0]]), torch.tensor([0]), 10) < 1e-12
    assert spike_rate_loss(torch.tensor([[8.0, 1.0, 1.0]]), torch.tensor([1]), 10) > 0.1


def test_the_penalties_are_the_mean_rate_and_the_mean_square_rate() -> None:
    """Counts are related to the window; silence costs nothing."""
    counts = torch.tensor(_COUNTS)

    assert spike_l1_loss(counts, 10).item() == pytest.approx(17 / 6 / 10)
    assert spike_l2_loss(counts, 10).item() == pytest.approx(75 / 6 / 100)
    assert spike_l1_loss(counts.long(), 10).item() == pytest.approx(17 / 6 / 10)
    for penalty in (spike_l1_loss, spike_l2_loss):
        assert penalty(torch.zeros(4, 3), 10).item() == 0.0


def test_the_square_penalty_prefers_the_same_activity_spread_out() -> None:
    """One busy neuron costs more than many quiet ones only under the square."""
    busy, spread = torch.tensor([8.0, 0.0, 0.0, 0.0]), torch.full((4,), 2.0)

    assert spike_l1_loss(busy, 10).item() == pytest.approx(spike_l1_loss(spread, 10).item())
    assert spike_l2_loss(busy, 10).item() == pytest.approx(4 * spike_l2_loss(spread, 10).item())


@pytest.mark.parametrize("steps", [0, -5])
def test_a_window_without_a_step_is_refused(steps: int) -> None:
    """No rate follows from such a window, and a negative one would be silent."""
    counts = torch.tensor(_COUNTS)

    losses: tuple[Callable[[], torch.Tensor], ...] = (
        lambda: spike_rate_loss(counts, _TARGETS, steps),
        lambda: spike_l1_loss(counts, steps),
        lambda: spike_l2_loss(counts, steps),
    )

    for loss in losses:
        with pytest.raises(ValueError, match=f"n_timesteps must be at least 1, got {steps}"):
            loss()


@pytest.mark.parametrize("rate", [-0.1, 1.5, math.nan])
def test_a_rate_that_no_neuron_can_have_is_refused(rate: float) -> None:
    """More than one spike in a step is as impossible as fewer than none."""
    with pytest.raises(ValueError, match=r"target_rate must lie in \[0, 1\]"):
        spike_rate_loss(torch.tensor(_COUNTS), _TARGETS, 8, target_rate=rate)
