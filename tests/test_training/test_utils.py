# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Training utility tests

"""Spike monitor, model summary and population readout on real networks."""

from __future__ import annotations

import math
from typing import Any

import pytest

pytest.importorskip("torch")

import torch

from sc_neurocore.training import (
    ALIFCell,
    DelayLinear,
    IFCell,
    SpikeMonitor,
    SpikingNet,
    atan_surrogate,
    model_info,
    population_decode,
    reset_states,
)


class _Cell(torch.nn.Module):
    """A spiking cell of a user, which hands out its spikes in a form of its own."""

    def __init__(self, wrap: Any) -> None:
        super().__init__()
        self.surrogate_fn = atan_surrogate
        self.wrap = wrap

    def forward(self, x: torch.Tensor) -> Any:
        """Return the wrapped spikes."""
        return self.wrap(self.surrogate_fn(x))


def _net_and_input() -> tuple[SpikingNet, torch.Tensor]:
    torch.manual_seed(3)
    return SpikingNet(n_input=6, n_hidden=9, n_output=3, n_layers=2), 30.0 * torch.rand(12, 5, 6)


def test_the_monitor_records_the_spikes_the_network_counts() -> None:
    """The record of the output layer adds up to the counts that the network returns."""
    net, x = _net_and_input()
    monitor = SpikeMonitor(net)

    counts, _ = net(x)

    assert monitor.layer_names == ["lifs.0", "lifs.1", "lifs.2"]
    records = [monitor.get(name) for name in monitor.layer_names]
    assert [None if r is None else tuple(r.shape) for r in records] == [
        (12, 5, 9),
        (12, 5, 9),
        (12, 5, 3),
    ]
    assert records[2] is not None
    assert not records[2].requires_grad
    assert counts.sum() > 0
    torch.testing.assert_close(records[2].sum(dim=0), counts.detach())


def test_the_record_grows_until_it_is_reset_and_ends_with_the_monitor() -> None:
    """Reset empties the record and goes on; after removal the network runs unobserved."""
    net, x = _net_and_input()
    monitor = SpikeMonitor(net)
    net(x)
    net(x)
    twice = monitor.get("lifs.0")
    assert twice is not None
    assert twice.shape[0] == 24

    monitor.reset()
    assert [monitor.get(name) for name in monitor.layer_names] == [None, None, None]
    net(x)
    once = monitor.get("lifs.0")
    assert once is not None
    torch.testing.assert_close(once, twice[:12])

    monitor.remove()
    net(x)
    assert (monitor.layer_names, monitor.get("lifs.0")) == ([], None)


def test_a_name_that_is_no_cell_has_no_record() -> None:
    """Layers without spikes and unknown names give None."""
    net, x = _net_and_input()
    monitor = SpikeMonitor(net)
    net(x)

    assert monitor.get("linears.0") is None
    assert monitor.get("lifs.9") is None


@pytest.mark.parametrize(
    ("wrap", "recorded"),
    [
        (lambda s: s, True),
        (lambda s: (s,), True),
        (lambda s: (s, -s), True),
        (lambda s: (), False),
        (lambda s: {"spikes": s}, False),
    ],
    ids=["tensor", "one", "state", "empty", "mapping"],
)
def test_a_cell_of_a_user_is_recorded_when_it_returns_tensors(wrap: Any, recorded: bool) -> None:
    """The first tensor is the spike train; any other output leaves the model running."""
    model = torch.nn.Sequential(_Cell(wrap))
    monitor = SpikeMonitor(model)
    x = torch.tensor([-1.0, 2.0])

    model(x)

    spikes = monitor.get("0")
    assert (spikes is not None) == recorded
    assert spikes is None or spikes.tolist() == [[0.0, 1.0]]


def test_all_monitors_of_a_list_are_reset() -> None:
    """Everything with a reset is cleared; anything else and an absent list are left alone."""
    net, x = _net_and_input()
    monitors = [SpikeMonitor(net), SpikeMonitor(net)]
    delay = DelayLinear(1, 1, max_delay=1, init_delay=1.0)
    net(x)
    delay.step(torch.ones(1))

    reset_states(None)
    assert monitors[0].get("lifs.0") is not None
    reset_states([*monitors, delay, object()])

    assert [m.get("lifs.0") for m in monitors] == [None, None]
    assert delay.step(torch.zeros(1)).item() == 0.0


def test_the_summary_counts_parameters_and_cells() -> None:
    """Weights, biases, frozen parameters and the trained dynamics are told apart."""
    net = SpikingNet(4, 8, 2, n_layers=1, learn_beta=True, learn_threshold=True)
    size = (4 * 8 + 8) + (8 * 2 + 2)
    info = model_info(net)
    assert (info["total_params"], info["trainable_params"]) == (size + 4, size + 4)
    assert info["learnable_dynamics"] == [
        "lifs.0._beta_logit",
        "lifs.0._threshold_log",
        "lifs.1._beta_logit",
        "lifs.1._threshold_log",
    ]

    for parameter in net.lifs.parameters():
        parameter.requires_grad_(False)
    assert model_info(net)["trainable_params"] == size

    mixed = model_info(torch.nn.Sequential(IFCell(), ALIFCell(), IFCell(), torch.nn.Linear(2, 1)))
    assert (mixed["spiking_cells"], mixed["cell_types"]) == (3, ["ALIFCell", "IFCell"])
    assert (mixed["total_params"], mixed["learnable_dynamics"]) == (3, [])


def test_the_readout_is_the_mean_of_the_preferred_values_weighted_by_counts() -> None:
    """Indices, values and vectors are averaged for each sample on its own."""
    counts = torch.tensor([[1.0, 0.0, 3.0], [0.0, 2.0, 0.0]])
    angles = torch.tensor([0.0, 45.0, 90.0])
    points = torch.tensor([[0.0, 4.0], [1.0, 1.0], [8.0, 0.0]])

    assert population_decode(counts).tolist() == [1.5, 1.0]
    assert population_decode(counts, angles).tolist() == [67.5, 45.0]
    assert population_decode(counts, points).tolist() == [[6.0, 1.0], [1.0, 1.0]]
    assert population_decode(torch.tensor([[1e-9, 3e-9]])).item() == pytest.approx(0.75)


@pytest.mark.parametrize("count_type", [torch.int64, torch.float16, torch.float32])
@pytest.mark.parametrize("value_type", [torch.int32, torch.float32, torch.float64])
@pytest.mark.parametrize("vector", [False, True])
def test_the_readout_accepts_every_number_type(
    count_type: torch.dtype, value_type: torch.dtype, vector: bool
) -> None:
    """Counts and preferred values need not share a type; the wider one is returned."""
    counts = torch.tensor([[1, 3]], dtype=count_type)
    values = torch.tensor([10, 20], dtype=value_type)

    decoded = population_decode(counts, values[:, None] if vector else values)

    assert decoded.dtype == (torch.float64 if value_type == torch.float64 else torch.float32)
    assert decoded.flatten().tolist() == [17.5]


@pytest.mark.parametrize("preferred", [torch.tensor([5.0, 9.0]), torch.eye(2)])
def test_a_silent_sample_has_no_value_and_does_not_disturb_the_others(
    preferred: torch.Tensor,
) -> None:
    """The silent sample is NaN, and a loss over the others has a finite gradient."""
    counts = torch.tensor([[0.0, 0.0], [1.0, 1.0]], requires_grad=True)

    decoded = population_decode(counts, preferred)

    assert bool(decoded[0].isnan().all())
    assert bool(decoded[1].isfinite().all())
    (gradient,) = torch.autograd.grad(decoded.nan_to_num().square().sum(), counts)
    assert gradient[0].tolist() == [0.0, 0.0]
    assert bool(gradient[1].isfinite().all())


@pytest.mark.parametrize("shape", [(3,), (2, 3, 1)])
def test_counts_without_a_batch_and_a_neuron_axis_are_refused(shape: tuple[int, ...]) -> None:
    """The readout sums over neurons, so it has to know their axis."""
    with pytest.raises(ValueError, match="spike_counts must have the shape"):
        population_decode(torch.ones(shape))


@pytest.mark.parametrize("shape", [(), (1,), (4,), (3, 2, 1), (2, 3)])
def test_preferred_values_that_do_not_fit_the_neurons_are_refused(shape: tuple[int, ...]) -> None:
    """A single value would otherwise stand for every neuron."""
    with pytest.raises(ValueError, match="preferred_values must have 3 rows"):
        population_decode(torch.ones(2, 3), torch.ones(shape))


def test_a_readout_has_the_exact_gradient() -> None:
    """The gradient to the counts agrees with finite differences."""
    counts = torch.tensor([[1.0, 2.0, 4.0]], dtype=torch.float64, requires_grad=True)
    values = torch.tensor([math.pi, -1.0, 2.5], dtype=torch.float64)

    assert torch.autograd.gradcheck(lambda c: population_decode(c, values), (counts,))
