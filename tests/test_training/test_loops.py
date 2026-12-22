# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Training and evaluation loops against a calculation by hand

"""Train and evaluate small networks, and choose the device that computes."""

from __future__ import annotations

from collections.abc import Callable
import copy
from functools import partial
import warnings

import pytest

pytest.importorskip("torch")

import torch
from torch.utils.data import DataLoader, TensorDataset

from sc_neurocore.training import (
    ConvSpikingNet,
    SpikingNet,
    atan_surrogate,
    auto_device,
    evaluate,
    fast_sigmoid,
    membrane_loss,
    sigmoid_surrogate,
    spike_count_loss,
    spike_rate_loss,
    straight_through,
    superspike,
    train_epoch,
    triangular,
)
from sc_neurocore.training.loops import build_has_kernels

Loss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
Batch = tuple[torch.Tensor, torch.Tensor]
STEPS = 4


def _rate_loss(counts: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Return the loss of the firing rates for the number of steps of these tests."""
    return spike_rate_loss(counts, targets, n_timesteps=STEPS)


def _dense() -> tuple[torch.nn.Module, TensorDataset]:
    """Return a dense network and nine images of 2x3 points, so that the last batch is short."""
    torch.manual_seed(3)
    network = SpikingNet(n_input=6, n_hidden=12, n_output=3, n_layers=1)
    return network, TensorDataset(4.0 * torch.rand(9, 2, 3), torch.arange(9) % 3)


def _convolutional() -> tuple[torch.nn.Module, TensorDataset]:
    """Return a convolutional network and three images of 28x28 points."""
    torch.manual_seed(3)
    return ConvSpikingNet(n_output=3), TensorDataset(
        3.0 * torch.rand(3, 1, 28, 28), torch.arange(3)
    )


def _by_hand(
    model: torch.nn.Module,
    batches: list[Batch],
    loss_fn: Loss,
    rate: float | None,
    norm: float | None = None,
) -> tuple[float, float]:
    """Run plain gradient descent, or no update without a rate; return loss and accuracy."""
    losses: list[float] = []
    hits: list[bool] = []
    parameters = list(model.parameters())
    for samples, targets in batches:
        counts, _ = model(torch.stack([samples] * STEPS))
        loss = loss_fn(counts, targets)
        losses += [loss.item()] * len(targets)
        hits += (counts.argmax(1) == targets).tolist()
        if rate is None:
            continue
        gradients = torch.autograd.grad(loss, parameters)
        length = torch.sqrt(sum((g.square().sum() for g in gradients), torch.zeros(())))
        share = 1.0 if norm is None else min(1.0, norm / (length.item() + 1e-6))
        with torch.no_grad():
            for parameter, gradient in zip(parameters, gradients, strict=True):
                parameter.sub_(rate * share * gradient)
    return sum(losses) / len(losses), sum(hits) / len(hits)


@pytest.mark.parametrize("norm", [None, 0.05, 1e3])
@pytest.mark.parametrize("loss_fn", [spike_count_loss, membrane_loss, _rate_loss])
def test_an_epoch_updates_the_network_after_each_batch(loss_fn: Loss, norm: float | None) -> None:
    """Loss, accuracy and every parameter equal those of gradient descent by hand."""
    model, data = _dense()
    reference = copy.deepcopy(model)
    loader = DataLoader(data, batch_size=4)
    flat = [(samples.flatten(1), targets) for samples, targets in loader]
    before = [parameter.detach().clone() for parameter in model.parameters()]
    model.eval()

    result = train_epoch(
        model,
        loader,
        torch.optim.SGD(model.parameters(), lr=0.5),
        n_timesteps=STEPS,
        loss_fn=loss_fn,
        max_grad_norm=norm,
    )

    assert model.training
    assert result == pytest.approx(_by_hand(reference, flat, loss_fn, 0.5, norm), rel=1e-5)
    pairs = list(zip(model.parameters(), reference.parameters(), strict=True))
    assert all(torch.allclose(got, wanted, rtol=1e-4, atol=1e-6) for got, wanted in pairs)
    assert not all(torch.equal(got, old) for got, old in zip(model.parameters(), before))


@pytest.mark.parametrize("make", [_dense, _convolutional])
def test_an_evaluation_changes_nothing(
    make: Callable[[], tuple[torch.nn.Module, TensorDataset]],
) -> None:
    """The result is the mean over the samples; no graph is built and no gradient is kept."""
    model, data = make()
    flatten = make is _dense
    loader = DataLoader(data, batch_size=2)
    batches = [(x.flatten(1) if flatten else x, y) for x, y in loader]
    before = copy.deepcopy(model.state_dict())

    graphs = []

    def loss(counts: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        graphs.append(counts.requires_grad)
        return spike_count_loss(counts, targets)

    result = evaluate(model, loader, STEPS, loss, torch.device("cpu"), flatten)

    assert not model.training
    assert graphs == [False] * len(batches)
    assert result == pytest.approx(_by_hand(model, batches, spike_count_loss, None), rel=1e-6)
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(torch.equal(model.state_dict()[name], old) for name, old in before.items())


def test_a_convolutional_network_is_trained_on_images() -> None:
    """Without flattening, the image reaches the network with its height and width."""
    model, data = _convolutional()
    reference = copy.deepcopy(model)
    loader = DataLoader(data, batch_size=2)

    result = train_epoch(
        model, loader, torch.optim.SGD(model.parameters(), lr=0.1), STEPS, flatten_input=False
    )

    assert result == pytest.approx(
        _by_hand(reference, list(loader), spike_count_loss, 0.1), rel=1e-4
    )


def test_images_with_the_channel_last_are_flattened_too() -> None:
    """A loader may turn the axes of a batch, which leaves its memory out of order."""

    def _turn(samples: list[Batch]) -> Batch:
        images = torch.stack([image for image, _ in samples])
        return images.transpose(1, 2), torch.stack([target for _, target in samples])

    model, data = _dense()
    images, targets = data.tensors
    turned = DataLoader(data, batch_size=9, collate_fn=_turn)
    in_order = DataLoader(TensorDataset(images.transpose(1, 2).contiguous(), targets), batch_size=9)

    assert not next(iter(turned))[0].is_contiguous()
    assert evaluate(model, turned, STEPS) == evaluate(model, in_order, STEPS)


def _train(model: torch.nn.Module, data: TensorDataset, steps: int) -> tuple[float, float]:
    """Train for one epoch with plain gradient descent."""
    return train_epoch(
        model, DataLoader(data, batch_size=4), torch.optim.SGD(model.parameters(), lr=0.1), steps
    )


def _measure(model: torch.nn.Module, data: TensorDataset, steps: int) -> tuple[float, float]:
    """Evaluate once."""
    return evaluate(model, DataLoader(data, batch_size=4), steps)


@pytest.mark.parametrize("run", [_train, _measure])
def test_a_run_that_measures_nothing_is_refused(
    run: Callable[[torch.nn.Module, TensorDataset, int], tuple[float, float]],
) -> None:
    """No time step gave the accuracy of one class, as did NaN; an empty loader divided by zero."""
    model, data = _dense()
    images, targets = data.tensors
    before = copy.deepcopy(model.state_dict())

    for steps in (0, -1):
        with pytest.raises(ValueError, match=f"n_timesteps must be at least 1, got {steps}"):
            run(model, data, steps)
    with pytest.raises(ValueError, match="the loader gave no sample"):
        run(model, TensorDataset(images[:0], targets[:0]), STEPS)
    for value in (float("nan"), float("inf")):
        broken = images.clone()
        broken[1, 0, 2] = value
        with pytest.raises(ValueError, match="the loader gave a sample with NaN or infinity"):
            run(model, TensorDataset(broken, targets), STEPS)

    assert all(torch.equal(model.state_dict()[name], old) for name, old in before.items())


@pytest.mark.parametrize(
    "surrogate",
    [
        atan_surrogate,
        fast_sigmoid,
        sigmoid_surrogate,
        straight_through,
        superspike,
        partial(triangular, width=6.0),
    ],
    ids=["atan", "fast_sigmoid", "sigmoid", "straight_through", "superspike", "triangular"],
)
def test_a_network_learns_with_each_surrogate(surrogate: Callable[..., torch.Tensor]) -> None:
    """After a short training, samples that the network has not seen are told apart.

    An output neuron starts up to four below its threshold. A triangle of width one has no
    gradient there, so the neuron would stay silent.
    """
    torch.manual_seed(5)
    targets = torch.arange(192) % 3
    centres = 1.5 * torch.eye(3).repeat(1, 2)
    samples = centres[targets] + 0.3 * torch.randn(192, 6)
    model = SpikingNet(n_input=6, n_hidden=24, n_output=3, n_layers=1, surrogate_fn=surrogate)
    seen = DataLoader(TensorDataset(samples[:128], targets[:128]), batch_size=16)
    unseen = DataLoader(TensorDataset(samples[128:], targets[128:]), batch_size=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    losses = [
        train_epoch(model, seen, optimizer, n_timesteps=12, max_grad_norm=1.0)[0] for _ in range(12)
    ]
    _, accuracy = evaluate(model, unseen, n_timesteps=12)

    assert losses[-1] < 0.5 * losses[0]
    assert accuracy >= 0.95


CU126 = ["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]
CU132 = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]
ROCM = ["gfx900", "gfx90a", "gfx1030", "gfx1100", "gfx1101", "gfx1102", "gfx1200"]


@pytest.mark.parametrize(
    ("card", "build", "served"),
    [
        ("sm_61", CU126, True),
        ("sm_61", CU132, False),
        ("sm_89", CU132, True),
        ("sm_80", ["sm_86"], False),
        ("sm_120", CU132, True),
        ("sm_110", CU132, False),
        ("sm_20", CU132, False),
        ("sm_75", ["compute_75"], False),
        ("gfx1030", ROCM, True),
        ("gfx1032", ROCM, False),
        ("gfx1102", CU132, False),
        ("sm_61", [], False),
    ],
)
def test_the_kernels_of_a_build_serve_cards(card: str, build: list[str], served: bool) -> None:
    """CUDA kernels serve later cards of the same major version, ROCm kernels their own."""
    assert build_has_kernels(card, build) is served


def _has_kernels(index: int) -> bool:
    """Return whether the build lists the architecture that a graphics card reports."""
    card = torch.cuda.get_device_properties(index)
    names = torch.cuda.get_arch_list()
    if torch.version.hip is not None:
        return card.gcnArchName.partition(":")[0] in names
    numbers = [name.removeprefix("sm_") for name in names if name.startswith("sm_")]
    return any(n[:-1] == str(card.major) and int(n[-1]) <= card.minor for n in numbers)


def test_the_first_device_with_kernels_is_chosen() -> None:
    """The choice agrees with what PyTorch says of the devices here, and nothing is reported."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cards = [f"cuda:{i}" for i in range(torch.cuda.device_count()) if _has_kernels(i)]
    if torch.backends.mps.is_available():
        cards.append("mps")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        device = auto_device()

    assert device == torch.device([*cards, "cpu"][0])
    assert (torch.arange(3, device=device) + 1).tolist() == [1, 2, 3]
