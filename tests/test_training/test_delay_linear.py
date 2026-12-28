# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Learnable delay layer tests

"""Every sample of a batch sees its own inputs again after the delay of each synapse."""

from __future__ import annotations

import copy
import math
import pickle

import numpy as np
import pytest

pytest.importorskip("torch")
import torch

from sc_neurocore.network.population import Population
from sc_neurocore.network.projection import Projection
from sc_neurocore.training import DelayLinear


def _layer(
    delay: list[list[float]], weight: list[list[float]], *, max_delay: int, bias: bool = False
) -> DelayLinear:
    layer = DelayLinear(len(delay[0]), len(delay), max_delay=max_delay, bias=bias, init_delay=0.0)
    layer.load_state_dict(
        {"delay": torch.tensor(delay), "weight": torch.tensor(weight)}, strict=not bias
    )
    return layer


class _Sequence(torch.nn.Module):
    """Run a whole sequence, as a model that holds the layer does."""

    def __init__(self, layer: DelayLinear) -> None:
        super().__init__()
        self.layer = layer

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the outputs of all steps."""
        return _run(self.layer, inputs)


def _run(layer: DelayLinear, inputs: torch.Tensor) -> torch.Tensor:
    layer.reset()
    return torch.stack([layer.step(x) for x in inputs])


def _interpolated(
    layer: DelayLinear, inputs: torch.Tensor
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
    """Evaluate the defining sum synapse by synapse, (time, batch, out)."""
    delays = layer.delay.detach().double().numpy()
    weights = layer.weight.detach().double().numpy()
    steps, batch, sources = inputs.shape
    x = inputs.double().numpy()
    result = np.zeros((steps, batch, layer.out_features))
    result += layer.bias.detach().double().numpy()
    for t in range(steps):
        for j in range(layer.out_features):
            for i in range(sources):
                whole = math.floor(delays[j, i])
                part = delays[j, i] - whole
                for step, share in ((t - whole, 1.0 - part), (t - whole - 1, part)):
                    if step >= 0:
                        result[t, :, j] += weights[j, i] * share * x[step, :, i]
    return result


@pytest.mark.parametrize("max_delay", [1, 4, 7])
@pytest.mark.parametrize("batch", [1, 5])
def test_each_sample_gets_its_own_delayed_inputs(max_delay: int, batch: int) -> None:
    """Whole sequences agree with the sum over synapses for every sample."""
    torch.manual_seed(max_delay * 10 + batch)
    layer = DelayLinear(3, 4, max_delay=max_delay, bias=True, init_delay=0.0)
    with torch.no_grad():
        layer.delay.copy_(torch.rand(4, 3) * max_delay)
        layer.delay[0, 0] = 0.0
        layer.delay[1, 1] = max_delay
        layer.bias.copy_(torch.randn(4))
    inputs = torch.randn(3 * max_delay + 2, batch, 3)

    outputs = _run(layer, inputs).detach().numpy()

    np.testing.assert_allclose(outputs, _interpolated(layer, inputs), atol=1e-6)


def test_a_batch_equals_its_samples_one_by_one() -> None:
    """No sample changes the output of another, with or without the batch axis."""
    torch.manual_seed(7)
    layer = DelayLinear(6, 3, max_delay=5, bias=True, init_delay=2.25)
    with torch.no_grad():
        layer.bias.copy_(torch.tensor([0.5, -1.0, 2.0]))
    inputs = torch.randn(9, 4, 6)

    together = _run(layer, inputs)

    assert together.shape == (9, 4, 3)
    for sample in range(4):
        alone = _run(layer, inputs[:, sample])
        assert alone.shape == (9, 3)
        torch.testing.assert_close(alone, together[:, sample])


def test_a_spike_arrives_after_the_delay_of_its_synapse() -> None:
    """One spike gives the weight once, or two shares of it around a fractional delay."""
    layer = _layer([[3.0, 1.25]], [[2.0, 4.0]], max_delay=4)
    spikes = torch.zeros(6, 2)
    spikes[0] = 1.0

    outputs = _run(layer, spikes).squeeze(1)

    assert outputs.tolist() == [0.0, 3.0, 1.0, 2.0, 0.0, 0.0]


def test_the_layer_without_a_delay_is_a_linear_layer() -> None:
    """A maximum of zero steps leaves the weighted sum of the present input."""
    layer = _layer([[0.0, 0.0]], [[2.0, -3.0]], max_delay=0)
    assert _run(layer, torch.tensor([[1.0, 1.0], [5.0, 2.0]])).tolist() == [[-1.0], [4.0]]


def test_the_gradients_agree_with_finite_differences() -> None:
    """Weights, delays, bias and all earlier inputs have the exact gradient."""
    torch.manual_seed(3)
    layer = DelayLinear(2, 3, max_delay=3, bias=True, init_delay=0.0).double()
    parameters = {
        "weight": torch.randn(3, 2, dtype=torch.float64, requires_grad=True),
        "delay": (torch.rand(3, 2, dtype=torch.float64) * 0.8 + 1.1).requires_grad_(),
        "bias": torch.randn(3, dtype=torch.float64, requires_grad=True),
    }
    inputs = torch.randn(5, 2, 2, dtype=torch.float64, requires_grad=True)

    def outputs(
        weight: torch.Tensor, delay: torch.Tensor, bias: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        values = {"layer.weight": weight, "layer.delay": delay, "layer.bias": bias}
        result: torch.Tensor = torch.func.functional_call(_Sequence(layer), values, (x,))
        return result

    assert torch.autograd.gradcheck(outputs, (*parameters.values(), inputs))


@pytest.mark.parametrize(
    ("delay", "expected"), [(1.0, 7.0 - 4.0), (2.0, 7.0 - 4.0), (0.0, 4.0 - 1.0)]
)
def test_a_whole_delay_still_has_a_gradient(delay: float, expected: float) -> None:
    """The slope at a whole step is the one towards the later neighbour, at the end the earlier."""
    layer = _layer([[delay]], [[1.0]], max_delay=2)
    output = _run(layer, torch.tensor([[7.0], [4.0], [1.0]]))[-1]
    (slope,) = torch.autograd.grad(output.sum(), layer.delay)
    assert slope.item() == expected


def test_a_layer_in_front_learns_through_the_delay() -> None:
    """The loss of a late step reaches the weights that made an early input."""
    front = torch.nn.Linear(2, 2, bias=False)
    layer = _layer([[2.0, 2.0]], [[1.0, 10.0]], max_delay=2)
    x = torch.tensor([[1.0, 3.0]])
    outputs = [layer.step(front(x if step == 0 else torch.zeros(1, 2))) for step in range(3)]

    (gradient,) = torch.autograd.grad(outputs[2].sum(), front.weight)

    assert gradient.tolist() == [[1.0, 3.0], [10.0, 30.0]]


def test_the_optimiser_finds_the_delay_of_a_teacher() -> None:
    """Gradient descent moves each delay to the one that produced the targets."""
    torch.manual_seed(11)
    inputs = torch.randn(40, 8, 2)
    teacher = _layer([[1.0, 3.0]], [[1.0, 1.0]], max_delay=4)
    targets = _run(teacher, inputs).detach()
    layer = _layer([[1.6, 2.4]], [[1.0, 1.0]], max_delay=4)
    optimiser = torch.optim.SGD([layer.delay], lr=0.2)
    for _ in range(60):
        optimiser.zero_grad()
        torch.autograd.backward(torch.nn.functional.mse_loss(_run(layer, inputs), targets))
        optimiser.step()

    assert layer.delay.detach()[0].tolist() == pytest.approx([1.0, 3.0], abs=0.02)


def test_truncated_backpropagation_keeps_the_inputs_on_their_way() -> None:
    """A cut history still delivers its values, and a second backward pass succeeds."""
    front = torch.nn.Linear(1, 1, bias=False)
    layer = _layer([[1.0]], [[1.0]], max_delay=1)
    torch.autograd.backward(layer.step(front(torch.ones(1, 1))).sum())
    layer.detach_history()

    output = layer.step(front(torch.zeros(1, 1)))

    assert output.item() == front.weight.item()
    torch.autograd.backward(output.sum())


def test_a_history_with_a_used_graph_needs_a_cut() -> None:
    """Without a cut the second pass runs into the freed graph of the first."""
    front = torch.nn.Linear(1, 1, bias=False)
    layer = _layer([[1.0]], [[1.0]], max_delay=1)
    torch.autograd.backward(layer.step(front(torch.ones(1, 1))).sum())
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        torch.autograd.backward(layer.step(front(torch.zeros(1, 1))).sum())


def test_reset_forgets_the_inputs_and_the_batch_size() -> None:
    """A new sequence starts empty and may have another batch size."""
    layer = _layer([[1.0]], [[1.0]], max_delay=2)
    layer.step(torch.ones(3, 1))
    with pytest.raises(ValueError, match="batch size changed from 3 to 2"):
        layer.step(torch.ones(2, 1))
    layer.reset()
    assert layer.step(torch.ones(2, 1)).tolist() == [[0.0], [0.0]]
    assert layer.step(torch.zeros(2, 1)).tolist() == [[1.0], [1.0]]


@pytest.mark.parametrize("shape", [(), (2,), (4, 2), (1, 4, 3)])
def test_an_input_of_another_shape_is_refused(shape: tuple[int, ...]) -> None:
    """The last axis holds the inputs, and only a batch axis may precede it."""
    with pytest.raises(ValueError, match=r"expected shape \(batch, 3\) or \(3,\)"):
        DelayLinear(3, 2).step(torch.zeros(shape))


@pytest.mark.parametrize("dtype", [torch.bool, torch.int64, torch.float64])
def test_spikes_of_any_type_are_read_as_numbers(dtype: torch.dtype) -> None:
    """The input takes the type of the weights."""
    layer = _layer([[0.0, 0.0]], [[2.0, 4.0]], max_delay=1)
    output = layer.step(torch.tensor([1, 1]).to(dtype))
    assert output.dtype == torch.float32
    assert output.tolist() == [6.0]


@pytest.mark.parametrize(
    ("sizes", "init_delay", "message"),
    [
        ((0, 1, 4), 1.0, "must be positive"),
        ((1, 0, 4), 1.0, "must be positive"),
        ((1, 1, -1), 0.0, "max_delay must be non-negative"),
        ((1, 1, 4), -0.5, r"init_delay must lie in \[0, 4\], got -0.5"),
        ((1, 1, 4), 4.5, r"init_delay must lie in \[0, 4\], got 4.5"),
        ((1, 1, 4), math.nan, r"init_delay must lie in \[0, 4\], got nan"),
    ],
)
def test_a_layer_that_cannot_delay_is_refused(
    sizes: tuple[int, int, int], init_delay: float, message: str
) -> None:
    """Sizes and the first delay must describe a possible layer."""
    with pytest.raises(ValueError, match=message):
        DelayLinear(sizes[0], sizes[1], max_delay=sizes[2], init_delay=init_delay)


def test_a_delay_outside_the_range_runs_at_its_end() -> None:
    """An optimiser may leave the range; the layer and the export use the limits."""
    layer = _layer([[-5.0, 100.0]], [[1.0, 10.0]], max_delay=2)
    spikes = torch.zeros(4, 2)
    spikes[0] = 1.0
    assert _run(layer, spikes).squeeze(1).tolist() == [1.0, 0.0, 10.0, 0.0]
    assert layer.delays_int.tolist() == [[0, 2]]


def test_a_delay_that_training_lost_is_not_exported() -> None:
    """NaN has no number of steps; it would have been the smallest 64-bit integer."""
    layer = _layer([[1.0, math.nan]], [[1.0, 1.0]], max_delay=2)
    with pytest.raises(ValueError, match="a delay is NaN"):
        _ = layer.delays_int
    with pytest.raises(ValueError, match="a delay is NaN"):
        layer.to_nir_delay_array()


def test_a_projection_runs_the_exported_delays_on_their_own_synapses() -> None:
    """The network engine answers a spike train as the trained layer does."""
    torch.manual_seed(5)
    layer = DelayLinear(3, 4, max_delay=6, init_delay=0.0)
    with torch.no_grad():
        layer.delay.copy_(torch.randint(0, 7, (4, 3)))
    delays = layer.to_nir_delay_array()
    assert (delays.dtype, delays.shape) == (np.dtype(np.float64), (12,))
    projection = Projection(
        Population("AdaptiveThresholdIFNeuron", 3),
        Population("AdaptiveThresholdIFNeuron", 4),
        weight=1.0,
        delay=delays,
        topology=(
            np.arange(0, 13, 4),
            np.tile(np.arange(4), 3),
            layer.weight.detach().double().T.reshape(-1).numpy(),
        ),
    )
    spikes = torch.randint(0, 2, (20, 3)).float()

    expected = _run(layer, spikes).detach().numpy()
    currents = np.stack([projection.propagate(x.double().numpy()) for x in spikes])

    np.testing.assert_allclose(currents, expected, atol=1e-6)


def test_a_fixed_delay_is_no_parameter() -> None:
    """Without learning the delay is stored but not trained."""
    layer = DelayLinear(3, 2, max_delay=4, learn_delay=False, init_delay=3.7)
    assert [name for name, _ in layer.named_parameters()] == ["weight"]
    assert layer.state_dict()["delay"].shape == (2, 3)
    assert layer.delays_int.tolist() == [[4, 4, 4], [4, 4, 4]]
    assert layer.step(torch.ones(3)).shape == (2,)
    assert "max_delay=4, learn_delay=False" in repr(layer)


def test_an_older_checkpoint_loads_without_its_history() -> None:
    """Checkpoints up to 4.3 hold the history of one sample beside the parameters."""
    model = torch.nn.Sequential(DelayLinear(2, 1, max_delay=4))
    state = {name: torch.full_like(value, 0.5) for name, value in model.state_dict().items()}
    assert sorted(state) == ["0.delay", "0.weight"]

    model.load_state_dict({**state, "0._history": torch.zeros(5, 2)})

    assert all(bool((value == 0.5).all()) for value in model.state_dict().values())


def test_a_copy_continues_the_sequence_on_its_own() -> None:
    """A copy keeps the inputs on their way, although they belong to a graph."""
    front = torch.nn.Linear(1, 1, bias=False)
    layer = _layer([[1.0]], [[1.0]], max_delay=1)
    layer.step(front(torch.ones(1, 1)))

    copies = [copy.deepcopy(layer), pickle.loads(pickle.dumps(layer))]  # nosec B301

    expected = [[front.weight.item()]]
    assert layer.step(torch.zeros(1, 1)).tolist() == expected
    assert [item.step(torch.zeros(1, 1)).tolist() for item in copies] == [expected, expected]
