# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the trainable spiking cells

"""The trainable cells follow the equations of the papers they cite.

Every cell runs beside a scalar reference that takes one Euler step of the published
differential equation in double precision. The step length over the time constant is the
share ``1 - beta``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import pytest

pytest.importorskip("torch")
import torch
import torch.nn as nn

from sc_neurocore.training import (
    AdExCell,
    ALIFCell,
    AlphaCell,
    ExpIFCell,
    IFCell,
    LapicqueCell,
    LIFCell,
    RecurrentLIFCell,
    SecondOrderLIFCell,
    SpikeMonitor,
    SynapticCell,
    triangular,
)

State = tuple[float, ...]
Step = Callable[[Sequence[float], State, float, float], tuple[float, State]]


def _lif(
    inputs: Sequence[float], state: State, beta: float, threshold: float
) -> tuple[float, State]:
    v = state[0] - (1.0 - beta) * state[0] + inputs[0]
    return v - threshold, (v - threshold if v > threshold else v,)


def _if(
    inputs: Sequence[float], state: State, _beta: float, threshold: float
) -> tuple[float, State]:
    return _lif(inputs, state, 1.0, threshold)


def _synaptic(
    inputs: Sequence[float], state: State, beta: float, threshold: float
) -> tuple[float, State]:
    current = 0.7 * state[0] + inputs[0]
    distance, after = _lif([current], state[1:], beta, threshold)
    return distance, (current, *after)


def _alif(
    inputs: Sequence[float], state: State, _beta: float, _threshold: float
) -> tuple[float, State]:
    v = 0.85 * state[0] + inputs[0]
    distance = v - (0.9 + 0.6 * state[1])
    spike = float(distance > 0)
    return distance, (v - 0.9 * spike, 0.95 * state[1] + spike)


def _drive(v: float, rest: float) -> float:
    """Leak and upstroke of the exponential model with a slope of 0.2 and V_T = 0.7."""
    return rest - v + 0.2 * math.exp((v - 0.7) / 0.2)


def _expif(
    inputs: Sequence[float], state: State, beta: float, threshold: float
) -> tuple[float, State]:
    v = state[0] + (1.0 - beta) * _drive(state[0], 0.0) + inputs[0]
    return v - threshold, (0.0 if v > threshold else v,)


def _adex(
    inputs: Sequence[float], state: State, beta: float, threshold: float
) -> tuple[float, State]:
    before, w = state
    v = before + (1.0 - beta) * _drive(before, 0.1) - w + inputs[0]
    spike = v > threshold
    return v - threshold, (0.25 if spike else v, 0.9 * w + 0.05 * (before - 0.1) + 0.2 * spike)


def _lapicque(
    inputs: Sequence[float], state: State, _beta: float, threshold: float
) -> tuple[float, State]:
    v = state[0] + 0.5 / 8.0 * (3.0 * inputs[0] - (state[0] - 0.2))
    return v - threshold, (v - (threshold - 0.2) if v > threshold else v,)


def _alpha(
    inputs: Sequence[float], state: State, beta: float, threshold: float
) -> tuple[float, State]:
    exc, inh = 0.6 * state[0] + inputs[0], 0.4 * state[1] + inputs[1]
    distance, after = _lif([exc - inh], state[2:], beta, threshold)
    return distance, (exc, inh, *after)


class Case(NamedTuple):
    """A cell beside the reference that it must agree with.

    ``gains`` holds the change of the membrane for each input, ``learns`` the parameters
    that can be trained.
    """

    build: Callable[..., nn.Module]
    reference: Step
    states: int
    gains: tuple[float, ...] = (1.0,)
    learns: tuple[str, ...] = ("beta", "threshold")


CASES = {
    "lif": Case(lambda **k: LIFCell(beta=0.85, threshold=0.9, **k), _lif, 1),
    "if": Case(lambda **k: IFCell(threshold=0.9, **k), _if, 1, learns=("threshold",)),
    "synaptic": Case(
        lambda **k: SynapticCell(alpha=0.7, beta=0.85, threshold=0.9, **k), _synaptic, 2
    ),
    "alif": Case(
        lambda: ALIFCell(beta=0.85, threshold=0.9, rho=0.95, beta_adapt=0.6), _alif, 2, learns=()
    ),
    "expif": Case(
        lambda **k: ExpIFCell(beta=0.85, threshold=0.9, delta_t=0.2, v_rh=0.7, **k), _expif, 1
    ),
    "adex": Case(
        lambda **k: AdExCell(
            0.85, 0.9, 0.2, 0.7, a=0.05, b=0.2, rho=0.9, v_rest=0.1, v_reset=0.25, **k
        ),
        _adex,
        2,
    ),
    "lapicque": Case(
        lambda **k: LapicqueCell(tau=8.0, r=3.0, dt=0.5, threshold=0.9, v_rest=0.2, **k),
        _lapicque,
        1,
        gains=(3.0 * 0.5 / 8.0,),
        learns=("threshold",),
    ),
    "alpha": Case(
        lambda **k: AlphaCell(alpha_exc=0.6, alpha_inh=0.4, beta=0.85, threshold=0.9, **k),
        _alpha,
        3,
        gains=(1.0, -1.0),
    ),
    "second_order": Case(
        lambda **k: SecondOrderLIFCell(alpha=0.7, beta=0.85, threshold=0.9, **k), _synaptic, 2
    ),
}
FIXED_AND_LEARNT = [
    pytest.param(name, learn, id=f"{name}-{'learnt' if learn else 'fixed'}")
    for name, case in CASES.items()
    for learn in ((False, True) if case.learns else (False,))
]
LEARNING = [(name, parameter) for name, case in CASES.items() for parameter in case.learns]


def _cell(name: str, learn: bool) -> nn.Module:
    learns = CASES[name].learns if learn else ()
    return CASES[name].build(**{f"learn_{parameter}": True for parameter in learns}).double()


def _setting(cell: nn.Module, name: str) -> float:
    """Read the decay or the threshold that the cell works with; NaN if it has none."""
    return float(torch.as_tensor(getattr(cell, name, math.nan)).detach())


@pytest.mark.parametrize(("name", "learn"), FIXED_AND_LEARNT)
def test_a_cell_takes_the_step_of_its_equation(name: str, learn: bool) -> None:
    """Spikes and states of 150 random steps are those of the scalar reference."""
    case, cell = CASES[name], _cell(name, learn)
    settings = _setting(cell, "beta"), _setting(cell, "threshold")
    generator = torch.Generator().manual_seed(11)
    scale = torch.tensor([0.7 / abs(gain) for gain in case.gains], dtype=torch.float64)
    scale[1:] /= 2.0
    draws = torch.rand(150, 4, len(case.gains), dtype=torch.float64, generator=generator)
    inputs = (draws - 0.2) * scale
    states = [torch.zeros(4, dtype=torch.float64) for _ in range(case.states)]
    expected: list[State] = [(0.0,) * case.states] * 4
    fired = 0
    for step in inputs:
        spike, *states = cell(*step.unbind(-1), *states)
        rows = [
            case.reference(row, state, *settings)
            for row, state in zip(step.tolist(), expected, strict=True)
        ]
        expected = [state for _, state in rows]
        assert spike.tolist() == [float(distance > 0) for distance, _ in rows]
        torch.testing.assert_close(
            torch.stack(states, -1),
            torch.tensor(expected, dtype=torch.float64),
            rtol=0.0,
            atol=1e-9,
        )
        fired += int(spike.sum())
    assert 30 < fired < 570


@pytest.mark.parametrize(("name", "learn"), FIXED_AND_LEARNT)
def test_the_gradient_of_a_spike_is_the_surrogate_at_its_distance(name: str, learn: bool) -> None:
    """Inputs and trained parameters move a spike by the arctangent slope at ``v - theta``."""
    case, cell = CASES[name], _cell(name, learn)
    beta, threshold = _setting(cell, "beta"), _setting(cell, "threshold")
    state = (0.3, 0.2, 0.6)[-case.states :]
    for level in (0.1, 0.9):
        values = [level / abs(case.gains[0]), *(0.05 for _ in case.gains[1:])]
        inputs = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in values]
        parameters = dict(cell.named_parameters())
        spike, *_ = cell(*inputs, *(torch.tensor(v, dtype=torch.float64) for v in state))
        gradients = torch.autograd.grad(spike, [*inputs, *parameters.values()])

        distance, _ = case.reference(values, state, beta, threshold)
        slope = 1.0 / (1.0 + (math.pi * distance) ** 2)
        for gradient, gain in zip(gradients, case.gains, strict=False):
            assert float(gradient) == pytest.approx(slope * gain, rel=1e-9)
        for parameter, gradient in zip(parameters, gradients[len(inputs) :], strict=True):
            ends = []
            for shift in (1e-5, -1e-5):
                if "beta" in parameter:
                    odds = beta / (1.0 - beta) * math.exp(shift)
                    moved = odds / (1.0 + odds), threshold
                else:
                    moved = beta, threshold * math.exp(shift)
                ends.append(case.reference(values, state, *moved)[0])
            assert float(gradient) == pytest.approx(slope * (ends[0] - ends[1]) / 2e-5, rel=1e-6)


@pytest.mark.parametrize(
    ("name", "kept"), [("lif", 1.0), ("alif", 1.0), ("expif", 0.0), ("adex", 0.0)]
)
def test_only_a_membrane_that_returns_to_rest_forgets_its_input(name: str, kept: float) -> None:
    """A subtracted threshold keeps the gradient of the input, a return to rest ends it."""
    current = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    states = [torch.zeros((), dtype=torch.float64) for _ in range(CASES[name].states)]
    spike, v, *_ = _cell(name, False)(current, *states)

    assert spike.item() == 1.0
    assert torch.autograd.grad(v, current)[0].item() == kept


@pytest.mark.parametrize("beta", [0.5, 0.9])
@pytest.mark.parametrize(("delta_t", "v_rh"), [(0.5, 0.8), (0.1, 0.6)])
@pytest.mark.parametrize("learn", [False, True])
def test_an_exponential_cell_fires_from_the_rheobase_on(
    beta: float, delta_t: float, v_rh: float, learn: bool
) -> None:
    """A constant input fires the cell only above ``(1 - beta) * (v_rh - delta_t)``."""
    cell = ExpIFCell(beta=beta, delta_t=delta_t, v_rh=v_rh, learn_beta=learn)
    current = (1.0 - beta) * (v_rh - delta_t) * torch.tensor([0.0, 0.95, 1.05])
    v, fired = torch.zeros(3), torch.zeros(3)
    with torch.no_grad():
        for _ in range(1500):
            spike, v = cell(current, v)
            fired += spike

    assert fired[:2].tolist() == [0.0, 0.0] and fired[2] >= 5
    assert v[1] < v_rh


@pytest.mark.parametrize(("cell", "states"), [(ExpIFCell(), 1), (AdExCell(), 2)])
def test_an_exponential_cell_calms_down_after_a_strong_input(cell: nn.Module, states: int) -> None:
    """One input far above the threshold causes a spike, not endless firing."""
    state = [torch.zeros(()) for _ in range(states)]
    fired = []
    for step in range(120):
        spike, *state = cell(torch.tensor(5.0 if step == 0 else 0.0), *state)
        fired.append(spike.item())

    assert fired == [1.0] + [0.0] * 119
    assert abs(state[0].item()) < 0.2


def _intervals(cell: AdExCell, current: float, steps: int) -> list[int]:
    """Count the steps between the spikes that a constant input causes."""
    zero = torch.zeros((), dtype=torch.float64)
    v, w, spikes = zero, zero, []
    for step in range(steps):
        spike, v, w = cell(zero + current, v, w)
        if spike > 0:
            spikes.append(step)
    return [after - before for before, after in zip(spikes, spikes[1:], strict=False)]


def test_the_adaptive_exponential_cell_fires_in_the_documented_patterns() -> None:
    """The cell fires tonically, adapts, bursts and fires irregularly."""

    def fire(a: float, b: float, v_reset: float | None) -> list[int]:
        cell = AdExCell(0.95, 1.0, 0.1, 0.6, a=a, b=b, rho=0.99, v_reset=v_reset)
        return _intervals(cell, 0.05, 1200)

    tonic = fire(a=0.0, b=0.0, v_reset=None)
    assert len(tonic) > 30 and len(set(tonic)) == 1

    adapting = fire(a=0.0, b=0.005, v_reset=None)
    assert adapting[:4] == sorted(set(adapting[:4]))
    assert min(adapting[10:]) > 1.2 * adapting[0]
    assert max(adapting[10:]) - min(adapting[10:]) <= 1

    bursting = fire(a=0.0, b=0.01, v_reset=0.8)
    pauses = [place for place, interval in enumerate(bursting) if interval > 60]
    assert len(pauses) >= 5
    assert all(3 <= after - before <= 7 for before, after in zip(pauses, pauses[1:], strict=False))
    assert max(interval for interval in bursting if interval <= 60) < 40

    cell = AdExCell(0.94, 1.0, 0.1, 0.5, a=-2e-4, b=0.0075, rho=0.996, v_reset=0.625)
    irregular = _intervals(cell, 0.04, 6000)[20:]
    for period in range(1, 21):
        shifted = zip(irregular, irregular[period:], strict=False)
        assert max(abs(first - second) for first, second in shifted) > 10


def test_the_adaptive_exponential_cell_rests_at_its_resting_voltage() -> None:
    """Without input the membrane stays at ``v_rest``, and returns to it from both sides."""
    cell = AdExCell(v_rest=0.5, v_rh=4.0, delta_t=0.1, threshold=5.0, a=0.001)
    v, w = torch.tensor([0.5, 0.0, 1.5]), torch.zeros(3)
    first, _ = cell(torch.zeros(3), v, w)[1:]
    for _ in range(2000):
        _, v, w = cell(torch.zeros(3), v, w)

    assert first[0].item() == pytest.approx(0.5, abs=1e-6)
    torch.testing.assert_close(v, torch.full((3,), 0.5), rtol=0.0, atol=1e-5)
    torch.testing.assert_close(w, torch.zeros(3), rtol=0.0, atol=1e-5)


def test_the_upstroke_is_limited() -> None:
    """Far above ``v_rh`` one step adds the exponential of five and stays finite."""
    cell = ExpIFCell(beta=0.9, threshold=1000.0, delta_t=0.5, v_rh=0.8)

    _, v = cell(torch.zeros(()), torch.tensor(500.0))

    assert v.item() == pytest.approx(450.0 + 0.1 * 0.5 * math.exp(5.0), rel=1e-6)


@pytest.mark.parametrize("cell", [LIFCell(), IFCell()])
def test_a_membrane_at_the_threshold_does_not_fire(cell: nn.Module) -> None:
    """The threshold itself is not enough for a spike."""
    spike, v = cell(torch.tensor([1.0, 1.0001]), torch.zeros(2))

    assert spike.tolist() == [0.0, 1.0]
    assert v.tolist() == pytest.approx([1.0, 0.0001], abs=1e-6)


def test_the_surrogate_of_the_caller_is_used() -> None:
    """A window of 0.1 around the threshold lets no gradient pass at a distance of 0.5."""
    cell = LIFCell(surrogate_fn=lambda x: triangular(x, width=0.1))
    current = torch.tensor([0.5, 1.05], requires_grad=True)

    spike, _ = cell(current, torch.zeros(2))

    gradient = torch.autograd.grad(spike.sum(), current)[0]
    assert gradient.tolist() == pytest.approx([0.0, 5.0], abs=1e-4)


@pytest.mark.parametrize(("name", "parameter"), LEARNING)
def test_a_learnt_parameter_starts_at_its_value_and_is_loaded_again(
    name: str, parameter: str
) -> None:
    """The cell works with the given value, trains it and takes it from a checkpoint."""
    build = CASES[name].build
    fixed, learnt = build(), build(**{f"learn_{parameter}": True})
    assert _setting(learnt, parameter) == pytest.approx(_setting(fixed, parameter), rel=1e-6)
    assert not list(fixed.parameters())
    (trained,) = learnt.parameters()

    with torch.no_grad():
        trained.add_(0.25)
    assert _setting(learnt, parameter) > _setting(fixed, parameter) + 0.01
    copy = build(**{f"learn_{parameter}": True})
    copy.load_state_dict(learnt.state_dict())
    assert _setting(copy, parameter) == _setting(learnt, parameter)


@pytest.mark.parametrize(("name", "parameter"), LEARNING)
def test_a_value_that_cannot_be_learnt_is_refused(name: str, parameter: str) -> None:
    """A learnt decay lies in [0, 1] and a learnt threshold is positive and finite."""
    cell = {
        "lif": LIFCell,
        "if": IFCell,
        "synaptic": SynapticCell,
        "expif": ExpIFCell,
        "adex": AdExCell,
        "lapicque": LapicqueCell,
        "alpha": AlphaCell,
        "second_order": SecondOrderLIFCell,
    }[name]
    wrong = (-0.1, 1.1, math.nan) if parameter == "beta" else (0.0, -1.0, math.inf, math.nan)
    for value in wrong:
        with pytest.raises(ValueError, match=f"a learnt {parameter} must"):
            cell(**{parameter: value, f"learn_{parameter}": True})


@pytest.mark.parametrize("beta", [0.0, 1.0])
def test_a_learnt_decay_may_start_at_either_end(beta: float) -> None:
    """The ends of the range are moved inside by no more than single precision shows."""
    assert LIFCell(beta=beta, learn_beta=True).beta.item() == pytest.approx(beta, abs=2e-7)


@pytest.mark.parametrize("cell", [ExpIFCell, AdExCell])
@pytest.mark.parametrize("delta_t", [0.0, -0.5, math.inf, math.nan])
def test_an_upstroke_without_a_slope_is_refused(
    cell: type[ExpIFCell] | type[AdExCell], delta_t: float
) -> None:
    """The slope factor is a positive voltage."""
    with pytest.raises(ValueError, match="delta_t must be positive and finite"):
        cell(delta_t=delta_t)


def test_a_reset_to_zero_is_not_taken_as_missing() -> None:
    """The cell returns to a given voltage of zero although it rests elsewhere."""
    cell = AdExCell(v_rest=0.3, v_reset=0.0)
    spike, v, _ = cell(torch.tensor(5.0), torch.tensor(0.3), torch.tensor(0.0))

    assert (spike.item(), v.item()) == (1.0, 0.0)


@pytest.mark.parametrize("v_reset", [1.0, 2.0, math.nan])
def test_a_reset_that_does_not_end_the_spike_is_refused(v_reset: float) -> None:
    """After a spike the membrane lies below the threshold."""
    with pytest.raises(ValueError, match="v_reset must be below the threshold 1.0"):
        AdExCell(v_reset=v_reset)


@pytest.mark.parametrize("learn", [False, True])
def test_a_recurrent_cell_adds_the_projected_spikes_of_the_last_step(learn: bool) -> None:
    """The input is that of an LIF cell plus an orthogonal matrix times the spikes."""
    torch.manual_seed(5)
    cell = RecurrentLIFCell(6, beta=0.7, threshold=0.4, learn_beta=learn, learn_threshold=learn)
    weight = cell.recurrent.weight.detach()
    torch.testing.assert_close(weight @ weight.T, 0.25 * torch.eye(6))
    current, v = torch.rand(3, 6), torch.rand(3, 6)
    last = (torch.rand(3, 6) > 0.5).float()
    monitor = SpikeMonitor(cell)

    spike, after = cell(current, v, last)

    membrane = 0.7 * v + current + last @ weight.T
    assert spike.tolist() == (membrane > 0.4).float().tolist()
    assert 0 < int(spike.sum()) < 18
    torch.testing.assert_close(after, membrane - 0.4 * spike)
    recorded = monitor.get("lif")
    assert recorded is not None and torch.equal(recorded, spike.detach()[None])
    gradient = torch.autograd.grad(spike.sum(), cell.recurrent.weight)[0]
    slope = 1.0 / (1.0 + (math.pi * (membrane - 0.4)) ** 2)
    torch.testing.assert_close(gradient, slope.T @ last)


@pytest.mark.parametrize("name", CASES)
def test_a_cell_keeps_single_precision(name: str) -> None:
    """Spikes and states have the shape and the type of the input."""
    case = CASES[name]
    tensors = [torch.full((2, 5), 0.3) for _ in range(len(case.gains) + case.states)]

    outputs = case.build()(*tensors)

    assert len(outputs) == 1 + case.states
    assert {(o.dtype, tuple(o.shape)) for o in outputs} == {(torch.float32, (2, 5))}
