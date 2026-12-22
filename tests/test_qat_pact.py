# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — PACT activation tests

"""Check the clipping activation against the equations of Choi et al. (2018)."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("torch")
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from sc_neurocore.qat import PACTActivation


def _gradients(activation: PACTActivation, x: torch.Tensor) -> tuple[float, list[float]]:
    """Return the gradients of the summed output to the bound and to each input."""
    probe = x.clone().requires_grad_(True)
    to_alpha, to_x = torch.autograd.grad(activation(probe).sum(), (activation.alpha, probe))
    return float(to_alpha), to_x.tolist()


@pytest.mark.parametrize("n_bits", [2, 3, 4, 8])
def test_the_output_is_the_nearest_level_to_the_clipped_input(n_bits: int) -> None:
    """Equations 1 and 2: the levels are multiples of the bound over the largest code."""
    alpha = 2.0
    level = alpha / (2**n_bits - 1)
    x = torch.linspace(-3.0, 5.0, 201)
    output = PACTActivation(n_bits, alpha_init=alpha)(x).detach()
    clipped = 0.5 * (x.abs() - (x - alpha).abs() + alpha)

    assert float((output - clipped).abs().max()) <= level / 2 * (1 + 1e-4)
    torch.testing.assert_close(output, torch.round(output / level) * level)
    assert (output[0].item(), output[-1].item()) == (0.0, pytest.approx(alpha))


@pytest.mark.parametrize("n_bits", [2, 8])
def test_every_input_below_the_bound_has_a_gradient(n_bits: int) -> None:
    """The gradient is one inside the clip, also for inputs that take the outermost levels."""
    activation = PACTActivation(n_bits, alpha_init=1.0)
    inside = torch.tensor([0.0, 0.01, 0.2, 0.5, 0.9, 0.999])
    assert _gradients(activation, inside) == (0.0, [1.0] * 6)


def test_the_bound_learns_from_saturated_inputs() -> None:
    """Each input at or above the bound gives the bound a gradient of one and has none itself."""
    activation = PACTActivation(4, alpha_init=2.0)
    x = torch.tensor([-1.0, 0.5, 2.0, 3.0, 40.0])
    assert _gradients(activation, x) == (3.0, [0.0, 1.0, 0.0, 0.0, 0.0])


def test_the_bound_shrinks_by_the_penalty_alone() -> None:
    """Without saturated inputs only the L2 penalty of the paper moves the bound."""
    x = torch.rand(256, generator=torch.Generator().manual_seed(0)) * 0.5
    ends = []
    for penalty in (0.0, 0.1):
        activation = PACTActivation(4, alpha_init=4.0)
        optimiser = torch.optim.SGD(activation.parameters(), lr=0.5, weight_decay=penalty)
        for _ in range(200):
            optimiser.zero_grad()
            torch.autograd.backward(((activation(x) - x) ** 2).mean())
            optimiser.step()
        ends.append(activation.alpha.item())
    assert ends[0] == 4.0
    assert 0.1 < ends[1] < 1.0


def test_the_bound_grows_where_it_cuts_the_signal() -> None:
    """A bound that starts below the inputs rises towards their range."""
    x = torch.linspace(0.0, 3.0, 64)
    activation = PACTActivation(4, alpha_init=0.2)
    optimiser = torch.optim.SGD(activation.parameters(), lr=0.5)
    for _ in range(200):
        optimiser.zero_grad()
        torch.autograd.backward(((activation(x) - x) ** 2).mean())
        optimiser.step()
    assert activation.alpha.item() == pytest.approx(3.0, abs=0.3)


@pytest.mark.parametrize("bound", [0.0, -2.0])
def test_a_bound_below_zero_can_be_learned_back(bound: float) -> None:
    """An optimiser step beyond zero silences the activation but not its gradient."""
    activation = PACTActivation(4)
    with torch.no_grad():
        activation.alpha.fill_(bound)
    x = torch.tensor([-1.0, 1.0, 2.0])
    assert activation(x).abs().max().item() <= 1e-8
    assert _gradients(activation, x)[0] == 2.0
    codes, scale = activation.quantize(x)
    assert codes.tolist() == [0, 15, 15] and scale.item() == pytest.approx(1e-8 / 15)


@given(
    values=st.lists(st.floats(-100, 100, width=32), min_size=1, max_size=10),
    n_bits=st.integers(2, 12),
    alpha=st.floats(0.01, 50),
)
@settings(max_examples=80, deadline=None)
def test_codes_times_scale_are_the_activation(
    values: list[float], n_bits: int, alpha: float
) -> None:
    """The exported codes stay on the unsigned grid and give the output of the training."""
    activation = PACTActivation(n_bits, alpha_init=alpha)
    x = torch.tensor(values, requires_grad=True)
    codes, scale = activation.quantize(x)

    assert codes.dtype == torch.int32 and not scale.requires_grad
    assert int(codes.min()) >= 0 and int(codes.max()) <= 2**n_bits - 1
    assert scale.item() == pytest.approx(alpha / (2**n_bits - 1))
    assert torch.equal(codes * scale, activation(x).detach())


@pytest.mark.parametrize("alpha", [0.7, 1.4, 2.7, 5.4])
def test_a_saturated_input_does_not_pass_the_last_code(alpha: float) -> None:
    """With these bounds the division in float32 rounds up to a code beyond the grid."""
    activation = PACTActivation(23, alpha_init=alpha)
    codes, _ = activation.quantize(torch.tensor([1e9]))
    assert codes.item() == activation.n_levels == 2**23 - 1


@pytest.mark.parametrize("bound", [math.nan, math.inf])
def test_nan_and_a_bound_that_diverged_have_no_code(bound: float) -> None:
    """An infinite input saturates; NaN is refused, and so is a bound without a step."""
    activation = PACTActivation(4)
    assert activation.quantize(torch.tensor([-math.inf, math.inf]))[0].tolist() == [0, 15]
    message = "integer codes need a finite bound and inputs that are not NaN"
    with pytest.raises(ValueError, match=message):
        activation.quantize(torch.tensor([1.0, math.nan]))
    with torch.no_grad():
        activation.alpha.fill_(bound)
    for inputs in (torch.ones(1), torch.zeros(0)):
        with pytest.raises(ValueError, match=message):
            activation.quantize(inputs)


@pytest.mark.parametrize(("n_bits", "message"), [(1, ">= 2, got 1"), (25, "<= 24, got 25")])
def test_a_width_without_a_usable_grid_is_refused(n_bits: int, message: str) -> None:
    """The widths are those of the other quantisers."""
    with pytest.raises(ValueError, match=message):
        PACTActivation(n_bits)


@pytest.mark.parametrize("alpha", [0.0, -1.0, math.nan, math.inf])
def test_a_first_bound_without_a_range_is_refused(alpha: float) -> None:
    """The activation needs an interval to start from."""
    with pytest.raises(ValueError, match="alpha_init must be positive and finite"):
        PACTActivation(4, alpha_init=alpha)


def test_the_text_names_width_and_bound() -> None:
    """A printed model shows both values."""
    assert str(PACTActivation()) == "PACTActivation(n_bits=8, alpha=6.000)"
