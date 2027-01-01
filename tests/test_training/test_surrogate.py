# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Surrogate gradients against the functions they come from

"""Compare each surrogate gradient with the derivative of its smooth function."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any, Literal, NamedTuple
import warnings

import pytest

pytest.importorskip("torch")

import torch

from sc_neurocore.training import LIFCell, surrogate

Call = Callable[..., torch.Tensor]


class Case(NamedTuple):
    """One surrogate with the smooth function whose derivative is its gradient."""

    name: str
    parameter: str | None
    default: float
    smooth: Callable[[torch.Tensor, float], torch.Tensor]


def _triangle_integral(x: torch.Tensor, width: float) -> torch.Tensor:
    """Return the area of a triangle of area one and half base ``width`` from 0 to ``x``."""
    inside = x.clamp(-width, width)
    return inside / width - inside * inside.abs() / (2.0 * width**2)


CASES = [
    Case("fast_sigmoid", "slope", 25.0, lambda x, k: k * x / (1.0 + k * x.abs())),
    Case("superspike", "beta", 10.0, lambda x, k: x / (1.0 + k * x.abs())),
    Case("atan_surrogate", "alpha", 2.0, lambda x, k: torch.atan(math.pi * k * x / 2) / math.pi),
    Case("sigmoid_surrogate", "slope", 5.0, lambda x, k: torch.sigmoid(k * x)),
    Case("straight_through", None, 1.0, lambda x, k: k * x),
    Case("triangular", "width", 1.0, _triangle_integral),
]
PATHS = ["custom_op", "legacy_autograd"]
every_case = pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
every_path = pytest.mark.parametrize("path", PATHS)


def _call(case: Case, path: str) -> Call:
    """Return the public function that names the path in its own name."""
    suffix = "custom_op" if path == "custom_op" else "legacy"
    function: Call = getattr(surrogate, f"{case.name}_{suffix}")
    return function


def _gradient(
    function: Call, x: torch.Tensor, weight: torch.Tensor, **options: Any
) -> torch.Tensor:
    """Return the gradient that arrives at ``x`` when ``weight`` arrives at the spikes."""
    probe = x.clone().requires_grad_(True)
    (gradient,) = torch.autograd.grad(function(probe, **options), probe, weight)
    return gradient


def test_the_two_paths_are_named() -> None:
    """The dispatcher knows the paths that the constant lists, and no other."""
    assert list(surrogate.SURROGATE_PATHS) == PATHS
    other: Any = "script"
    with pytest.raises(ValueError, match="Unknown surrogate path: 'script'"):
        surrogate.fast_sigmoid(torch.zeros(1), path=other)


@every_path
@every_case
def test_a_spike_follows_where_the_input_is_positive(case: Case, path: str) -> None:
    """Zero gives no spike; a floating input keeps its precision, another gives float32."""
    values = [[-1.5, -0.1, 0.0], [1e-3, 0.2, 3.0]]
    for dtype in (torch.float16, torch.float32, torch.float64):
        spikes = _call(case, path)(torch.tensor(values, dtype=dtype))
        assert spikes.dtype == dtype
        assert spikes.tolist() == [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]

    spikes = _call(case, path)(torch.tensor([-2, 0, 3]))
    assert (spikes.dtype, spikes.tolist()) == (torch.float32, [0.0, 0.0, 1.0])


@pytest.mark.parametrize("factor", [None, 0.4, 3.0])
@every_path
@every_case
def test_the_gradient_is_the_derivative_of_the_smooth_function(
    case: Case, path: Literal["custom_op", "legacy_autograd"], factor: float | None
) -> None:
    """The gradient equals the derivative times the gradient of the spikes."""
    x = torch.tensor([[-4.0, -0.7, -0.03, 0.0], [0.01, 0.35, 0.999, 6.0]], dtype=torch.float64)
    weight = torch.tensor([[1.0, -2.0, 0.5, 3.0], [0.25, -1.0, 7.0, 2.0]], dtype=torch.float64)
    options: dict[str, float] = {}
    value = case.default
    if factor is not None and case.parameter is not None:
        value = case.default * factor
        options = {case.parameter: value}
    expected = _gradient(lambda probe: case.smooth(probe, value), x, weight)

    named = _gradient(_call(case, path), x, weight, **options)
    dispatched = _gradient(getattr(surrogate, case.name), x, weight, path=path, **options)

    assert torch.allclose(named, expected, rtol=1e-12, atol=1e-15)
    assert torch.equal(dispatched, named)
    assert expected.count_nonzero() >= 4


@every_case
def test_each_path_leaves_its_own_node_in_the_graph(case: Case) -> None:
    """The registered operator is the default; the other path is a function of autograd."""
    x = torch.zeros(2, requires_grad=True)
    dispatcher = getattr(surrogate, case.name)
    registered = type(_call(case, "custom_op")(x).grad_fn).__name__
    legacy = type(_call(case, "legacy_autograd")(x).grad_fn).__name__

    assert registered != legacy
    assert type(dispatcher(x).grad_fn).__name__ == registered
    assert type(dispatcher(x, path="custom_op").grad_fn).__name__ == registered
    assert type(dispatcher(x, path="legacy_autograd").grad_fn).__name__ == legacy


@every_case
def test_the_operator_describes_its_result_without_data(case: Case) -> None:
    """The compiler learns the shape and the precision of the spikes from an empty tensor."""
    for dtype, result in ((torch.float64, torch.float64), (torch.int64, torch.float32)):
        spikes = _call(case, "custom_op")(torch.zeros(3, 5, dtype=dtype, device="meta"))
        assert (spikes.device.type, tuple(spikes.shape), spikes.dtype) == ("meta", (3, 5), result)


# The compile check of PyTorch 2.16 reads .grad of its own copy, which warns, and hides the message.
@pytest.mark.filterwarnings("ignore:The .grad attribute of a Tensor that is not a leaf:UserWarning")
@every_case
def test_the_operator_is_registered_as_pytorch_demands(case: Case) -> None:
    """The checks of PyTorch for schema, gradient, fake tensors and compilation pass."""
    operator = getattr(torch.ops.sc_neurocore, case.name).default
    x = torch.tensor([-0.5, 0.0, 0.25], requires_grad=True)
    checks = torch.library.opcheck(operator, (x, case.default) if case.parameter else (x,))
    assert checks
    assert set(checks.values()) == {"SUCCESS"}


@pytest.mark.parametrize("value", [0.0, -1.0, math.inf, math.nan])
@every_path
@pytest.mark.parametrize("case", [c for c in CASES if c.parameter], ids=lambda case: case.name)
def test_a_parameter_that_gives_no_gradient_is_refused(case: Case, path: str, value: float) -> None:
    """A width of zero gave NaN and a negative slope a pole, without a word."""
    with pytest.raises(ValueError, match=f"{case.parameter} must be positive and finite, got"):
        _call(case, path)(torch.zeros(2), value)


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@every_case
def test_a_compiled_cell_learns_as_before(case: Case, backend: str) -> None:
    """A cell captured by the compiler gives the same spikes and gradients, without a warning."""
    cell = LIFCell(beta=0.9, threshold=1.0, surrogate_fn=_call(case, "custom_op"))
    current = torch.tensor([0.2, 0.9, 1.2], requires_grad=True)
    voltage = torch.tensor([0.1, 0.4, 0.0], requires_grad=True)

    def _step(module: Callable[..., Any]) -> list[torch.Tensor]:
        spike, after = module(current, voltage)
        total = 2.0 * spike.sum() + after.sum()
        return [spike.detach(), after.detach(), *torch.autograd.grad(total, (current, voltage))]

    torch.compiler.reset()
    expected = _step(cell)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.simplefilter("error", FutureWarning)
        compiled = _step(torch.compile(cell, backend=backend, fullgraph=True))

    for got, wanted in zip(compiled, expected, strict=True):
        assert torch.allclose(got, wanted, rtol=0.0, atol=1e-6)
