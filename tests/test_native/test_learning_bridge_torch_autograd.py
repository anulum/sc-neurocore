# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Torch learning autograd tests

"""Rule-by-rule tests for the Torch biological transition and gradients."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from sc_neurocore._native.learning_torch import TorchRuleLayer
from sc_neurocore._native.learning_validation import (
    RULE_BCM,
    RULE_ELIGENT,
    RULE_REWARD_STDP,
    RULE_STDP,
)


@pytest.mark.parametrize("rule_type", [RULE_STDP, RULE_REWARD_STDP, RULE_BCM, RULE_ELIGENT])
def test_a_graph_does_not_change_the_transition(rule_type: int) -> None:
    """Two steps give the same finite weights and traces with a graph and without one."""
    plain, traced = (TorchRuleLayer(3, rule_type=rule_type, autograd=on) for on in (False, True))
    pre, post = torch.tensor([1.0, 0.0, 1.0]), torch.tensor([0.0, 1.0, 1.0])
    reward = torch.tensor([0.2, -0.1, 0.3])
    for spikes in ((pre, post), (post, pre)):
        weights, learned = (layer.forward(*spikes, reward, dt=1.0) for layer in (plain, traced))
        assert torch.equal(weights, learned)
        # A layer that learns through its graph leaves the new weights to the optimiser.
        traced.load_state_dict({**traced.state_dict(), "weights": weights})
    for name, state in plain.state_dict().items():
        assert bool(torch.all(torch.isfinite(state))), name
        assert torch.equal(state, traced.state_dict()[name]), name


@pytest.mark.parametrize("rule_type", [RULE_STDP, RULE_REWARD_STDP, RULE_BCM, RULE_ELIGENT])
def test_autograd_routes_rule_specific_gradients(rule_type: int) -> None:
    """Only the inputs that a rule reads receive a gradient."""
    layer = TorchRuleLayer(3, rule_type=rule_type, autograd=True)
    pre = torch.tensor([1.0, 0.0, 1.0], requires_grad=True)
    post = torch.tensor([0.0, 1.0, 1.0], requires_grad=True)
    reward = torch.tensor([0.2, -0.1, 0.3], requires_grad=True)
    result = layer.forward(pre, post, reward, dt=1.0)
    result.sum().backward()
    assert layer.weights.grad is not None
    assert pre.grad is not None
    if rule_type in (RULE_STDP, RULE_REWARD_STDP, RULE_BCM):
        assert post.grad is not None
    else:
        assert post.grad is None
    if rule_type in (RULE_REWARD_STDP, RULE_ELIGENT):
        assert reward.grad is not None
    else:
        assert reward.grad is None


def test_autograd_path_quantises_detached_trace_state() -> None:
    """The traces are kept in few bits and outside the graph."""
    layer = TorchRuleLayer(
        3,
        rule_type=RULE_REWARD_STDP,
        autograd=True,
        trace_bits=3,
        eligibility_bits=3,
    )
    result = layer.forward(
        torch.tensor([1.0, 0.0, 1.0], requires_grad=True),
        torch.tensor([0.0, 1.0, 1.0], requires_grad=True),
        torch.ones(3, requires_grad=True),
    )
    assert result.grad_fn is not None
    assert layer.pre_trace.grad_fn is None
    assert layer.eligibility.grad_fn is None


def test_bcm_transition_tracks_activity_and_positive_threshold() -> None:
    """The sliding threshold follows the activity and stays positive."""
    layer = TorchRuleLayer(3, rule_type=RULE_BCM, autograd=False, param_b=1.0)
    before = layer.theta_m.clone()
    layer.forward(torch.ones(3), torch.ones(3), torch.zeros(3), dt=0.5)
    assert torch.all(layer.theta_m >= 0.01)
    assert not torch.equal(layer.theta_m, before)


def test_eligent_punished_from_a_zero_average_stays_finite() -> None:
    """A strong punishment takes the weights to zero and not below."""
    layer = TorchRuleLayer(3, rule_type=RULE_ELIGENT, param_a=0.1, param_b=1.0)
    layer.load_state_dict({**layer.state_dict(), "act_avg": torch.zeros(3)})
    weights = layer.forward(torch.ones(3), torch.zeros(3), torch.full((3,), -100.0))
    assert torch.equal(weights, torch.zeros(3))
    assert bool(torch.all(torch.isfinite(layer.act_avg)))


def test_a_rule_that_nothing_knows_leaves_the_weights_and_passes_their_gradient_on() -> None:
    """A layer whose rule was set to another number learns nothing and still has a gradient."""
    layer = TorchRuleLayer(3, autograd=True)
    layer.rule_type = 99
    pre = torch.tensor([1.0, 0.0, 1.0], requires_grad=True)
    result = layer.forward(pre, torch.ones(3), torch.zeros(3))
    assert torch.equal(result, layer.weights)
    result.sum().backward()
    assert layer.weights.grad is not None and torch.equal(layer.weights.grad, torch.ones(3))
    assert pre.grad is None
