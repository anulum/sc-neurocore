# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ELIGENT reward sensitivity, parity and state witnesses

"""Witnesses for ELIGENT reward response, ceiling exhaustion and Torch parity."""

from __future__ import annotations

import math

import torch

from sc_neurocore._native.learning_torch import TorchRuleLayer
from sc_neurocore._native.learning_torch_autograd import _BiologicalAutogradFactory
from sc_neurocore._native.learning_validation import RULE_ELIGENT, RULE_REWARD_STDP


def test_torch_eligent_preserves_weight_without_reward() -> None:
    """Zero reward leaves ELIGENT weights unchanged instead of snapping to one."""
    layer = TorchRuleLayer(4, rule_type=RULE_ELIGENT, weight=0.5, param_a=0.1, param_b=0.95)
    pre = torch.tensor([1.0, 0.0, 1.0, 0.0])
    post = torch.tensor([0.0, 1.0, 1.0, 0.0])
    zeros = torch.zeros(4)
    weights = layer.forward(pre, post, zeros, dt=1.0)
    assert torch.allclose(weights, torch.full((4,), 0.5), atol=1e-6)
    assert torch.allclose(layer.act_avg, torch.full((4,), 0.5), atol=1e-6)


def test_torch_eligent_tracks_reward_sign_magnitude_and_ceiling_recovery() -> None:
    """Positive rewards strengthen, negative rewards depress, and ceiling never locks at one."""
    layer = TorchRuleLayer(4, rule_type=RULE_ELIGENT, weight=0.5, param_a=0.1, param_b=1.0)
    pre = torch.tensor([1.0, 1.0, 1.0, 0.0])
    post = torch.zeros(4)
    rewards = torch.tensor([0.5, 0.1, -0.5, 0.5])
    weights = layer.forward(pre, post, rewards, dt=1.0)
    decay = math.exp(-1.0)
    expected = torch.tensor(
        [0.5 + decay * 0.5, 0.5 + decay * 0.1, 0.5 - decay * 0.5, 0.5],
        dtype=torch.float32,
    )
    assert torch.allclose(weights, expected, atol=1e-5)
    assert weights[0] > weights[1] > 0.5 > weights[2]

    # Push synapse 0 above the ceiling 1.0, then confirm negative reward pulls it back down.
    layer.forward(torch.ones(4), post, torch.tensor([3.0, 0.0, 0.0, 0.0]), dt=1.0)
    assert abs(float(layer.weights[0].item()) - 1.0) < 1e-6
    assert abs(float(layer.act_avg[0].item()) - 1.0) < 1e-6

    layer.forward(torch.ones(4), post, torch.tensor([-0.5, 0.0, 0.0, 0.0]), dt=1.0)
    assert float(layer.weights[0].item()) < 0.95


def test_torch_eligent_scales_shared_fan_in_when_sum_exceeds_unit_ceiling() -> None:
    """When tracked sum_weights exceeds one, weight scales down proportionally."""
    params = torch.tensor([0.1, 0.001, 20.0, 20.0, 1.0])
    result = _BiologicalAutogradFactory.forward(
        None,
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 0.0]),
        torch.tensor([0.5, 0.0]),
        torch.tensor([0.6, 0.4]),
        torch.zeros(2),
        torch.zeros(2),
        torch.zeros(2),
        torch.ones(2),
        torch.tensor([1.0, 1.0]),
        params,
        RULE_ELIGENT,
        1.0,
    )
    next_weights, _, _, next_elig, _, next_avg = result
    delta0 = math.exp(-1.0) * 0.5
    assert abs(float(next_elig[0].item()) - math.exp(-1.0)) < 1e-6
    assert abs(float(next_weights[0].item()) - (0.6 + delta0) / (1.0 + delta0)) < 1e-5
    assert abs(float(next_avg[0].item()) - 1.0) < 1e-6
    assert abs(float(next_weights[1].item()) - 0.4) < 1e-6


def test_torch_reward_stdp_and_eligent_clamp_extreme_eligibility_traces() -> None:
    """Long bursts bound eligibility traces to [-100, 100] matching CPU and WGPU."""
    eligent = TorchRuleLayer(2, rule_type=RULE_ELIGENT, weight=0.5, param_a=0.1, param_b=10000.0)
    for _ in range(150):
        eligent.forward(torch.ones(2), torch.zeros(2), torch.zeros(2), dt=0.001)
    assert float(eligent.eligibility.max().item()) <= 100.0 + 1e-6

    rstdp = TorchRuleLayer(2, rule_type=RULE_REWARD_STDP, weight=0.5, param_a=10.0, param_b=10000.0)
    for _ in range(150):
        rstdp.forward(torch.ones(2), torch.ones(2), torch.zeros(2), dt=0.001)
    assert float(rstdp.eligibility.abs().max().item()) <= 100.0 + 1e-6
