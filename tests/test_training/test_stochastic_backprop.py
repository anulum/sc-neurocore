# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for stochastic-computing backpropagation objective

"""Tests for stochastic-computing backpropagation objective helpers."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("torch")

import torch

import sc_neurocore.training as training
from sc_neurocore.training.sc_estimators import DifferentiableSCConfig, relaxed_sc_multiply
from sc_neurocore.training.stochastic_backprop import (
    SCBackpropDesignSpace,
    SCBackpropJointReport,
    SCObjectiveBreakdown,
    SCResourceProxy,
    SCTrainingObjectiveConfig,
    relaxed_sc_linear,
    stochastic_backprop_joint_objective,
    stochastic_training_objective,
)

WEIGHTS = [
    "length_cost_weight",
    "correlation_cost_weight",
    "variance_cost_weight",
    "resource_cost_weight",
    "encoding_cost_weight",
]


def _sc_config(**overrides: Any) -> DifferentiableSCConfig:
    """Return a bipolar Sobol configuration with some fields replaced."""
    values: dict[str, Any] = {
        "bitstream_length": 128,
        "encoding": "bipolar",
        "generator": "sobol",
        "estimator": "pathwise_relaxation",
        "input_seed": 3,
        "weight_seed": 11,
        "correlation": 0.0,
    }
    return DifferentiableSCConfig(**{**values, **overrides})


def _joint(**overrides: Any) -> SCBackpropJointReport:
    """Evaluate the joint objective of a layer with two inputs and one output."""
    values: dict[str, Any] = {
        "inputs": torch.tensor([[0.2, 0.4], [0.8, 0.1]]),
        "targets": torch.tensor([[0.3], [0.6]]),
        "weight": torch.tensor([[0.25, -0.35]]),
        "bias": None,
        "length_logits": torch.tensor([0.6, -0.2, 0.1]),
        "encoding_logits": torch.tensor([0.8]),
        "correlation_logit": torch.tensor(0.2),
        "base_config": _sc_config(),
    }
    values.update(overrides)
    return stochastic_backprop_joint_objective(**values)


def test_stochastic_objective_combines_weighted_costs_and_backpropagates() -> None:
    """Every component has its weight, and the total is their sum."""
    model_loss = torch.tensor(0.5, requires_grad=True)
    observed_correlation = torch.tensor([0.4, -0.3], requires_grad=True)
    streams = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]])

    breakdown = stochastic_training_objective(
        task_loss=model_loss,
        sc_config=_sc_config(),
        streams=streams,
        observed_correlation=observed_correlation,
        resource_proxy=SCResourceProxy(lut=100.0, power_mw=10.0, latency_cycles=4.0),
        objective_config=SCTrainingObjectiveConfig(
            length_cost_weight=2.0,
            correlation_cost_weight=0.5,
            variance_cost_weight=0.25,
            resource_cost_weight=0.1,
            encoding_cost_weight=5.0,
            correlation_threshold=0.1,
        ),
    )

    assert breakdown.length_cost.item() == pytest.approx(2.0 / 128.0)
    assert breakdown.correlation_cost.item() > 0.0
    assert breakdown.variance_cost.item() == pytest.approx(0.25 * 0.25 / 128.0)
    assert breakdown.resource_cost.item() == pytest.approx(0.1 * (1e-3 + 1e-3 + 4e-6))
    assert breakdown.encoding_cost.item() == 0.0
    parts = (
        breakdown.task_loss,
        breakdown.length_cost,
        breakdown.correlation_cost,
        breakdown.variance_cost,
        breakdown.resource_cost,
    )
    assert breakdown.total.item() == pytest.approx(sum(part.item() for part in parts))
    assert breakdown.total.item() > model_loss.item()

    slope_loss, slope_correlation = torch.autograd.grad(
        breakdown.total, (model_loss, observed_correlation)
    )
    assert slope_loss.item() == pytest.approx(1.0)
    assert slope_correlation[0] > 0.0 > slope_correlation[1]


def test_an_objective_without_weights_is_the_task_loss() -> None:
    """Nothing is added unless a weight asks for it."""
    breakdown = stochastic_training_objective(torch.tensor(0.5), sc_config=_sc_config())

    assert breakdown.total.item() == 0.5
    assert breakdown.length_cost.item() == breakdown.correlation_cost.item() == 0.0
    assert breakdown.variance_cost.item() == breakdown.resource_cost.item() == 0.0


def test_relaxed_sc_linear_matches_linear_for_independent_bipolar_path() -> None:
    """Without correlation the layer is an ordinary linear layer."""
    inputs = torch.tensor([[0.25, -0.5], [0.75, 0.5]])
    weights = torch.tensor([[0.4, -0.2], [-0.3, 0.6]])
    bias = torch.tensor([0.1, -0.2])

    out = relaxed_sc_linear(inputs, weights, bias, _sc_config())

    assert torch.allclose(out, inputs @ weights.T + bias)


@pytest.mark.parametrize("encoding", ["unipolar", "bipolar"])
def test_relaxed_sc_linear_sums_the_correlated_products(encoding: str) -> None:
    """With a correlation each output is the sum of the products of its row."""
    config = _sc_config(encoding=encoding, correlation=0.8)
    inputs, weights = torch.tensor([0.9, 0.2, 0.6]), torch.tensor([[0.3, 0.5, 0.1]])

    out = relaxed_sc_linear(inputs, weights, None, config)

    products = relaxed_sc_multiply(inputs, weights[0], config).value
    assert out.shape == (1,)
    assert out.item() == pytest.approx(products.sum().item())


def test_relaxed_sc_linear_backpropagates_through_weights() -> None:
    """The gradient of the weights is that of the linear layer."""
    inputs = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    weights = torch.tensor([[0.1, -0.2]], requires_grad=True)
    target = torch.tensor([[0.8], [-0.8]])

    prediction = relaxed_sc_linear(inputs, weights, None, _sc_config())
    (slope,) = torch.autograd.grad(torch.nn.functional.mse_loss(prediction, target), weights)
    (plain,) = torch.autograd.grad(
        torch.nn.functional.mse_loss(inputs @ weights.T, target), weights
    )

    assert slope.abs().sum().item() > 0.0
    assert torch.allclose(slope, plain)


@pytest.mark.parametrize(
    ("inputs", "weight", "bias", "match"),
    [
        (torch.tensor(0.5), torch.zeros(1, 1), None, "at least one dimension"),
        (torch.zeros(2), torch.zeros(2), None, "weight must be a 2D tensor"),
        (torch.zeros(3), torch.zeros(1, 2), None, "must match weight in_features"),
        (torch.zeros(2), torch.zeros(1, 2), torch.zeros(2), "bias must be shaped"),
        (torch.tensor([1.5, 0.0]), torch.zeros(1, 2), None, "domain"),
    ],
)
def test_relaxed_sc_linear_rejects_shapes_and_values_that_do_not_fit(
    inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, match: str
) -> None:
    """The layer names what does not fit."""
    with pytest.raises(ValueError, match=match):
        relaxed_sc_linear(inputs, weight, bias, _sc_config())


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
@pytest.mark.parametrize("field", WEIGHTS)
def test_objective_config_rejects_weights_that_spoil_the_loss(field: str, value: float) -> None:
    """A weight is a finite number from zero up."""
    with pytest.raises(ValueError, match=f"{field} must be nonnegative and finite"):
        SCTrainingObjectiveConfig(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [("correlation_threshold", -0.1), ("correlation_threshold", 1.1), ("correlation_target", 1.1)],
)
def test_objective_config_rejects_correlations_out_of_range(field: str, value: float) -> None:
    """The threshold is a magnitude and the target a correlation."""
    with pytest.raises(ValueError, match=f"{field} must be in the closed interval"):
        SCTrainingObjectiveConfig(**{field: value})


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
@pytest.mark.parametrize("field", ["lut", "power_mw", "latency_cycles"])
def test_resource_proxy_rejects_components_that_are_no_cost(field: str, value: float) -> None:
    """A proxy value is a finite number from zero up."""
    with pytest.raises(ValueError, match=f"{field} must be nonnegative and finite"):
        SCResourceProxy(**{field: value})


def test_resource_proxy_scales_its_components() -> None:
    """Each component counts one at the scale of its unit."""
    assert SCResourceProxy(lut=100_000.0).normalized_cost() == 1.0
    assert SCResourceProxy(power_mw=10_000.0).normalized_cost() == 1.0
    assert SCResourceProxy(latency_cycles=1_000_000.0).normalized_cost() == 1.0


@pytest.mark.parametrize(
    ("task_loss", "match"),
    [(torch.ones(2), "scalar"), (torch.tensor(float("nan")), "finite")],
)
def test_stochastic_objective_rejects_a_loss_it_cannot_add_to(
    task_loss: torch.Tensor, match: str
) -> None:
    """The task loss is one finite number."""
    with pytest.raises(ValueError, match=f"task_loss must be .*{match}"):
        stochastic_training_objective(task_loss, sc_config=_sc_config())


def test_joint_objective_backpropagates_through_model_and_sc_design_variables() -> None:
    """One backward pass reaches the weights and every design variable."""
    trained = {
        "weight": torch.tensor([[0.25, -0.35]], requires_grad=True),
        "bias": torch.tensor([0.05], requires_grad=True),
        "length_logits": torch.tensor([0.6, -0.2, 0.1], requires_grad=True),
        "encoding_logits": torch.tensor([0.8, -0.3], requires_grad=True),
        "correlation_logit": torch.tensor(0.2, requires_grad=True),
    }
    design_space = SCBackpropDesignSpace(
        bitstream_lengths=(64, 128, 256),
        encodings=("bipolar", "unipolar"),
        min_correlation=-0.25,
        max_correlation=0.25,
    )

    report = _joint(
        inputs=torch.tensor([[0.2, -0.4], [0.8, 0.1]]),
        design_space=design_space,
        objective_config=SCTrainingObjectiveConfig(
            length_cost_weight=1.5, encoding_cost_weight=0.3
        ),
        **trained,
    )

    assert isinstance(report, SCBackpropJointReport)
    assert report.prediction.shape == (2, 1)
    assert (report.selected_bitstream_length, report.selected_encoding) == (64, "bipolar")
    assert report.selected_sc_config.bitstream_length == report.selected_bitstream_length
    assert report.selected_sc_config.encoding == report.selected_encoding
    assert 64.0 < report.expected_bitstream_length.item() < 256.0
    assert torch.isfinite(report.breakdown.total)

    slopes = torch.autograd.grad(report.breakdown.total, list(trained.values()))

    for name, slope in zip(trained, slopes, strict=True):
        assert slope.abs().sum().item() > 0.0, name


def test_a_trained_correlation_of_zero_still_receives_its_gradient() -> None:
    """Independent streams are a point the training passes through, not one where it stops."""
    logit = torch.tensor(0.0, requires_grad=True)
    fields = {"inputs": torch.tensor([[0.2, 0.4]]), "targets": torch.tensor([[0.9]])}

    report = _joint(correlation_logit=logit, **fields)
    (slope,) = torch.autograd.grad(report.breakdown.total, logit)

    step = 1e-2
    above, below = (
        _joint(correlation_logit=torch.tensor(value), **fields).breakdown.total.item()
        for value in (step, -step)
    )
    assert report.selected_correlation.item() == 0.0
    assert slope.item() == pytest.approx((above - below) / (2 * step), rel=1e-2)
    assert slope.item() != 0.0


def test_a_breakdown_without_an_encoding_cost_has_none() -> None:
    """Code that names the six earlier components keeps working."""
    one = torch.tensor(1.0)

    breakdown = SCObjectiveBreakdown(one, one, one, one, one, torch.tensor(5.0))

    assert breakdown.total.item() == 5.0
    assert breakdown.encoding_cost.item() == 0.0


def test_joint_objective_reports_the_encoding_cost_under_its_own_name() -> None:
    """The mean position of the encoding is weighted, and no variance is claimed."""
    report = _joint(
        encoding_logits=torch.tensor([0.0, 0.0]),
        design_space=SCBackpropDesignSpace(encodings=("bipolar", "unipolar")),
        resource_proxy=SCResourceProxy(lut=100_000.0),
        objective_config=SCTrainingObjectiveConfig(
            length_cost_weight=2.0,
            correlation_cost_weight=0.5,
            variance_cost_weight=9.0,
            resource_cost_weight=0.1,
            encoding_cost_weight=0.3,
        ),
    )

    breakdown = report.breakdown
    assert breakdown.encoding_cost.item() == pytest.approx(0.3 * 0.5)
    assert breakdown.variance_cost.item() == 0.0
    assert breakdown.resource_cost.item() == pytest.approx(0.1)
    assert breakdown.length_cost.item() == pytest.approx(
        2.0 / report.expected_bitstream_length.item()
    )
    parts = (
        breakdown.task_loss,
        breakdown.length_cost,
        breakdown.correlation_cost,
        breakdown.resource_cost,
        breakdown.encoding_cost,
    )
    assert breakdown.total.item() == pytest.approx(sum(part.item() for part in parts))


@pytest.mark.parametrize(("encoding", "squash"), [("bipolar", "tanh"), ("unipolar", "sigmoid")])
def test_joint_prediction_is_that_of_the_selected_design(encoding: str, squash: str) -> None:
    """The exported design and bounded weights give the prediction of the training."""
    weight, bias = torch.tensor([[1.5, -2.5]]), torch.tensor([0.05])
    inputs = torch.tensor([[0.2, 0.4], [0.8, 0.1]])

    report = _joint(
        inputs=inputs,
        weight=weight,
        bias=bias,
        correlation_logit=torch.tensor([1.3]),
        base_config=_sc_config(encoding=encoding),
    )

    bounded = getattr(torch, squash)(weight)
    expected = relaxed_sc_linear(inputs, bounded, bias, report.selected_sc_config)
    assert report.selected_encoding == encoding
    assert report.selected_sc_config.correlation == pytest.approx(
        -0.25 + 0.5 * torch.sigmoid(torch.tensor(1.3)).item()
    )
    assert torch.allclose(report.prediction, expected)


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"bitstream_lengths": ()}, "bitstream_lengths must not be empty"),
        ({"bitstream_lengths": (0, 64)}, "positive integers"),
        ({"bitstream_lengths": (64.0,)}, "positive integers"),
        ({"bitstream_lengths": (128, 64)}, "strictly increasing"),
        ({"bitstream_lengths": (64, 64)}, "strictly increasing"),
        ({"encodings": ()}, "encodings must not be empty"),
        ({"encodings": ("ternary",)}, "encodings must be selected"),
        ({"min_correlation": -1.5}, "correlation bounds"),
        ({"max_correlation": 1.5}, "correlation bounds"),
        ({"min_correlation": 0.4, "max_correlation": 0.2}, "must not exceed max_correlation"),
    ],
)
def test_joint_design_space_rejects_invalid_contracts(fields: dict[str, Any], match: str) -> None:
    """A design space without a valid choice is refused."""
    with pytest.raises(ValueError, match=match):
        SCBackpropDesignSpace(**fields)


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"inputs": torch.tensor(0.5)}, "at least one dimension"),
        ({"targets": torch.tensor(0.5)}, "at least one dimension"),
        ({"targets": torch.zeros(3, 1)}, "targets batch dimensions"),
        ({"weight": torch.zeros(2)}, "weight must be a 2D tensor"),
        ({"weight": torch.zeros(1, 3)}, "inputs last dimension"),
        ({"weight": torch.zeros(2, 2)}, "targets last dimension"),
        ({"bias": torch.zeros(2)}, "bias must be shaped"),
        ({"length_logits": torch.zeros(1, 3)}, "length_logits must be a 1D tensor"),
        ({"length_logits": torch.zeros(2)}, "length_logits size"),
        ({"encoding_logits": torch.zeros(1, 1)}, "encoding_logits must be a 1D tensor"),
        ({"encoding_logits": torch.zeros(2)}, "encoding_logits size"),
        ({"correlation_logit": torch.zeros(2)}, "correlation_logit must be scalar"),
    ],
)
def test_joint_objective_rejects_shapes_that_do_not_fit(fields: dict[str, Any], match: str) -> None:
    """Each tensor is refused by its own name."""
    with pytest.raises(ValueError, match=match):
        _joint(**fields)


def test_joint_backprop_api_is_exported_from_training_package() -> None:
    """The package offers the same objects as the module."""
    assert training.SCBackpropDesignSpace is SCBackpropDesignSpace
    assert training.SCBackpropJointReport is SCBackpropJointReport
    assert training.stochastic_backprop_joint_objective is stochastic_backprop_joint_objective
