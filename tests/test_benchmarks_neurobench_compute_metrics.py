# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestComputeMetrics from former test_benchmarks_neurobench.py

"""Focused suite: TestComputeMetrics from former test_benchmarks_neurobench.py."""

from __future__ import annotations

import json

import numpy as np
from numpy.typing import NDArray
import pytest
from sc_neurocore.benchmarks import (
    compute_metrics,
)


class TestComputeMetrics:
    """Computing NeuroBench metrics."""

    def test_perfect_accuracy(self) -> None:
        """Matching predictions give an accuracy of 1."""
        preds = np.array([0, 1, 2, 3])
        targets = np.array([0, 1, 2, 3])
        r = compute_metrics(preds, targets)
        assert r.accuracy == 1.0

    def test_zero_accuracy(self) -> None:
        """Wrong predictions give an accuracy of 0."""
        preds = np.array([1, 2, 3, 0])
        targets = np.array([0, 1, 2, 3])
        r = compute_metrics(preds, targets)
        assert r.accuracy == 0.0

    @pytest.mark.parametrize(
        ("predictions", "targets"), [((3, 1), (3,)), ((3,), (1, 3)), ((3,), (1,)), ((4,), (3,))]
    )
    def test_other_shapes_are_refused(
        self, predictions: tuple[int, ...], targets: tuple[int, ...]
    ) -> None:
        """A column beside a row would be compared as a table: right answers got 1/3."""
        with pytest.raises(ValueError, match="give one target per prediction") as refused:
            compute_metrics(np.zeros(predictions), np.zeros(targets))
        assert str(predictions) in str(refused.value)
        assert str(targets) in str(refused.value)

    def test_no_predictions_are_refused(self) -> None:
        """The mean of nothing is no accuracy."""
        with pytest.raises(ValueError, match="no predictions are given"):
            compute_metrics(np.array([]), np.array([]))

    def test_a_table_of_predictions(self) -> None:
        """Predictions per sample and step are compared one by one."""
        r = compute_metrics(np.array([[0, 1], [2, 3]]), np.array([[0, 1], [2, 0]]))
        assert r.accuracy == 0.75

    def test_a_total_of_spikes_alone_gives_no_sparsity(self) -> None:
        """Without the number of neurons and their connections both values stay unknown.

        They used to divide the spikes by the parameters and to multiply them with parameters per
        time step, which is neither quantity.
        """
        r = compute_metrics(
            np.array([0, 1, 0, 1]),
            np.array([0, 1, 0, 1]),
            spike_counts=np.array([10, 20, 15, 25]),
            weights=[np.ones((10, 10))],
            timesteps=8,
        )
        assert (r.total_spikes, r.total_parameters) == (70, 100)
        assert r.activation_sparsity is None
        assert r.synaptic_operations is None
        report = json.loads(r.to_neurobench_json())["metrics"]["complexity"]
        assert report == {"total_parameters": 100, "total_spikes": 70, "timesteps": 8}
        assert "Sparsity" not in r.summary()
        assert "Synaptic" not in r.summary()

    def test_sparsity_and_operations_count_every_step_of_a_network(self) -> None:
        """Both values equal the count over each layer, time step and sample of a network."""
        rng = np.random.default_rng(3)
        steps, samples = 7, 5
        inputs = rng.random((steps, samples, 6)) < 0.3
        hidden = rng.random((steps, samples, 4)) < 0.2
        output = rng.random((steps, samples, 3)) < 0.4
        first = rng.standard_normal((4, 6)) * (rng.random((4, 6)) < 0.7)
        second = rng.standard_normal((3, 4)) * (rng.random((3, 4)) < 0.7)
        silent = [
            not fired
            for layer in (hidden, output)
            for step in layer.tolist()
            for sample in step
            for fired in sample
        ]
        operations = sum(
            1
            for layer, weights in ((inputs, first), (hidden, second))
            for step in layer.tolist()
            for sample in step
            for source, fired in enumerate(sample)
            for weight in weights[:, source].tolist()
            if fired and weight != 0.0
        )
        assert 0 < operations < steps * samples * (first.size + second.size)

        r = compute_metrics(
            np.zeros(samples),
            np.zeros(samples),
            spike_counts=hidden.sum(axis=(0, 2)) + output.sum(axis=(0, 2)),
            weights=[first, second],
            timesteps=steps,
            neurons=7,
            connections=[(first, inputs.sum(axis=(0, 1))), (second, hidden.sum(axis=(0, 1)))],
        )
        assert r.activation_sparsity == pytest.approx(sum(silent) / len(silent))
        assert r.synaptic_operations == pytest.approx(operations / samples)
        report = json.loads(r.to_neurobench_json())["metrics"]["complexity"]
        assert report["activation_sparsity"] == r.activation_sparsity
        assert report["synaptic_operations"] == r.synaptic_operations
        assert f"{r.activation_sparsity:.2%}" in r.summary()
        assert f"{r.synaptic_operations:,.1f} per sample" in r.summary()

    @pytest.mark.parametrize(("spikes", "sparsity"), [(0, 1.0), (24, 0.0)])
    def test_silent_and_always_active_neurons(self, spikes: int, sparsity: float) -> None:
        """No spike is full sparsity, a spike of each neuron in each step is none."""
        r = compute_metrics(
            np.zeros(2),
            np.zeros(2),
            spike_counts=np.array([spikes // 2, spikes // 2]),
            timesteps=4,
            neurons=3,
        )
        assert r.activation_sparsity == sparsity

    @pytest.mark.parametrize(
        ("spike_counts", "neurons", "timesteps", "message"),
        [
            (None, 3, 4, "without the spike_counts"),
            ([25], 6, 4, "25 spikes do not fit 6 neurons in 4 time steps of 1 samples"),
            ([-1], 6, 4, "-1 spikes do not fit"),
            ([0], 0, 4, "0 neurons in 4 time steps"),
            ([0], 6, 0, "6 neurons in 0 time steps"),
        ],
    )
    def test_spikes_that_the_neurons_cannot_have_fired_are_refused(
        self, spike_counts: list[int] | None, neurons: int, timesteps: int, message: str
    ) -> None:
        """A sparsity outside 0 to 1 is a wrong input, not a value to cut off."""
        counts = None if spike_counts is None else np.array(spike_counts)
        with pytest.raises(ValueError, match=message):
            compute_metrics(
                np.zeros(1), np.zeros(1), spike_counts=counts, neurons=neurons, timesteps=timesteps
            )

    @pytest.mark.parametrize(
        ("weights", "arrivals", "message"),
        [
            (np.ones((4, 6)), np.ones(4), "one count per input"),
            (np.ones((4, 6)), np.ones((6, 1)), "one count per input"),
            (np.ones(6), np.ones(6), "one count per input"),
            (np.ones((4, 2)), np.array([1.0, -1.0]), "counts of 0 or more"),
            (np.ones((4, 2)), np.array([1.0, np.nan]), "counts of 0 or more"),
        ],
    )
    def test_a_connection_that_does_not_fit_is_refused(
        self, weights: NDArray[np.float64], arrivals: NDArray[np.float64], message: str
    ) -> None:
        """The refusal names the connection; a transposed matrix would give other operations."""
        good = (np.ones((2, 2)), np.ones(2))
        with pytest.raises(ValueError, match=message) as refused:
            compute_metrics(np.zeros(1), np.zeros(1), connections=[good, (weights, arrivals)])
        assert "connection 1" in str(refused.value)

    def test_no_weights(self) -> None:
        """No weights give no parameters, no connections no operations."""
        r = compute_metrics(np.array([0]), np.array([0]), connections=[])
        assert r.total_parameters == 0
        assert r.synaptic_operations == 0

    def test_custom_task_model(self) -> None:
        """The task and model names are kept."""
        r = compute_metrics(
            np.array([0]),
            np.array([0]),
            task="keyword_spotting",
            model="my_snn",
        )
        assert r.task == "keyword_spotting"
        assert r.model == "my_snn"

    def test_no_spike_counts(self) -> None:
        """No spike counts give zero spikes and no sparsity."""
        r = compute_metrics(np.array([0, 1]), np.array([0, 1]))
        assert r.total_spikes == 0
        assert r.activation_sparsity is None
