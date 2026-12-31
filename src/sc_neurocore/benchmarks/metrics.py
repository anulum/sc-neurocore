# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — NeuroBench-compatible metrics

"""Accuracy and the complexity of a network, counted as NeuroBench counts them.

Activation sparsity is the share of neurons that stayed silent, over all neurons, time steps and
samples. Synaptic operations are the weights that were not zero and met an input that was not zero,
per sample. Both need more than a total number of spikes; without it they are left out.

Reference: NeuroBench (Nature Communications 2025)
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class BenchmarkResult:
    """NeuroBench-compatible benchmark result.

    Attributes
    ----------
    task : str
        Name of the task.
    model : str
        Name of the model.
    accuracy : float
        Share of right predictions, 0 to 1.
    total_parameters : int
        Number of weights that were given.
    synaptic_operations : float | None
        Synaptic operations per sample; None when they are not known.
    activation_sparsity : float | None
        Share of silent neurons, 0 to 1; None when it is not known.
    total_spikes : int
        Spikes of all samples together.
    timesteps : int
        Time steps of one sample.
    latency_ms : float
        Measured latency in milliseconds, 0 when nothing was measured.
    energy_nj : float, default=0.0
        Measured energy in nanojoules, 0 when nothing was measured.
    extra : dict[str, Any], default=field(default_factory=dict)
        Further groups of the report; one with the name of a standard group replaces it.
    """

    task: str
    model: str
    accuracy: float
    total_parameters: int
    synaptic_operations: float | None
    activation_sparsity: float | None
    total_spikes: int
    timesteps: int
    latency_ms: float
    energy_nj: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_neurobench_json(self) -> str:
        """Return the result as NeuroBench-compatible JSON, without the values that are not known."""
        measured = {
            name: value
            for name, value in (
                ("synaptic_operations", self.synaptic_operations),
                ("activation_sparsity", self.activation_sparsity),
            )
            if value is not None
        }
        metrics: dict[str, Any] = {
            "correctness": {
                "accuracy": self.accuracy,
            },
            "complexity": {
                "total_parameters": self.total_parameters,
                **measured,
                "total_spikes": self.total_spikes,
                "timesteps": self.timesteps,
            },
            "system": {
                "latency_ms": self.latency_ms,
                "energy_nj": self.energy_nj,
            },
        }
        result = {
            "task": self.task,
            "model": self.model,
            "metrics": metrics | self.extra,
            "framework": "sc-neurocore",
        }
        return json.dumps(result, indent=2, allow_nan=False)

    def summary(self) -> str:
        """Return the metrics as text, one in a line, without the values that are not known."""
        lines = [
            f"NeuroBench Result: {self.task} / {self.model}",
            f"  Accuracy:          {self.accuracy:.4f}",
            f"  Parameters:        {self.total_parameters:,}",
        ]
        if self.synaptic_operations is not None:
            lines.append(f"  Synaptic ops:      {self.synaptic_operations:,.1f} per sample")
        if self.activation_sparsity is not None:
            lines.append(f"  Sparsity:          {self.activation_sparsity:.2%}")
        lines += [
            f"  Total spikes:      {self.total_spikes:,}",
            f"  Timesteps:         {self.timesteps}",
            f"  Latency:           {self.latency_ms:.2f} ms",
        ]
        if self.energy_nj > 0:
            lines.append(f"  Energy:            {self.energy_nj:.2f} nJ")
        return "\n".join(lines)


def _activation_sparsity(spikes: int, neurons: int, timesteps: int, samples: int) -> float:
    """Return the share of silent activations; more spikes than activations are refused."""
    if neurons < 1 or timesteps < 1:
        raise ValueError(
            f"{neurons} neurons in {timesteps} time steps have no activity; give at least one of each"
        )
    activations = neurons * timesteps * samples
    if not 0 <= spikes <= activations:
        raise ValueError(
            f"{spikes} spikes do not fit {neurons} neurons in {timesteps} time steps of {samples} "
            "samples: a neuron fires at most once in a step"
        )
    return 1.0 - spikes / activations


def _operations_per_sample(
    connections: Sequence[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]], samples: int
) -> float:
    """Return the weights other than zero that met an input other than zero, per sample."""
    operations = 0.0
    for index, (weights, arrivals) in enumerate(connections):
        matrix, counts = np.asarray(weights), np.asarray(arrivals)
        if matrix.ndim != 2 or counts.shape != matrix.shape[1:]:
            raise ValueError(
                f"connection {index} has weights of the shape {matrix.shape} and arrivals of the "
                f"shape {counts.shape}; give a matrix (outputs, inputs) and one count per input"
            )
        if not np.all(np.isfinite(counts)) or np.any(counts < 0):
            raise ValueError(f"the arrivals of connection {index} have to be counts of 0 or more")
        operations += float(np.count_nonzero(matrix, axis=0) @ counts)
    return operations / samples


def compute_metrics(
    predictions: np.ndarray[Any, Any],
    targets: np.ndarray[Any, Any],
    spike_counts: np.ndarray[Any, Any] | None = None,
    weights: list[np.ndarray[Any, Any]] | None = None,
    timesteps: int = 1,
    latency_ms: float = 0.0,
    task: str = "classification",
    model: str = "sc_neurocore",
    *,
    neurons: int | None = None,
    connections: Sequence[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] | None = None,
) -> BenchmarkResult:
    """Compute NeuroBench-compatible metrics from model outputs.

    Parameters
    ----------
    predictions : np.ndarray[Any, Any]
        Model predictions (class indices for classification).
    targets : np.ndarray[Any, Any]
        Ground truth labels, in the shape of the predictions.
    spike_counts : np.ndarray[Any, Any] | None, default=None
        Total number of spikes of each sample.
    weights : list[np.ndarray[Any, Any]] | None, default=None
        Weight matrices for parameter counting.
    timesteps : int, default=1
        Number of simulation timesteps.
    latency_ms : float, default=0.0
        Inference latency in milliseconds.
    task : str, default="classification"
        Task name for the report.
    model : str, default="sc_neurocore"
        Model name for the report.
    neurons : int | None, default=None
        Number of neurons whose spikes `spike_counts` counts. The activation sparsity needs it.
    connections : Sequence[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] | None, default=None
        Every weight matrix of the network, in the shape (outputs, inputs), with the number of
        times each of its inputs was not zero, over all time steps and samples. The synaptic
        operations need it. NeuroBench lists those of spikes and those of graded inputs apart;
        the result holds their sum.

    Returns
    -------
    BenchmarkResult
        The metrics of these outputs. Activation sparsity and synaptic operations are None when
        what they need is not given.

    Raises
    ------
    ValueError
        Predictions and targets differ in their shape, or there are none; `neurons` comes without
        `spike_counts` or cannot have fired that often; a connection and its arrivals do not fit.
    """
    predictions, targets = np.asarray(predictions), np.asarray(targets)
    if predictions.shape != targets.shape:
        raise ValueError(
            f"predictions of the shape {predictions.shape} cannot be compared with targets of the "
            f"shape {targets.shape}; give one target per prediction"
        )
    if predictions.size == 0:
        raise ValueError("no predictions are given, so there is no accuracy")
    accuracy = float(np.mean(predictions == targets))

    total_params = sum(w.size for w in weights) if weights else 0

    total_spikes = int(np.sum(spike_counts)) if spike_counts is not None else 0
    sparsity = None
    if neurons is not None:
        if spike_counts is None:
            raise ValueError("neurons is given without the spike_counts of these neurons")
        sparsity = _activation_sparsity(total_spikes, neurons, timesteps, len(predictions))
    operations = None
    if connections is not None:
        operations = _operations_per_sample(connections, len(predictions))

    return BenchmarkResult(
        task=task,
        model=model,
        accuracy=accuracy,
        total_parameters=total_params,
        synaptic_operations=operations,
        activation_sparsity=sparsity,
        total_spikes=total_spikes,
        timesteps=timesteps,
        latency_ms=latency_ms,
    )
