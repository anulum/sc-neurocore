# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike-level training profiler with pathology detection

"""Watch the spikes, voltages and gradients of a training and name what looks wrong.

The profiler finds neurons that hardly fire or always fire, silent layers, voltages that do not
move, and gradients that explode or vanish. Its suggestions are rules of thumb, not a diagnosis.

Usage:
    profiler = SpikeProfiler()
    profiler.record_step(layer="hidden", spikes=spikes, voltages=voltages)
    report = profiler.report()
    print(report.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class Severity(Enum):
    """How much a finding matters."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class Pathology:
    """One thing that looks wrong.

    Attributes
    ----------
    severity : Severity
        How much it matters.
    category : str
        Name of the kind, such as ``dead_neurons``.
    layer : str
        Name of the layer, or of the first and the last layer.
    message : str
        What was measured.
    suggestion : str
        What often helps.
    metric_value : float, default=0.0
        The number that led to the finding.
    """

    severity: Severity
    category: str
    layer: str
    message: str
    suggestion: str
    metric_value: float = 0.0


@dataclass
class LayerStats:
    """What was recorded of one layer.

    Attributes
    ----------
    name : str
        Name of the layer.
    n_neurons : int, default=0
        Number of neurons.
    n_steps : int, default=0
        Number of recorded steps.
    total_spikes : int, default=0
        Spikes of all neurons, steps and samples.
    per_neuron_spikes : np.ndarray[Any, Any] | None, default=None
        Spikes of each neuron over all steps and samples.
    firing_rates : np.ndarray[Any, Any] | None, default=None
        Share of the steps in which each neuron fired, averaged over the samples.
    voltage_mean : float, default=0.0
        Mean of all recorded voltages.
    voltage_std : float, default=0.0
        Standard deviation of all recorded voltages.
    voltage_min : float, default=0.0
        Lowest voltage.
    voltage_max : float, default=0.0
        Highest voltage.
    gradient_norm_mean : float, default=0.0
        Mean length of the recorded gradients.
    gradient_norm_max : float, default=0.0
        Largest length of a recorded gradient.
    mean_isi : float, default=0.0
        Not measured, always 0.
    cv_isi : float, default=0.0
        Not measured, always 0.
    dead_neuron_count : int, default=0
        Neurons whose rate is below the lower threshold.
    saturated_neuron_count : int, default=0
        Neurons whose rate is above the upper threshold.
    dead_neuron_fraction : float, default=0.0
        Share of these neurons with a low rate.
    saturated_neuron_fraction : float, default=0.0
        Share of these neurons with a high rate.
    estimated_syn_ops : int, default=0
        Not measured, always 0.
    voltage_samples : int, default=0
        Number of recorded voltages; 0 means that the voltage statistics are empty.
    gradient_samples : int, default=0
        Number of recorded gradients; 0 means that the gradient statistics are empty.
    """

    name: str
    n_neurons: int = 0
    n_steps: int = 0

    # Spike statistics
    total_spikes: int = 0
    per_neuron_spikes: np.ndarray[Any, Any] | None = None
    firing_rates: np.ndarray[Any, Any] | None = None

    # Voltage statistics
    voltage_mean: float = 0.0
    voltage_std: float = 0.0
    voltage_min: float = 0.0
    voltage_max: float = 0.0

    # Gradient statistics (if recorded)
    gradient_norm_mean: float = 0.0
    gradient_norm_max: float = 0.0

    # ISI statistics
    mean_isi: float = 0.0
    cv_isi: float = 0.0

    # Derived
    dead_neuron_count: int = 0
    saturated_neuron_count: int = 0
    dead_neuron_fraction: float = 0.0
    saturated_neuron_fraction: float = 0.0

    # Energy estimate (synaptic operations)
    estimated_syn_ops: int = 0

    voltage_samples: int = 0
    gradient_samples: int = 0


@dataclass
class ProfileReport:
    """Statistics of all layers and what looks wrong.

    Attributes
    ----------
    layer_stats : dict[str, LayerStats], default=field(default_factory=dict)
        Statistics of each layer, in the order of the first record.
    pathologies : list[Pathology], default=field(default_factory=list)
        What looks wrong.
    total_steps : int, default=0
        Steps of the layer with the most records.
    total_spikes : int, default=0
        Spikes of all layers.
    total_neurons : int, default=0
        Neurons of all layers.
    """

    layer_stats: dict[str, LayerStats] = field(default_factory=dict)
    pathologies: list[Pathology] = field(default_factory=list)
    total_steps: int = 0
    total_spikes: int = 0
    total_neurons: int = 0

    def summary(self) -> str:
        """Describe every layer in a line, followed by the findings.

        Returns
        -------
        str
            Text of several lines.
        """
        lines = [
            f"SpikeProfiler Report: {self.total_steps} steps, "
            f"{self.total_neurons} neurons, {self.total_spikes} total spikes",
            "",
        ]
        for name, stats in self.layer_stats.items():
            fr = stats.firing_rates
            mean_fr = float(fr.mean()) if fr is not None else 0.0
            lines.append(
                f"  {name}: {stats.n_neurons}n, rate={mean_fr:.3f}, "
                f"dead={stats.dead_neuron_count}, sat={stats.saturated_neuron_count}, "
                f"V={stats.voltage_mean:.3f}+/-{stats.voltage_std:.3f}"
            )

        if self.pathologies:
            lines.append("")
            lines.append(f"Pathologies detected: {len(self.pathologies)}")
            for p in self.pathologies:
                lines.append(f"  [{p.severity.value}] {p.category} @ {p.layer}: {p.message}")
                lines.append(f"    Fix: {p.suggestion}")
        else:
            lines.append("")
            lines.append("No pathologies detected.")

        return "\n".join(lines)

    @property
    def has_critical(self) -> bool:
        """Whether one of the findings is critical.

        Returns
        -------
        bool
            True when at least one is.
        """
        return any(p.severity == Severity.CRITICAL for p in self.pathologies)


class SpikeProfiler:
    """Collect the activity of the layers and judge it.

    Record the layers in the order from the input to the output: the comparison of gradients takes
    the first and the last layer that recorded any. A rate of 0.01 shows only after a few hundred
    steps, so do not trust the finding about dead neurons after a handful.

    Parameters
    ----------
    dead_threshold : float, default=0.01
        A neuron with a lower firing rate counts as dead.
    saturated_threshold : float, default=0.95
        A neuron with a higher firing rate counts as saturated.
    gradient_explosion_ratio : float, default=100.0
        A gradient explodes when its largest length is more than this many times the mean of the
        layer, or when the first layer has more than this many times the gradient of the last.
    """

    def __init__(
        self,
        dead_threshold: float = 0.01,
        saturated_threshold: float = 0.95,
        gradient_explosion_ratio: float = 100.0,
    ) -> None:
        self.dead_threshold = dead_threshold
        self.saturated_threshold = saturated_threshold
        self.gradient_explosion_ratio = gradient_explosion_ratio

        self._layers: dict[str, _LayerAccumulator] = {}

    def record_step(
        self,
        layer: str,
        spikes: np.ndarray[Any, Any],
        voltages: np.ndarray[Any, Any] | None = None,
        gradients: np.ndarray[Any, Any] | None = None,
    ) -> None:
        """Record one timestep of data for a layer.

        Parameters
        ----------
        layer : str
            Name of the layer.
        spikes : np.ndarray[Any, Any]
            Spikes of this step, of shape ``(neurons,)`` or ``(samples, neurons)``.
        voltages : np.ndarray[Any, Any] | None, default=None
            Voltages of the neurons, of any shape.
        gradients : np.ndarray[Any, Any] | None, default=None
            Gradient of the layer, of any shape.
        """
        if layer not in self._layers:
            self._layers[layer] = _LayerAccumulator(layer)
        self._layers[layer].add(spikes, voltages, gradients)

    def reset(self) -> None:
        """Clear all accumulated data."""
        self._layers.clear()

    def report(self) -> ProfileReport:
        """Judge what was recorded so far.

        Returns
        -------
        ProfileReport
            Statistics and findings.
        """
        report = ProfileReport()

        for name, acc in self._layers.items():
            stats = acc.compute_stats(self.dead_threshold, self.saturated_threshold)
            report.layer_stats[name] = stats
            report.total_steps = max(report.total_steps, stats.n_steps)
            report.total_spikes += stats.total_spikes
            report.total_neurons += stats.n_neurons

        # Detect pathologies
        report.pathologies = self._detect_pathologies(report.layer_stats)
        return report

    def _detect_pathologies(self, layer_stats: dict[str, LayerStats]) -> list[Pathology]:
        pathologies = []

        for name, stats in layer_stats.items():
            # Dead neurons
            if stats.dead_neuron_fraction > 0.5:
                pathologies.append(
                    Pathology(
                        severity=Severity.CRITICAL,
                        category="dead_neurons",
                        layer=name,
                        message=f"{stats.dead_neuron_count}/{stats.n_neurons} neurons "
                        f"({stats.dead_neuron_fraction:.0%}) fire in less than "
                        f"{self.dead_threshold:.1%} of the steps",
                        suggestion="Lower firing threshold by ~20% or increase input current gain",
                        metric_value=stats.dead_neuron_fraction,
                    )
                )
            elif stats.dead_neuron_fraction > 0.1:
                pathologies.append(
                    Pathology(
                        severity=Severity.WARNING,
                        category="dead_neurons",
                        layer=name,
                        message=f"{stats.dead_neuron_count}/{stats.n_neurons} neurons "
                        f"({stats.dead_neuron_fraction:.0%}) fire in less than "
                        f"{self.dead_threshold:.1%} of the steps",
                        suggestion="Consider lowering threshold or adding noise",
                        metric_value=stats.dead_neuron_fraction,
                    )
                )

            # Saturated neurons
            if stats.saturated_neuron_fraction > 0.3:
                pathologies.append(
                    Pathology(
                        severity=Severity.WARNING,
                        category="saturated_neurons",
                        layer=name,
                        message=f"{stats.saturated_neuron_count}/{stats.n_neurons} neurons "
                        f"({stats.saturated_neuron_fraction:.0%}) fire almost every step",
                        suggestion="Raise threshold or reduce input gain to restore sparse coding",
                        metric_value=stats.saturated_neuron_fraction,
                    )
                )

            # Gradient explosion
            if stats.gradient_norm_mean > 0 and stats.gradient_norm_max > 0:
                ratio = stats.gradient_norm_max / max(stats.gradient_norm_mean, 1e-12)
                if ratio > self.gradient_explosion_ratio:
                    pathologies.append(
                        Pathology(
                            severity=Severity.CRITICAL,
                            category="gradient_explosion",
                            layer=name,
                            message=f"Gradient max/mean ratio = {ratio:.1f}x "
                            f"(threshold: {self.gradient_explosion_ratio}x)",
                            suggestion="Clip gradients, reduce learning rate, or add surrogate gradient damping",
                            metric_value=ratio,
                        )
                    )

            # Silent network (zero spikes across all neurons)
            if stats.firing_rates is not None and stats.firing_rates.max() < 0.001:
                pathologies.append(
                    Pathology(
                        severity=Severity.CRITICAL,
                        category="silent_network",
                        layer=name,
                        message="Layer produces almost no spikes (max rate < 0.001)",
                        suggestion="Check input encoding, lower all thresholds, or verify input data is non-zero",
                        metric_value=float(stats.firing_rates.max()),
                    )
                )

            # Voltage collapse (all voltages near rest)
            if stats.voltage_samples > 0 and stats.voltage_std < 1e-6 and stats.n_steps > 10:
                pathologies.append(
                    Pathology(
                        severity=Severity.WARNING,
                        category="voltage_collapse",
                        layer=name,
                        message=f"Voltage std = {stats.voltage_std:.2e} — neurons not integrating input",
                        suggestion="Increase input current or check connectivity",
                        metric_value=stats.voltage_std,
                    )
                )

        gradients = [
            (name, stats.gradient_norm_mean)
            for name, stats in layer_stats.items()
            if stats.gradient_samples > 0
        ]
        if len(gradients) >= 2:
            compared = self._compare_gradients(*gradients[0], *gradients[-1])
            if compared is not None:
                pathologies.append(compared)

        return pathologies

    def _compare_gradients(
        self, first: str, first_norm: float, last: str, last_norm: float
    ) -> Pathology | None:
        """Compare the gradient that reached the first layer with the one of the last layer."""
        ratio = first_norm / max(last_norm, 1e-12)
        if last_norm > 0 and ratio < 0.01:
            return Pathology(
                severity=Severity.CRITICAL,
                category="gradient_vanishing",
                layer=f"{last}→{first}",
                message=f"The first layer receives {ratio:.1e} of the gradient of the last layer",
                suggestion="Add skip connections, use adaptive surrogate gradient slope, "
                "or reduce network depth",
                metric_value=ratio,
            )
        if ratio > self.gradient_explosion_ratio:
            return Pathology(
                severity=Severity.CRITICAL,
                category="gradient_explosion",
                layer=f"{last}→{first}",
                message=f"The first layer receives {ratio:.1e} times the gradient of the last "
                f"layer (threshold: {self.gradient_explosion_ratio}x)",
                suggestion="Clip gradients, reduce learning rate, or add surrogate gradient damping",
                metric_value=ratio,
            )
        return None


class _LayerAccumulator:
    """Internal: accumulates per-step data for one layer."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._spike_sums: np.ndarray[Any, Any] | None = None
        self._n_neurons = 0
        self._n_steps = 0
        self._n_samples = 0
        self._total_spikes = 0

        self._voltage_sum = 0.0
        self._voltage_sq_sum = 0.0
        self._voltage_min = float("inf")
        self._voltage_max = float("-inf")
        self._voltage_count = 0

        self._gradient_norms: list[float] = []

    def add(
        self,
        spikes: np.ndarray[Any, Any],
        voltages: np.ndarray[Any, Any] | None,
        gradients: np.ndarray[Any, Any] | None,
    ) -> None:
        spikes_flat = spikes.reshape(-1, spikes.shape[-1])
        spikes_summed = spikes_flat.sum(axis=0)

        n_neurons = spikes_summed.shape[0]

        if self._spike_sums is None:
            self._spike_sums = np.zeros(n_neurons, dtype=np.float64)
            self._n_neurons = n_neurons

        self._spike_sums += spikes_summed.astype(np.float64)
        self._total_spikes += int(spikes_summed.sum())
        self._n_steps += 1
        self._n_samples += spikes_flat.shape[0]

        if voltages is not None:
            v = voltages.astype(np.float64).ravel()
            self._voltage_sum += v.sum()
            self._voltage_sq_sum += (v**2).sum()
            self._voltage_min = min(self._voltage_min, float(v.min()))
            self._voltage_max = max(self._voltage_max, float(v.max()))
            self._voltage_count += len(v)

        if gradients is not None:
            g = gradients.astype(np.float64).ravel()
            self._gradient_norms.append(float(np.linalg.norm(g)))

    def compute_stats(self, dead_threshold: float, saturated_threshold: float) -> LayerStats:
        """Reduce the records to statistics; the thresholds are those of the profiler."""
        n = max(self._n_samples, 1)
        firing_rates = self._spike_sums / n if self._spike_sums is not None else np.zeros(1)

        dead = int((firing_rates < dead_threshold).sum())
        saturated = int((firing_rates > saturated_threshold).sum())
        n_neurons = self._n_neurons

        v_mean = self._voltage_sum / max(self._voltage_count, 1)
        v_var = self._voltage_sq_sum / max(self._voltage_count, 1) - v_mean**2
        v_std = float(np.sqrt(max(v_var, 0.0)))

        g_mean = float(np.mean(self._gradient_norms)) if self._gradient_norms else 0.0
        g_max = float(np.max(self._gradient_norms)) if self._gradient_norms else 0.0

        return LayerStats(
            name=self.name,
            n_neurons=n_neurons,
            n_steps=self._n_steps,
            total_spikes=self._total_spikes,
            per_neuron_spikes=self._spike_sums,
            firing_rates=firing_rates,
            voltage_mean=v_mean,
            voltage_std=v_std,
            voltage_min=self._voltage_min if self._voltage_count > 0 else 0.0,
            voltage_max=self._voltage_max if self._voltage_count > 0 else 0.0,
            gradient_norm_mean=g_mean,
            gradient_norm_max=g_max,
            dead_neuron_count=dead,
            saturated_neuron_count=saturated,
            dead_neuron_fraction=dead / max(n_neurons, 1),
            saturated_neuron_fraction=saturated / max(n_neurons, 1),
            voltage_samples=self._voltage_count,
            gradient_samples=len(self._gradient_norms),
        )
