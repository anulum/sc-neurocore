# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Multi-chip SNN compiler

"""Spread a spiking network over the cores of a chip and report what does not fit.

The layers are packed into cores one after another, the weights are rounded to the width of the
chip, and every limit that the network breaks is named. The result is a plan: the program for the
chip comes from the software of its vendor.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .chip_spec import BUILTIN_CHIPS, ChipSpec, CoreSpec


@dataclass
class CoreMapping:
    """Neighbouring neurons of one layer on one core. A core can hold pieces of several layers.

    Attributes
    ----------
    core_id : int
        Number of the core.
    layer_index : int
        Number of the layer.
    neuron_start : int
        First neuron of the piece.
    neuron_end : int
        Neuron after the last one.
    n_neurons : int
        Neurons of the piece.
    n_synapses : int, default=0
        Connections that arrive at them.
    """

    core_id: int
    layer_index: int
    neuron_start: int
    neuron_end: int
    n_neurons: int
    n_synapses: int = 0


@dataclass
class CompilationResult:
    """What :func:`compile_for_chip` found.

    Attributes
    ----------
    chip : str
        Name of the chip.
    success : bool, default=False
        True when no limit is broken.
    core_mappings : list[CoreMapping], default=field(default_factory=list)
        Which neurons go to which core.
    total_cores_used : int, default=0
        Cores that hold neurons, also when the chip has fewer.
    total_neurons_mapped : int, default=0
        Neurons of all layers.
    weight_bits : int, default=0
        Width of a weight on the chip.
    violations : list[str], default=field(default_factory=list)
        The broken limits.
    warnings : list[str], default=field(default_factory=list)
        What costs accuracy without breaking a limit.
    quantized_weights : list[np.ndarray[Any, Any]], default=field(default_factory=list, repr=False)
        The weights as the chip would store them.
    """

    chip: str
    success: bool = False
    core_mappings: list[CoreMapping] = field(default_factory=list)
    total_cores_used: int = 0
    total_neurons_mapped: int = 0
    weight_bits: int = 0
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    quantized_weights: list[np.ndarray[Any, Any]] = field(default_factory=list, repr=False)

    def summary(self) -> str:
        """Return a plain-text report: the status, the mapping totals, then each violation and warning.

        Returns
        -------
        str
            One line per item, the violations and warnings marked ``[VIOLATION]`` and ``[WARNING]``.
        """
        status = "SUCCESS" if self.success else "FAILED"
        lines = [
            f"Compilation [{self.chip}]: {status}",
            f"  Cores: {self.total_cores_used}",
            f"  Neurons: {self.total_neurons_mapped}",
            f"  Weight precision: {self.weight_bits}-bit",
        ]
        for v in self.violations:
            lines.append(f"  [VIOLATION] {v}")
        for w in self.warnings:
            lines.append(f"  [WARNING] {w}")
        return "\n".join(lines)


def _quantise(w: np.ndarray[Any, Any], bits: int) -> np.ndarray[Any, Any]:
    """Return ``w`` on the signed grid of ``bits`` bits; ``w`` is finite and not empty, and ``bits`` is at least 1.

    With two or more bits the grid is symmetric: ``2**(bits-1) - 1`` levels on each side of zero, a step of
    ``max|w| / (2**(bits-1) - 1)``, and values clipped to ``max|w|``. One bit codes only a sign, so each weight
    becomes ``+a`` or ``-a`` (zero takes ``+a``), where ``a`` is the mean magnitude: for a fixed sign pattern this
    level minimises the squared error, the binary-weight scale of Rastegari et al., ECCV 2016 (XNOR-Net).

    The compiler assumes signed weights with one level per matrix. A chip whose 1-bit synapse means connectivity
    (``{0, +w}``) needs its own rule; ``+a`` and ``-a`` say nothing about such a chip.
    """
    if bits == 1:
        level = float(np.mean(np.abs(w)))
        signed: np.ndarray[Any, Any] = np.where(w >= 0, level, -level)
        return signed
    abs_max = max(float(np.abs(w).max()), 1e-8)
    scale = abs_max / (2 ** (bits - 1) - 1)
    gridded: np.ndarray[Any, Any] = np.clip(np.round(w / scale) * scale, -abs_max, abs_max)
    return gridded


def _checked(
    weights: Sequence[np.ndarray[Any, Any]], layer_sizes: Sequence[tuple[int, int]], chip: ChipSpec
) -> tuple[list[np.ndarray[Any, Any]], list[str]]:
    """Return the matrices as numbers, and why they cannot be rounded for the chip."""
    arrays = [np.asarray(w, dtype=float) for w in weights]
    refusals = []
    if chip.core.weight_bits < 1:
        refusals.append(
            f"{chip.name} weight precision is {chip.core.weight_bits} bits; "
            "a weight needs at least 1 bit"
        )
    if len(arrays) != len(layer_sizes):
        refusals.append(f"{len(arrays)} weight matrices for {len(layer_sizes)} layers")
    for i, w in enumerate(arrays):
        if w.size == 0:
            refusals.append(f"Weights of layer {i} are empty")
        elif not np.all(np.isfinite(w)):
            refusals.append(f"Weights of layer {i} are not finite (NaN or infinity)")
        elif i < len(layer_sizes) and w.shape != layer_sizes[i][::-1]:
            refusals.append(
                f"Weights of layer {i} have the shape {w.shape}, "
                f"expected neurons by inputs, {layer_sizes[i][::-1]}"
            )
    return arrays, refusals


def _end_of_piece(wanted: int | np.ndarray[Any, Any], start: int, stop: int, room: int) -> int:
    """Return the neuron before ``stop`` at which the connections since ``start`` exceed the room."""
    if isinstance(wanted, int):
        return min(stop, start + room // wanted) if wanted else stop
    return start + int(np.searchsorted(np.cumsum(wanted[start:stop]), room, side="right"))


def _pack(
    neurons: Sequence[int], fan_in: Sequence[int | np.ndarray[Any, Any]], core: CoreSpec
) -> list[CoreMapping]:
    """Fill one core after another with the neurons of the layers in their order.

    ``fan_in`` holds the connections that arrive at each neuron, one number for a layer whose
    neurons are alike. A neuron with more connections than an empty core stores gets a core of
    its own; the caller reports it.
    """
    pieces: list[CoreMapping] = []
    core_id = used_neurons = used_synapses = 0
    for layer, (count, wanted) in enumerate(zip(neurons, fan_in, strict=True)):
        start = 0
        while start < count:
            end = min(count, start + core.max_neurons - used_neurons)
            if core.max_synapses:
                end = _end_of_piece(wanted, start, end, core.max_synapses - used_synapses)
            if end <= start and used_neurons:
                core_id, used_neurons, used_synapses = core_id + 1, 0, 0
                continue
            end = max(end, start + 1)
            synapses = (
                wanted * (end - start) if isinstance(wanted, int) else int(wanted[start:end].sum())
            )
            pieces.append(CoreMapping(core_id, layer, start, end, end - start, synapses))
            used_neurons += end - start
            used_synapses += synapses
            start = end
    return pieces


def _connection_violations(
    fan_in: Sequence[int | np.ndarray[Any, Any]], fan_out: Sequence[int], chip: ChipSpec
) -> list[str]:
    """Name the layers whose neurons have more connections than the chip allows."""
    found = []
    for i, (wanted, leaving) in enumerate(zip(fan_in, fan_out, strict=True)):
        arriving = int(np.max(wanted, initial=0))
        if leaving > chip.max_fan_out:
            found.append(f"Layer {i}: fan-out {leaving} exceeds {chip.name} max {chip.max_fan_out}")
        if arriving > chip.core.max_synapses_per_neuron:
            found.append(
                f"Layer {i}: {arriving} inputs of one neuron exceed "
                f"{chip.name} max {chip.core.max_synapses_per_neuron}"
            )
        elif chip.core.max_synapses and arriving > chip.core.max_synapses:
            found.append(
                f"Layer {i}: {arriving} inputs of one neuron exceed "
                f"the {chip.core.max_synapses} weights of a {chip.name} core"
            )
    return found


def _feature_violations(
    neuron_types: Sequence[str],
    max_delays: Sequence[int],
    learning_rules: Sequence[str | None],
    chip: ChipSpec,
) -> list[str]:
    """Name the layers that ask for a neuron, a delay or a learning rule the chip does not have."""
    core = chip.core
    found = [
        f"Layer {i}: neuron type '{name}' not supported on {chip.name}. "
        f"Supported: {core.supported_neuron_types}"
        for i, name in enumerate(neuron_types)
        if name not in core.supported_neuron_types
    ]
    found += [
        f"Layer {i}: delay of {steps} steps exceeds {chip.name} max {core.max_delay_steps}"
        for i, steps in enumerate(max_delays)
        if steps > core.max_delay_steps
    ]
    rules = core.learning_rules if core.has_on_chip_learning else []
    found += [
        f"Layer {i}: learning rule '{rule}' not supported on {chip.name}. Supported: {rules}"
        for i, rule in enumerate(learning_rules)
        if rule is not None and rule not in rules
    ]
    return found


def compile_for_chip(
    layer_sizes: list[tuple[int, int]],
    weights: list[np.ndarray[Any, Any]] | None = None,
    neuron_types: list[str] | None = None,
    target: str | ChipSpec = "loihi2",
    *,
    max_delays: list[int] | None = None,
    learning_rules: list[str | None] | None = None,
) -> CompilationResult:
    """Spread a network over the cores of a chip and name what does not fit.

    The layers are packed in their order: a core takes neurons of the next layer while it has room
    for them and for their weights.

    Parameters
    ----------
    layer_sizes : list[tuple[int, int]]
        Number of inputs and of neurons of each layer.
    weights : list[np.ndarray[Any, Any]] | None, default=None
        One matrix for each layer, neurons by inputs. A weight of zero is no connection. Without
        weights every input reaches every neuron. The matrices are rounded to the width of the
        chip: a symmetric grid for two or more bits, and plus or minus the mean magnitude for one
        bit. When one of them is empty, has another shape or holds NaN or infinity, that is a
        violation and none is rounded.
    neuron_types : list[str] | None, default=None
        Neuron model of each layer, such as 'LIF'.
    target : str | ChipSpec, default="loihi2"
        Name of a built-in chip, or a description.
    max_delays : list[int] | None, default=None
        Longest delay of the connections into each layer, in time steps.
    learning_rules : list[str | None] | None, default=None
        Rule that each layer learns with on the chip, or None for a layer that does not learn.

    Returns
    -------
    CompilationResult
        The mapping, the rounded weights, and every violation and warning; ``success`` is true only
        without violations.
    """
    if isinstance(target, str):
        chip = BUILTIN_CHIPS.get(target)
        if chip is None:
            return CompilationResult(
                chip=target,
                success=False,
                violations=[
                    f"Unknown chip target '{target}'. Available: {list(BUILTIN_CHIPS.keys())}"
                ],
            )
    else:
        chip = target

    sizes = [(int(n_inputs), int(n_neurons)) for n_inputs, n_neurons in layer_sizes]
    neurons = [n for _, n in sizes]
    violations = []
    warnings = []
    if not chip.fits(sum(neurons)):
        violations.append(
            f"Network has {sum(neurons)} neurons but {chip.name} supports "
            f"max {chip.total_neurons} ({chip.total_cores} cores x "
            f"{chip.core.max_neurons} neurons/core)"
        )
    for what, given in (
        ("neuron types", neuron_types),
        ("delays", max_delays),
        ("learning rules", learning_rules),
    ):
        if given is not None and len(given) != len(sizes):
            violations.append(f"{len(given)} {what} for {len(sizes)} layers")
    violations += _feature_violations(
        neuron_types or [], max_delays or [], learning_rules or [], chip
    )

    arrays, refusals = _checked(weights, sizes, chip) if weights is not None else ([], [])
    fan_in: list[int | np.ndarray[Any, Any]] = [n_in for n_in, _ in sizes]
    fan_out = neurons
    if arrays and not refusals:
        fan_in = [np.count_nonzero(w, axis=1) for w in arrays]
        fan_out = [int(np.count_nonzero(w, axis=0).max()) for w in arrays]
    violations += _connection_violations(fan_in, fan_out, chip)

    mappings = _pack(neurons, fan_in, chip.core)
    cores = mappings[-1].core_id + 1 if mappings else 0
    if cores > chip.total_cores:
        violations.append(f"Needs {cores} cores but {chip.name} has {chip.total_cores}")

    violations += refusals
    quantized = []
    for w in arrays if not refusals else []:
        q = _quantise(w, chip.core.weight_bits)
        quantized.append(q)

        # Warn about precision loss
        mse = float(np.mean((w - q) ** 2))
        if mse > 0.01 * float(np.mean(w**2)):
            warnings.append(
                f"Weight quantisation to {chip.core.weight_bits}-bit introduces "
                f"{mse / max(float(np.mean(w**2)), 1e-12) * 100:.1f}% relative error"
            )

    # Analog noise warning
    if chip.analog_noise_cv > 0.05:
        warnings.append(
            f"{chip.name} has {chip.analog_noise_cv:.0%} analog noise CV. "
            f"Use variation-aware training (digital_twin.FPGAMismatchModel)"
        )

    return CompilationResult(
        chip=chip.name,
        success=not violations,
        core_mappings=mappings,
        total_cores_used=cores,
        total_neurons_mapped=sum(neurons),
        weight_bits=chip.core.weight_bits,
        violations=violations,
        warnings=warnings,
        quantized_weights=quantized,
    )
