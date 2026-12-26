# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — signals between the populations of a circuit

"""Compute what the nodes between two populations do to a signal.

A circuit knows populations and weighted connections. The scales, thresholds, delays,
flattens and weights of a NIR graph lie between them. A :class:`Signal` says what such a
node sends: a sum of weighted sources, a bias and at most one threshold over the whole
sum. Every function here returns the signal behind one node, or refuses the node when no
connection of a circuit computes the same.

A node of a few bytes can ask for a copy of a large matrix. Every function that makes a
matrix or a vector therefore counts it in a :class:`DenseRoom` first.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from sc_neurocore.nir_bridge.neuron_graph_contracts import DelaySteps
from sc_neurocore.nir_bridge.neuron_graph_dense import DenseRoom
from sc_neurocore.nir_bridge.neuron_graph_metadata import (
    _broadcast_scale,
    _broadcast_threshold,
    _compose_delay_steps,
    _delay_steps_array,
    _fit_delay_steps_to_width,
)
from .refusals import NirRefusal

Array = np.ndarray[Any, Any]


@dataclass(frozen=True)
class SignalTerm:
    """Describe what one source adds to a signal.

    Attributes
    ----------
    source : str
        Population or graph input that the values come from.
    gain : Array | None, default=None
        ``None`` for the values themselves, a vector for one factor per value, a matrix
        for weights with one row per value of the signal.
    delay_steps : DelaySteps, default=0
        Steps by which the source is delayed, for all of its values or for each.
    threshold : Array | None, default=None
        With a threshold the source counts as one above it and as zero otherwise.
    """

    source: str
    gain: Array | None = None
    delay_steps: DelaySteps = 0
    threshold: Array | None = None

    @property
    def is_plain(self) -> bool:
        """Whether the term is the unchanged and undelayed source."""
        return self.gain is None and self.threshold is None and not self.delay_steps

    @property
    def is_matrix(self) -> bool:
        """Whether weights mix the values of the source."""
        return self.gain is not None and self.gain.ndim == 2

    def columns(self, width: int | None) -> int | None:
        """Return how many values the source sends when the signal holds ``width`` values."""
        return self.gain.shape[1] if self.gain is not None and self.gain.ndim == 2 else width


@dataclass(frozen=True)
class Signal:
    """Describe the values that a node of the graph sends in every step.

    Attributes
    ----------
    terms : tuple[SignalTerm, ...]
        Weighted sources that are added up.
    width : int | None
        Number of values, or ``None`` when the graph does not tell it.
    bias : Array | None, default=None
        Constant that is added to the sum.
    gate : Array | None, default=None
        With a gate the signal is one where the sum exceeds it and zero elsewhere.
    """

    terms: tuple[SignalTerm, ...]
    width: int | None
    bias: Array | None = None
    gate: Array | None = None

    @property
    def is_plain(self) -> bool:
        """Whether the signal is an unchanged source, or the sum of several.

        A bias comes from weights, and a gate stands behind weights or another threshold,
        so both leave a term that is not plain.
        """
        return all(term.is_plain for term in self.terms)


def source_signal(name: str, width: int | None) -> Signal:
    """Return the signal of a population or a graph input."""
    return Signal((SignalTerm(name),), width)


def require_width(signal: Signal, width: int, reader: str) -> Signal:
    """Return the signal with a known width, refused when it has another one."""
    if signal.width not in (None, width):
        sources = ", ".join(repr(term.source) for term in signal.terms)
        raise NirRefusal(
            f"{reader} needs a signal of width {width} and gets width {signal.width} from {sources}"
        )
    return replace(signal, width=width)


def _sized_by(values: Array, signal: Signal, reader: str) -> Signal:
    """Return the signal with the width that a vector tells when nothing told it before."""
    if signal.width is None and values.size > 1:
        return require_width(signal, int(values.size), reader)
    return signal


def added(signals: list[Signal], node_name: str, room: DenseRoom) -> Signal:
    """Return the sum that a node with several incoming edges reads."""
    if len(signals) == 1:
        return signals[0]
    if any(signal.gate is not None for signal in signals):
        raise NirRefusal(
            f"node {node_name!r} adds the result of a Threshold to other values; a circuit "
            "can only send it to a population as it is"
        )
    widths = {signal.width for signal in signals} - {None}
    if len(widths) > 1:
        raise NirRefusal(f"node {node_name!r} adds signals of the widths {sorted(widths, key=str)}")
    width = widths.pop() if widths else None
    biases = [signal.bias for signal in signals if signal.bias is not None]
    if len(biases) > 1:
        room.take(f"node {node_name!r}", biases[0].shape)
    terms = [term for signal in signals for term in signal.terms]
    return Signal(
        tuple(_merged(alike, node_name, room) for alike in _groups(terms, width)),
        width,
        sum(biases[1:], biases[0]) if biases else None,
    )


def _groups(terms: list[SignalTerm], width: int | None) -> list[list[SignalTerm]]:
    """Return the terms with all those together that read a source in the same way."""
    groups: dict[Hashable, list[SignalTerm]] = {}
    for term in terms:
        reading = (
            term.source,
            term.delay_steps,
            threshold_key(term.threshold),
            term.columns(width),
        )
        groups.setdefault(reading, []).append(term)
    return list(groups.values())


def threshold_key(threshold: Array | None) -> bytes | None:
    """Return a key that is the same for equal thresholds; zero has only one sign in it.

    Parameters
    ----------
    threshold : Array | None
        One threshold per value, or None where nothing is compared.

    Returns
    -------
    bytes | None
        The bytes of the values in double precision, or None without a threshold.
    """
    return None if threshold is None else (np.asarray(threshold, np.float64) + 0.0).tobytes()


def _merged(alike: list[SignalTerm], node_name: str, room: DenseRoom) -> SignalTerm:
    """Return one term for all that read a source in the same way."""
    first, *others = alike
    if not others:
        return first
    gains = [term.gain for term in alike if term.gain is not None]
    room.take(
        f"node {node_name!r}",
        max((gain.shape for gain in gains), key=lambda shape: (len(shape), *shape), default=(1,)),
    )
    gain = first.gain
    for term in others:
        gain = _sum_of_gains(gain, term.gain)
    return replace(first, gain=gain)


def _sum_of_gains(left: Array | None, right: Array | None) -> Array:
    """Add two gains, each of which may be a vector, a matrix or absent."""
    first = np.ones(1) if left is None else left
    second = np.ones(1) if right is None else right
    if first.ndim == second.ndim:
        total: Array = first + second
        return total
    matrix, vector = (first, second) if first.ndim == 2 else (second, first)
    return np.asarray(matrix + np.eye(len(matrix), matrix.shape[-1]) * vector)


def weighted(
    signal: Signal, weights: Array, bias: Array | None, node_name: str, room: DenseRoom
) -> Signal:
    """Return the signal behind a weight matrix with an optional bias."""
    rows, columns = weights.shape
    signal = require_width(signal, columns, f"weight node {node_name!r}")
    _require_no_gate(signal, f"weight node {node_name!r}")
    terms = []
    for term in signal.terms:
        gain = weights
        if term.gain is not None:
            read = term.gain.shape[1] if term.is_matrix else columns
            room.take(f"node {node_name!r}", (rows, read))
            gain = weights @ term.gain if term.is_matrix else weights * term.gain[np.newaxis, :]
        terms.append(replace(term, gain=gain))
    if signal.bias is not None:
        passed = weights @ signal.bias
        bias = passed if bias is None else bias + passed
    return Signal(tuple(terms), rows, bias)


def scaled(signal: Signal, scale: Array, node_name: str, room: DenseRoom) -> Signal:
    """Return the signal behind one factor per value."""
    signal = _sized_by(scale, signal, f"Scale node {node_name!r}")
    if signal.width is not None:
        room.take(f"node {node_name!r}", (signal.width,))
        scale = _broadcast_scale(scale, signal.width, f"Scale node {node_name!r}")
    if np.all(scale == 1.0):
        return signal
    _require_no_gate(signal, f"Scale node {node_name!r}")
    for term in signal.terms:
        if term.gain is not None:
            room.take(f"node {node_name!r}", term.gain.shape)
    terms = tuple(replace(term, gain=_scaled_gain(term, scale)) for term in signal.terms)
    return replace(signal, terms=terms, bias=None if signal.bias is None else signal.bias * scale)


def _scaled_gain(term: SignalTerm, scale: Array) -> Array:
    """Return the gain of a term with every value of the signal scaled."""
    if term.gain is None:
        return scale
    factors = scale[:, np.newaxis] if term.is_matrix else scale
    gain: Array = term.gain * factors
    return gain


def compared(signal: Signal, threshold: Array, node_name: str, room: DenseRoom) -> Signal:
    """Return the signal behind a comparison with one threshold per value."""
    signal = _sized_by(threshold, signal, f"Threshold node {node_name!r}")
    if signal.width is not None:
        room.take(f"node {node_name!r}", (signal.width,))
        threshold = _broadcast_threshold(threshold, signal.width, f"Threshold node {node_name!r}")
    _require_no_gate(signal, f"Threshold node {node_name!r}")
    if len(signal.terms) != 1:
        sources = ", ".join(repr(term.source) for term in signal.terms)
        raise NirRefusal(
            f"Threshold node {node_name!r} compares the sum of {sources}; a circuit "
            "compares what one connection brings"
        )
    term = signal.terms[0]
    if term.is_matrix or term.threshold is not None:
        return replace(signal, gate=threshold)
    if term.gain is not None:
        if np.any(term.gain <= 0.0):
            raise NirRefusal(
                f"Threshold node {node_name!r} compares a value that is scaled by "
                f"{float(np.min(term.gain)):g}; a circuit compares the source itself, so the "
                "factor in front of a Threshold must be greater than zero"
            )
        threshold = threshold / term.gain
    return replace(signal, terms=(replace(term, gain=None, threshold=threshold),))


def delayed(signal: Signal, steps: DelaySteps, node_name: str, room: DenseRoom) -> Signal:
    """Return the signal behind a delay that holds zeros before the first step."""
    values = _delay_steps_array(steps)
    if not np.any(values):
        return signal
    later = _sized_by(values, _later(signal, steps, node_name, room), f"Delay node {node_name!r}")
    if later.width is not None:
        _fit_delay_steps_to_width(steps, later.width, f"Delay node {node_name!r}")
    if values.size > 1 and any(term.is_matrix for term in signal.terms):
        raise NirRefusal(
            f"Post-weight Delay {node_name!r} delays destination neurons differently; "
            "a connection's delay is per source neuron, so it requires explicit "
            "pre-lowering before FPGA compilation"
        )
    if np.any(_at_rest(signal)):
        raise NirRefusal(
            f"Delay node {node_name!r} holds back a bias or a threshold below zero, which a "
            "circuit applies from the first step; put the delay in front of the weights"
        )
    return later


def looped(signal: Signal, node_name: str, room: DenseRoom) -> Signal:
    """Return the signal of the edge that closes a loop and arrives one step later."""
    return _later(signal, 1, node_name, room)


def _later(signal: Signal, steps: DelaySteps, node_name: str, room: DenseRoom) -> Signal:
    """Add steps to the delay of every source."""
    for term in signal.terms:
        sizes = _delay_steps_array(term.delay_steps).size, _delay_steps_array(steps).size
        room.take(f"node {node_name!r}", (max(sizes),))
    terms = tuple(
        replace(term, delay_steps=_compose_delay_steps(term.delay_steps, steps))
        for term in signal.terms
    )
    return replace(signal, terms=terms)


def _at_rest(signal: Signal) -> Array:
    """Return the values of the signal while all of its sources are zero."""
    total = np.zeros(1) if signal.bias is None else signal.bias
    for term in signal.terms:
        if term.threshold is not None:
            ones = (term.threshold < 0.0).astype(np.float64)
            if term.gain is None:
                total = total + ones
            elif term.is_matrix:
                total = total + term.gain @ np.broadcast_to(ones, term.gain.shape[1])
            else:
                total = total + term.gain * ones
    return total if signal.gate is None else (total > signal.gate).astype(np.float64)


def _require_no_gate(signal: Signal, reader: str) -> None:
    """Refuse a node that changes the result of a threshold over a whole sum."""
    if signal.gate is not None:
        raise NirRefusal(
            f"{reader} reads the result of a Threshold that a circuit can only send to a "
            "population as it is"
        )
