# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC-NIR conversion utilities

"""Conversion utilities that attach SC-NIR metadata to NIR-derived graphs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Iterable, Literal, Mapping, cast

import numpy as np

from .scnir_schema import (
    SCNIRCorrelationConstraint,
    SCNIRDocument,
    SCNIREncoding,
    SCNIRHierarchyInstance,
    SCNIRHierarchyPort,
    SCNIROverflow,
    SCNIRPrecision,
    SCNIRRounding,
    SCNIRSource,
    SCNIRSourceKind,
    SCNIRStream,
    SCNIRStreamTransform,
    SCNIRValidationError,
    SCNIRSignalKind,
    write_scnir,
)

_DEFAULT_LFSR_POLYNOMIAL = "x^16 + x^14 + x^13 + x^11 + 1"
_DEFAULT_LFSR_TAP_MASK = 0xB400
_MAX_SEED = (1 << 64) - 1
_STREAM_FRAGMENT_RE = re.compile(r"[^A-Za-z0-9_.:-]+")


@dataclass(frozen=True, slots=True)
class SCNIRConversionConfig:
    """Configuration for deterministic SC-NIR metadata export."""

    bitstream_length: int
    data_width: int = 16
    fraction: int = 8
    accumulator_bits: int | None = None
    base_seed: int = 1
    source_kind: Literal["lfsr", "sobol", "halton"] = "lfsr"
    rounding: SCNIRRounding = "nearest_even"
    overflow: SCNIROverflow = "saturate"
    seed_domain: str = "scnir-default"
    max_abs_correlation: float = 0.0
    producer: str = "sc-neurocore"
    online_learning: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Refuse a width, a seed or a bound that no SC-NIR document can carry."""
        if not isinstance(self.bitstream_length, int) or self.bitstream_length <= 0:
            raise ValueError("bitstream_length must be a positive integer")
        if not isinstance(self.data_width, int) or self.data_width <= 0:
            raise ValueError("data_width must be a positive integer")
        if not isinstance(self.fraction, int) or self.fraction < 0:
            raise ValueError("fraction must be a non-negative integer")
        if self.fraction >= self.data_width:
            raise ValueError("fraction must be smaller than data_width")
        if self.accumulator_bits is not None and self.accumulator_bits < self.data_width:
            raise ValueError("accumulator_bits must be greater than or equal to data_width")
        if not isinstance(self.base_seed, int) or not 0 <= self.base_seed <= _MAX_SEED:
            raise ValueError("base_seed must fit in uint64")
        if not 0.0 <= self.max_abs_correlation <= 1.0:
            raise ValueError("max_abs_correlation must be in [0, 1]")
        if not self.seed_domain:
            raise ValueError("seed_domain must be non-empty")
        if not self.producer:
            raise ValueError("producer must be non-empty")

    @property
    def resolved_accumulator_bits(self) -> int:
        """Accumulator width used by exported precision metadata."""
        return self.accumulator_bits if self.accumulator_bits is not None else self.data_width * 2


def build_scnir_from_neuron_graph(
    neuron_graph: Any,
    *,
    config: SCNIRConversionConfig,
) -> SCNIRDocument:
    """Build an SC-NIR document from an existing NIR-derived NeuronGraph.

    Parameters
    ----------
    neuron_graph : Any
        A :class:`~sc_neurocore.nir_bridge.neuron_graph.NeuronGraph`.
    config : SCNIRConversionConfig
        Number format and streams of the document, and the learning of its weights.

    Returns
    -------
    SCNIRDocument
        One stream for each population and one for each connection.

    Raises
    ------
    ValueError
        If the graph has a connection to a population that it does not hold, or the
        configuration a source that the conversion does not allocate.

    Notes
    -----
    A graph in which two owners would share one stream, and an ``online_learning`` entry
    for anything but a weight stream of the graph, end in a
    :class:`~sc_neurocore.ir.scnir_schema.SCNIRValidationError`.
    """
    streams: list[SCNIRStream] = []
    pop_stream_ids: dict[str, str] = {}
    owners: dict[str, str] = {}

    for pop in neuron_graph.populations:
        neuron_type = str(pop.neuron_type)
        signal_kind = _population_signal_kind(neuron_type)
        stream_id = _population_stream_id(str(pop.name), signal_kind=signal_kind)
        _claim_stream_id(owners, stream_id, f"population {pop.name!r}")
        pop_stream_ids[str(pop.name)] = stream_id
        streams.append(
            SCNIRStream(
                stream_id=stream_id,
                layer=str(pop.name),
                bitstream_length=config.bitstream_length,
                encoding=_population_encoding(neuron_type),
                precision=_precision(config, signed=False),
                source=_source(config, len(streams)),
                signal_kind=signal_kind,
                delay_steps=0,
                correlation_constraints=(),
            )
        )

    for conn in neuron_graph.connections:
        dst = str(conn.dst)
        dst_stream_id = pop_stream_ids.get(dst)
        if dst_stream_id is None:
            raise ValueError(f"Connection destination {dst!r} has no population stream")

        stream_id = _connection_stream_id(str(conn.src), dst)
        _claim_stream_id(owners, stream_id, f"connection {conn.src!r} -> {conn.dst!r}")
        stream_index = len(streams)
        streams.append(
            SCNIRStream(
                stream_id=stream_id,
                layer=dst,
                bitstream_length=config.bitstream_length,
                encoding="bipolar",
                precision=_precision(config, signed=True),
                source=_source(config, stream_index),
                signal_kind="weight",
                delay_steps=_connection_delay_steps(conn),
                transforms=_connection_transforms(conn),
                online_learning=_online_learning_annotation(config, stream_id),
                correlation_constraints=(
                    SCNIRCorrelationConstraint(
                        peer_stream_id=dst_stream_id,
                        policy="max_correlation",
                        max_abs_correlation=config.max_abs_correlation,
                        seed_domain=config.seed_domain,
                    ),
                ),
            )
        )

    _refuse_learning_without_weights(config, streams)
    return SCNIRDocument(
        producer=config.producer,
        streams=tuple(streams),
        hierarchy=_hierarchy_from_graph(neuron_graph, tuple(streams)),
    )


def _hierarchy_from_graph(
    neuron_graph: Any,
    streams: tuple[SCNIRStream, ...],
) -> tuple[SCNIRHierarchyInstance, ...]:
    """Materialise SC-NIR hierarchy metadata from inlined NeuronGraph provenance."""
    hierarchy: tuple[Any, ...] = tuple(getattr(neuron_graph, "hierarchy", ()))
    if not hierarchy:
        return ()

    stream_by_id = {stream.stream_id: stream for stream in streams}
    weight_widths_by_stream = {
        _connection_stream_id(str(conn.src), str(conn.dst)): int(np.asarray(conn.weights).size)
        for conn in neuron_graph.connections
    }
    instances: list[SCNIRHierarchyInstance] = []
    for instance in hierarchy:
        stream_ids = _hierarchy_stream_ids(neuron_graph, instance)
        if not stream_ids:
            raise ValueError(
                f"Hierarchy instance {instance.instance_id!r} did not produce any SC-NIR streams"
            )
        ports: list[SCNIRHierarchyPort] = []
        signal_counts: dict[SCNIRSignalKind, int] = {}
        for stream_id in stream_ids:
            stream = stream_by_id[stream_id]
            signal_kind = stream.signal_kind
            port_index = signal_counts.get(signal_kind, 0)
            signal_counts[signal_kind] = port_index + 1
            ports.append(
                SCNIRHierarchyPort(
                    port_name=f"{_hierarchy_port_prefix(signal_kind)}_{port_index}",
                    direction="output",
                    stream_id=stream.stream_id,
                    signal_kind=signal_kind,
                    bit_width=stream.precision.total_bits
                    * weight_widths_by_stream.get(stream.stream_id, 1),
                )
            )
        instances.append(
            SCNIRHierarchyInstance(
                instance_id=str(instance.instance_id),
                module_name=str(instance.module_name),
                ports=tuple(ports),
            )
        )
    return tuple(instances)


def _hierarchy_stream_ids(neuron_graph: Any, instance: Any) -> tuple[str, ...]:
    """Return deterministic stream ids generated by one inlined hierarchy instance."""
    prefix = str(instance.node_name_prefix)
    stream_ids: list[str] = []
    seen: set[str] = set()

    for pop in neuron_graph.populations:
        name = str(pop.name)
        if not name.startswith(prefix):
            continue
        signal_kind = _population_signal_kind(str(pop.neuron_type))
        stream_id = _population_stream_id(name, signal_kind=signal_kind)
        if stream_id not in seen:
            stream_ids.append(stream_id)
            seen.add(stream_id)

    for conn in neuron_graph.connections:
        src = str(conn.src)
        dst = str(conn.dst)
        if not (src.startswith(prefix) or dst.startswith(prefix)):
            continue
        stream_id = _connection_stream_id(src, dst)
        if stream_id not in seen:
            stream_ids.append(stream_id)
            seen.add(stream_id)

    return tuple(stream_ids)


def _hierarchy_port_prefix(signal_kind: SCNIRSignalKind) -> str:
    if signal_kind == "analogue_state":
        return "state"
    return signal_kind


def _connection_transforms(conn: Any) -> tuple[SCNIRStreamTransform, ...]:
    """Return explicit SC-NIR transform metadata for a weighted connection."""
    transforms: list[SCNIRStreamTransform] = []
    source_threshold = getattr(conn, "source_threshold", None)
    if source_threshold is not None:
        source_values = np.asarray(source_threshold, dtype=np.float64).reshape(-1)
        transforms.append(
            SCNIRStreamTransform(
                kind="threshold",
                position="source",
                comparison="greater_than",
                values=tuple(float(value) for value in source_values),
            )
        )
    destination_threshold = getattr(conn, "destination_threshold", None)
    if destination_threshold is not None:
        destination_values = np.asarray(destination_threshold, dtype=np.float64).reshape(-1)
        transforms.append(
            SCNIRStreamTransform(
                kind="threshold",
                position="destination",
                comparison="greater_than",
                values=tuple(float(value) for value in destination_values),
            )
        )
    return tuple(transforms)


def _refuse_learning_without_weights(
    config: SCNIRConversionConfig, streams: Iterable[SCNIRStream]
) -> None:
    """Refuse an annotation that would be lost, because no weights carry its name."""
    weights = [stream.stream_id for stream in streams if stream.signal_kind == "weight"]
    lost = [name for name in config.online_learning if name not in weights]
    if lost:
        shown = ", ".join(weights[:8]) + (", …" if len(weights) > 8 else "")
        raise SCNIRValidationError(
            f"online_learning names {lost[0]!r}, which is no weight stream of this graph; "
            f"its weight streams are: {shown or 'none'}"
        )


def _online_learning_annotation(
    config: SCNIRConversionConfig, stream_id: str
) -> Mapping[str, Any] | None:
    annotation = config.online_learning.get(stream_id)
    if annotation is None:
        return None
    return dict(annotation)


def _connection_delay_steps(conn: Any) -> int | tuple[int, ...]:
    delay_steps = cast(Any, getattr(conn, "delay_steps", 0))
    if isinstance(delay_steps, int) and not isinstance(delay_steps, bool):
        return delay_steps
    return tuple(int(value) for value in cast(Iterable[Any], delay_steps))


def export_scnir_from_nir(
    model_path: str | Path,
    *,
    output_path: str | Path,
    config: SCNIRConversionConfig,
    dt: float | None = 1.0,
) -> SCNIRDocument:
    """Read a NIR model, export SC-NIR metadata, and write it to JSON.

    Parameters
    ----------
    model_path : str | Path
        The NIR file.
    output_path : str | Path
        Where the JSON document is written.
    config : SCNIRConversionConfig
        Number format and streams of the document.
    dt : float | None, default=1.0
        Timestep. With ``None`` it is the one that the file records, or else one time unit. A value
        that contradicts the file is refused.

    Returns
    -------
    SCNIRDocument
        The document that was written.
    """
    from sc_neurocore.nir_bridge import from_nir, from_scnetwork

    network = from_nir(model_path, dt=dt)
    neuron_graph = from_scnetwork(network, dt=network.dt)
    document = build_scnir_from_neuron_graph(neuron_graph, config=config)
    write_scnir(output_path, document)
    return document


def _precision(config: SCNIRConversionConfig, *, signed: bool) -> SCNIRPrecision:
    return SCNIRPrecision(
        signed=signed,
        total_bits=config.data_width,
        fractional_bits=config.fraction,
        accumulator_bits=config.resolved_accumulator_bits,
        rounding=config.rounding,
        overflow=config.overflow,
    )


def _source(config: SCNIRConversionConfig, stream_index: int) -> SCNIRSource:
    seed = config.base_seed + stream_index
    if seed > _MAX_SEED:
        raise ValueError("source seed allocation exceeds uint64")

    kind: SCNIRSourceKind = config.source_kind
    if kind == "lfsr":
        return SCNIRSource(
            kind="lfsr",
            seed=seed,
            lfsr_polynomial=_DEFAULT_LFSR_POLYNOMIAL,
            tap_mask=_DEFAULT_LFSR_TAP_MASK,
        )
    if kind == "sobol":
        return SCNIRSource(kind="sobol", seed=seed, sobol_dimension=stream_index + 1)
    if kind == "halton":
        return SCNIRSource(kind="halton", seed=seed, halton_base=_nth_prime(stream_index + 1))
    raise ValueError(f"Unsupported source kind: {kind!r}")


def _population_encoding(neuron_type: str) -> SCNIREncoding:
    if neuron_type in {"lif", "if", "cuba_lif", "sc_lif", "sc_if"}:
        return "unipolar"
    return "bipolar"


def _population_signal_kind(neuron_type: str) -> SCNIRSignalKind:
    if neuron_type in {"li", "cuba_li", "integrator"}:
        return "analogue_state"
    return "spike"


def _population_stream_id(name: str, *, signal_kind: SCNIRSignalKind) -> str:
    suffix = "state" if signal_kind == "analogue_state" else "spike"
    return f"pop.{_stream_fragment(name)}.{suffix}"


def _connection_stream_id(src: str, dst: str) -> str:
    return f"conn.{_stream_fragment(src)}_to_{_stream_fragment(dst)}.weight"


def _claim_stream_id(owners: dict[str, str], stream_id: str, owner: str) -> None:
    """Refuse a second owner of one stream, and name both by their names in the graph."""
    if owners.get(stream_id) == owner:
        raise SCNIRValidationError(
            f"{owner} occurs twice; an SC-NIR document holds one stream of weights between two "
            "nodes, so give both the same delay and threshold and add their weights up"
        )
    if stream_id in owners:
        raise SCNIRValidationError(
            f"{owners[stream_id]} and {owner} both become the SC-NIR stream {stream_id!r}; "
            "rename one of the nodes"
        )
    owners[stream_id] = owner


def _stream_fragment(value: str) -> str:
    cleaned = _STREAM_FRAGMENT_RE.sub("_", value.strip())
    cleaned = cleaned.strip("_.:-")
    if not cleaned:
        cleaned = "stream"
    if not cleaned[0].isalpha():
        cleaned = f"s_{cleaned}"
    return cleaned[:96]


def _nth_prime(index: int) -> int:
    if index < 1:
        raise ValueError("prime index must be positive")
    primes: list[int] = []
    candidate = 2
    while len(primes) < index:
        if all(candidate % prime != 0 for prime in primes if prime * prime <= candidate):
            primes.append(candidate)
        candidate += 1
    return primes[-1]
