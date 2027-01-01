# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio network graph to and from the Neuromorphic Intermediate Representation

"""Write a Studio network graph as a real NIR graph, and read one back.

A population becomes an NIR neuron primitive only where its model's dynamics
are that primitive's: ``SCLapicqueLIFNeuron`` (profile ``sc_lif``) is
``nir.LIF`` with ``r = resistance`` and ``v_leak = v_rest``, and
``PerfectIntegratorNeuron`` is ``nir.IF`` with ``r = 1 / c_m``. A graph with
any other model is refused, naming the population, rather than exported as a
primitive it is not.

A projection becomes ``nir.Linear`` with the connectivity the Studio runtime
realises from its rule, probability, seed and autapse decision (``weight`` is
``[target, source]``), followed by ``nir.Delay``: the runtime delivers a spike
``delay + 1`` steps after it was emitted, so the delay carries that latency.
NIR has no stimulus primitive, so a driven population receives an
``nir.Input``; the drive itself is stated in the export notes and kept in the
node metadata. Times are in milliseconds, the Studio graph's unit; NIR records
no unit.

Every node also carries the Studio fields it came from under
:data:`STUDIO_METADATA_KEY`, so a file Studio wrote reads back as the same
network. The timestep and the reset rule stand once more in the execution metadata
of the NIR bridge, so that a run or a compilation outside Studio keeps them.
Reading such a file rebuilds the graph from that metadata and then
checks that re-exporting it reproduces every tensor in the file; an edited
tensor is refused, not silently overridden. A file from another tool is read
only where the Studio graph can hold it: populations of uniform ``nir.LIF`` or
``nir.IF`` neurons joined by all-to-all ``nir.Linear`` weights of one value,
with an optional ``nir.Delay`` of whole steps. Its timestep is the one the execution
metadata states, or else :data:`DEFAULT_DT_MS`; reset by subtraction is refused.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any

import numpy as np

from sc_neurocore.nir_bridge.execution_metadata import (
    STUDIO_METADATA_KEY,
    STUDIO_NIR_EXPORT_SCHEMA_VERSION,
    ExecutionSettings,
    recorded_execution_settings,
    write_execution_metadata,
)
from sc_neurocore.nir_bridge.refusals import NirRefusal
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.network_execution import PROJECTION_LATENCY_STEPS, connectivity_arrays
from sc_neurocore.studio.network_graph_spec import (
    DEFAULT_DT_MS,
    DEFAULT_DURATION_MS,
    MAX_NEURONS,
    GraphRejected,
    GraphSpec,
    PopulationSpec,
    ProjectionSpec,
    resolve_graph,
)
from sc_neurocore.studio.nir_compile import MAX_NIR_CONTENT_BYTES, MAX_NIR_UPLOAD_BYTES
from sc_neurocore.studio.nir_dependency import NIRDependencyUnavailable, require_studio_nir

NIR_EXPORT_FILENAME = "network.nir"
#: NIR stores a weight for every pair of neurons: each pair of the largest network twice.
MAX_NIR_EXPORT_WEIGHTS = 2 * MAX_NEURONS**2
_LIF_MODEL = "SCLapicqueLIFNeuron"
_IF_MODEL = "PerfectIntegratorNeuron"
# PerfectIntegratorNeuron's spike comparison per profile (perfect_integrator.py).
_IF_COMPARATORS = {"sc_inclusive": ">=", "naud_gerstner_2012": ">"}
_TIME_UNIT_NOTE = (
    "times (tau, delay) are in milliseconds, the Studio graph's unit; NIR records no unit, "
    "so a consumer that assumes seconds must scale them"
)


class NIRMappingRefused(AuthoredRefusal):
    """A deliberately authored refusal of an unrepresentable graph or NIR file.

    Generated parser and library diagnostics remain in the exception cause;
    only the authored message may be returned to a caller.
    """


@dataclass(frozen=True, slots=True)
class NIRExport:
    """One written NIR file and what the writing could not carry exactly."""

    content: bytes
    notes: tuple[str, ...]
    nir_version: str

    def to_public_dict(self) -> dict[str, object]:
        """Return the JSON projection the Studio API serves."""
        return {
            "schema_version": STUDIO_NIR_EXPORT_SCHEMA_VERSION,
            "filename": NIR_EXPORT_FILENAME,
            "media_type": "application/x-hdf5",
            "nir_version": self.nir_version,
            "content_base64": base64.b64encode(self.content).decode("ascii"),
            "notes": list(self.notes),
        }


def graph_to_nir_file(graph: object) -> NIRExport:
    """Export a Studio network graph as a real NIR (HDF5) file.

    Notes
    -----
    A called function raises ``GraphRejected`` when the graph does not validate.

    A called function raises ``NIRMappingRefused`` when a population's model is not an NIR
    primitive, or the projections become more than :data:`MAX_NIR_EXPORT_WEIGHTS` weights.
    """
    nir = _nir()
    graph_mapping = graph if isinstance(graph, Mapping) else {}
    spec = resolve_graph(graph)
    nir_graph, notes = _to_nir_graph(nir, spec, graph_mapping)
    with tempfile.TemporaryDirectory(prefix="sc_studio_nir_") as directory:
        path = Path(directory) / NIR_EXPORT_FILENAME
        nir.write(path, nir_graph)
        content = path.read_bytes()
    return NIRExport(content=content, notes=tuple(notes), nir_version=str(nir.version))


def decode_nir_upload(content_base64: object, *, max_bytes: int = MAX_NIR_UPLOAD_BYTES) -> bytes:
    """Return the bytes of an uploaded NIR file without opening it.

    Parameters
    ----------
    content_base64 : object
        The value that a caller sent as the base64 text of the file.
    max_bytes : int, default=MAX_NIR_UPLOAD_BYTES
        Largest file. A value above the default does not raise the limit.

    Returns
    -------
    bytes
        Content of the file, which nothing has looked at yet.

    Raises
    ------
    NIRMappingRefused
        When the value is not base64 text or the file is larger than the limit.
    """
    if not isinstance(content_base64, str) or not content_base64:
        raise NIRMappingRefused("an NIR import needs the file's bytes as base64 text")
    try:
        content = base64.b64decode(content_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise NIRMappingRefused("the NIR import is not valid base64") from exc
    limit = min(max_bytes, MAX_NIR_UPLOAD_BYTES)
    if len(content) > limit:
        raise NIRMappingRefused(f"the NIR file is larger than {limit} bytes")
    return content


def nir_file_to_graph(content_base64: object) -> dict[str, Any]:
    """Read an NIR file (base64 of its bytes) into a Studio network graph.

    The file is opened in this process, which HDF5 can end if the file is damaged.
    The Studio service reads uploaded files in a worker process instead.
    Text that is not the base64 of a file that Studio reads is refused with
    :class:`NIRMappingRefused`, as :func:`nir_path_to_graph` refuses the file.

    Parameters
    ----------
    content_base64 : object
        The base64 text of the file.

    Returns
    -------
    dict[str, Any]
        The result of :func:`nir_path_to_graph`.
    """
    content = decode_nir_upload(content_base64)
    with tempfile.TemporaryDirectory(prefix="sc_studio_nir_") as directory:
        path = Path(directory) / NIR_EXPORT_FILENAME
        path.write_bytes(content)
        return nir_path_to_graph(path)


def nir_path_to_graph(path: Path) -> dict[str, Any]:
    """Read the NIR file at ``path`` into a Studio network graph.

    Parameters
    ----------
    path : Path
        The NIR file. It is opened in this process.

    Returns
    -------
    dict[str, Any]
        ``graph`` (the Studio graph), ``origin`` (``studio`` or ``foreign``)
        and ``notes`` (what the reading assumed).

    Raises
    ------
    NIRMappingRefused
        When the file is not NIR, refers to values outside itself, holds more than
        Studio reads or a node the graph cannot represent, or its tensors do not
        match the Studio network its metadata describes.
        Malformed file fields receive authored fixed sentences; generated
        parser and library diagnostics remain only in the exception cause.
    """
    nir = _nir()
    from sc_neurocore.nir_bridge.file_admission import read_nir_graph

    try:
        nir_graph = read_nir_graph(path, max_bytes=MAX_NIR_CONTENT_BYTES)
    except NirRefusal as exc:
        raise NIRMappingRefused(str(exc)) from exc
    # NIR reads nested groups by recursion, which ends in a RuntimeError when too deep.
    except (OSError, KeyError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
        raise NIRMappingRefused("the file is not a readable NIR graph") from exc
    try:
        studio = _studio_metadata(nir_graph.metadata)
        if studio is not None:
            return _studio_graph(nir, nir_graph, studio)
        return _foreign_graph(nir, nir_graph)
    except NIRMappingRefused:
        raise
    except (LookupError, TypeError, ValueError, AttributeError, ArithmeticError) as exc:
        raise NIRMappingRefused(
            "the NIR graph has a missing field or a field with the wrong type or value"
        ) from exc


def _nir() -> Any:
    """Resolve the Studio NIR runtime, preserving the mapping refusal for callers."""
    try:
        return require_studio_nir()
    except NIRDependencyUnavailable as exc:
        raise NIRMappingRefused(str(exc)) from exc


class _NodeNames:
    """Name the helper nodes of one NIR graph so that no two nodes share a name.

    Populations keep their ids as names, so those are taken from the start. The
    same network always gets the same names: reading a file back relies on it.
    A taken name is followed by ``_0``, ``_1`` and so on, as the NIR package does
    for the inputs it adds, so files with such an input are still read back.
    """

    def __init__(self, population_ids: Iterable[str], notes: list[str]) -> None:
        self._taken = set(population_ids)
        self._notes = notes

    def claim(self, wanted: str) -> str:
        """Return ``wanted``, or it with the first free number, and note the change."""
        name = wanted
        numbers = count()
        while name in self._taken:
            name = f"{wanted}_{next(numbers)}"
        self._taken.add(name)
        if name != wanted:
            self._notes.append(f"node {name}: the name {wanted} is taken by another node")
        return name


def _to_nir_graph(nir: Any, spec: GraphSpec, graph: Mapping[str, Any]) -> tuple[Any, list[str]]:
    """Build the NIR graph of ``spec`` and the notes on what it does not carry."""
    _refuse_too_many_weights(spec)
    raw_populations = {
        str(item.get("id")): item
        for item in graph.get("populations", [])
        if isinstance(item, Mapping)
    }
    nodes: dict[str, Any] = {}
    edges: list[tuple[str, str]] = []
    notes = [_TIME_UNIT_NOTE]
    counts = {population.id: population.count for population in spec.populations}
    names = _NodeNames(counts, notes)
    fed = {projection.target for projection in spec.projections}
    for population in spec.populations:
        node, population_notes = _neuron_primitive(nir, population)
        node.metadata[STUDIO_METADATA_KEY] = json.dumps(
            _population_metadata(population, raw_populations.get(population.id, {})),
            sort_keys=True,
            allow_nan=False,
        )
        nodes[population.id] = node
        notes.extend(population_notes)
        output = names.claim(f"output_{population.id}")
        nodes[output] = nir.Output(output_type={"output": np.array([population.count])})
        edges.append((population.id, output))
        driven = population.drive.kind != "none"
        # NIR puts an input before every node that nothing feeds; it is named here like the others.
        if driven or population.id not in fed:
            source = names.claim(f"input_{population.id}")
            nodes[source] = nir.Input(input_type={"input": np.array([population.count])})
            edges.append((source, population.id))
            if driven:
                notes.append(_drive_note(population, source))
    for projection in spec.projections:
        weight_name = names.claim(f"{projection.id}_weight")
        delay_name = names.claim(f"{projection.id}_delay")
        weight = dense_weight(projection, counts[projection.source], counts[projection.target])
        nodes[weight_name] = nir.Linear(weight=weight)
        nodes[weight_name].metadata[STUDIO_METADATA_KEY] = json.dumps(
            _projection_metadata(projection), sort_keys=True, allow_nan=False
        )
        latency_ms = (projection.delay_steps + PROJECTION_LATENCY_STEPS) * spec.dt
        nodes[delay_name] = nir.Delay(delay=np.full(counts[projection.target], latency_ms))
        edges.extend(
            [
                (projection.source, weight_name),
                (weight_name, delay_name),
                (delay_name, projection.target),
            ]
        )
    notes.append(
        f"each projection's nir.Delay includes the Studio runtime's {PROJECTION_LATENCY_STEPS}-step "
        f"spike propagation latency at dt = {spec.dt!r} ms"
    )
    studio = json.dumps(
        {
            "schema_version": STUDIO_NIR_EXPORT_SCHEMA_VERSION,
            "dt": spec.dt,
            "duration": spec.duration_ms,
            "seed": spec.seed,
            "time_unit": "ms",
        },
        sort_keys=True,
        allow_nan=False,
    )
    metadata = write_execution_metadata(
        {STUDIO_METADATA_KEY: studio}, dt=spec.dt, reset_mode="reset"
    )
    return nir.NIRGraph(nodes=nodes, edges=edges, metadata=metadata), notes


def _refuse_too_many_weights(spec: GraphSpec) -> None:
    """Refuse projections whose dense matrices are larger than a NIR file may be here."""
    counts = {population.id: population.count for population in spec.populations}
    weights = sum(counts[item.source] * counts[item.target] for item in spec.projections)
    if weights > MAX_NIR_EXPORT_WEIGHTS:
        raise NIRMappingRefused(
            f"the projections become {weights} weights, because NIR stores one for every pair "
            f"of neurons; at most {MAX_NIR_EXPORT_WEIGHTS} are written or read here"
        )


def _neuron_primitive(nir: Any, population: PopulationSpec) -> tuple[Any, list[str]]:
    """Return the NIR primitive of one population and notes on its mapping."""
    neuron = population.inputs.instantiate()
    count = population.count
    notes: list[str] = []
    if population.model == _LIF_MODEL and neuron.profile == "sc_lif":
        node = nir.LIF(
            tau=np.full(count, float(neuron.tau)),
            r=np.full(count, float(neuron.resistance)),
            v_leak=np.full(count, float(neuron.v_rest)),
            v_threshold=np.full(count, float(neuron.v_threshold)),
            v_reset=np.full(count, float(neuron.v_reset)),
        )
        notes.append(
            f"population {population.id}: the model fires at v >= v_threshold, NIR LIF at "
            "v > v_threshold; Studio integrates it exactly per step"
        )
        resting = float(neuron.v_rest)
    elif population.model == _IF_MODEL:
        node = nir.IF(
            r=np.full(count, 1.0 / float(neuron.c_m)),
            v_threshold=np.full(count, float(neuron.v_threshold)),
            v_reset=np.full(count, float(neuron.v_reset)),
        )
        notes.append(
            f"population {population.id}: profile {neuron.profile} fires at "
            f"v {_IF_COMPARATORS[neuron.profile]} v_threshold, NIR IF at v > v_threshold"
        )
        resting = 0.0
    else:
        raise NIRMappingRefused(
            f"population {population.id}: model {population.model}"
            + (f" (profile {neuron.profile})" if hasattr(neuron, "profile") else "")
            + " has no NIR primitive with the same dynamics; NIR export maps "
            f"{_LIF_MODEL} (profile sc_lif) to nir.LIF and {_IF_MODEL} to nir.IF"
        )
    if float(neuron.v) != resting:
        notes.append(
            f"population {population.id}: initial membrane {float(neuron.v)!r} is not carried; "
            "NIR primitives have no initial state"
        )
    return node, notes


def _drive_note(population: PopulationSpec, source: str) -> str:
    drive = population.drive
    if drive.kind == "constant":
        stated = f"constant current {drive.current!r}"
    else:
        stated = (
            f"Poisson input at {drive.rate_hz!r} Hz, weight {drive.weight!r}, seed {drive.seed!r}"
        )
    return (
        f"population {population.id}: its drive ({stated}) is not an NIR primitive; the "
        f"file routes it through input node {source} and records it in metadata"
    )


def dense_weight(projection: ProjectionSpec, n_source: int, n_target: int) -> np.ndarray[Any, Any]:
    """Return the realised connectivity as a dense ``[target, source]`` matrix."""
    indptr, indices, data, _removed = connectivity_arrays(projection, n_source, n_target)
    weight = np.zeros((n_target, n_source))
    rows = np.repeat(np.arange(n_source), np.diff(indptr))
    weight[indices, rows] = data
    return weight


def _population_metadata(population: PopulationSpec, raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": "population",
        "index": population.index,
        "label": population.label,
        "model": population.model,
        "count": population.count,
        "neuron_type": population.neuron_type,
        "params": dict(raw.get("params", {})) if isinstance(raw.get("params"), Mapping) else {},
        "drive": dict(raw["drive"]) if isinstance(raw.get("drive"), Mapping) else {"kind": "none"},
        "position": dict(raw["position"]) if isinstance(raw.get("position"), Mapping) else None,
    }


def _projection_metadata(projection: ProjectionSpec) -> dict[str, Any]:
    return {
        "kind": "projection",
        "index": projection.index,
        "id": projection.id,
        "source": projection.source,
        "target": projection.target,
        "weight": projection.weight,
        "rule": projection.rule,
        "probability": projection.probability,
        "seed": projection.seed,
        "autapses": projection.autapses,
        "delay": projection.delay_ms,
    }


def _recorded_settings(metadata: Mapping[str, Any]) -> ExecutionSettings | None:
    """Return the timestep and reset a file states, refusing a statement nobody can read."""
    try:
        return recorded_execution_settings(metadata)
    except NirRefusal as exc:
        raise NIRMappingRefused(str(exc)) from exc


def _studio_metadata(metadata: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = metadata.get(STUDIO_METADATA_KEY)
    if raw is None:
        return None
    decoded = _decode_metadata(raw, "the graph")
    if decoded.get("schema_version") != STUDIO_NIR_EXPORT_SCHEMA_VERSION:
        raise NIRMappingRefused(
            f"the file names Studio metadata of an unknown version: {decoded!r}"
        )
    return decoded


def _decode_metadata(raw: object, where: str) -> dict[str, Any]:
    """Return one Studio metadata object, refusing text that is not a JSON object."""
    try:
        decoded = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError as exc:
        raise NIRMappingRefused(f"{where}: its Studio metadata is not JSON") from exc
    if not isinstance(decoded, dict):
        raise NIRMappingRefused(f"{where}: its Studio metadata is not an object: {decoded!r}")
    return decoded


def _studio_graph(nir: Any, nir_graph: Any, studio: Mapping[str, Any]) -> dict[str, Any]:
    """Rebuild a Studio-written graph and refuse it if its tensors were edited."""
    # HDF5 returns nodes by name; the graph's order is kept in each entry's index,
    # because seeds the graph does not state are derived from that order.
    populations: list[tuple[int, dict[str, Any]]] = []
    projections: list[tuple[int, dict[str, Any]]] = []
    try:
        for name, node in nir_graph.nodes.items():
            raw = node.metadata.get(STUDIO_METADATA_KEY)
            if raw is None:
                continue
            entry = _decode_metadata(raw, f"node {name}")
            if entry.get("kind") == "population":
                populations.append((entry["index"], _studio_population(name, entry)))
            elif entry.get("kind") == "projection":
                projections.append((entry["index"], _studio_projection(entry)))
            else:
                raise NIRMappingRefused(
                    f"node {name}: its Studio metadata names an unknown kind {entry.get('kind')!r}"
                )
        graph = {
            "populations": [item for _index, item in sorted(populations, key=_first)],
            "projections": [item for _index, item in sorted(projections, key=_first)],
            "dt": studio["dt"],
            "duration": studio["duration"],
            "seed": studio["seed"],
        }
    except NIRMappingRefused:
        raise
    except KeyError as exc:
        raise NIRMappingRefused("the file's Studio metadata is missing a required field") from exc
    except (TypeError, ValueError, AttributeError, ArithmeticError) as exc:
        raise NIRMappingRefused(
            "the file's Studio metadata has a field with the wrong type"
        ) from exc
    try:
        spec = resolve_graph(graph)
    except GraphRejected as exc:
        raise NIRMappingRefused(
            "the network the file's Studio metadata describes does not validate: "
            f"{exc.field}: {exc.reason}"
        ) from exc
    rebuilt, _notes = _to_nir_graph(nir, spec, graph)
    if set(rebuilt.nodes) != set(nir_graph.nodes) or sorted(rebuilt.edges) != sorted(
        nir_graph.edges
    ):
        raise NIRMappingRefused(
            "the file's nodes or edges differ from the Studio network its metadata describes"
        )
    for name, node in rebuilt.nodes.items():
        if not _same_tensors(node, nir_graph.nodes[name]):
            raise NIRMappingRefused(
                f"node {name} does not match the Studio network its metadata describes; "
                "the file was changed after Studio wrote it"
            )
    _refuse_other_settings(nir_graph.metadata, spec.dt)
    return {"graph": graph, "origin": "studio", "notes": []}


def _refuse_other_settings(metadata: Mapping[str, Any], dt: float) -> None:
    """Refuse a Studio file that states another timestep or reset than its network has."""
    if _recorded_settings(metadata) != ExecutionSettings(dt, "reset"):
        raise NIRMappingRefused(
            "the timestep or the reset in the file's execution metadata is not that of the "
            "Studio network its metadata describes; the file was changed after Studio wrote it"
        )


def _first(item: tuple[int, dict[str, Any]]) -> int:
    return item[0]


def _studio_population(name: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": name,
        "type": "population",
        "label": entry["label"],
        "model": entry["model"],
        "count": entry["count"],
        "neuron_type": entry["neuron_type"],
        "params": entry["params"],
        "drive": entry["drive"],
        "position": entry["position"] or {"x": 200 * entry["index"], "y": 0},
    }


def _studio_projection(entry: Mapping[str, Any]) -> dict[str, Any]:
    projection = {
        key: entry[key]
        for key in ("id", "source", "target", "weight", "rule", "seed", "autapses", "delay")
    }
    if entry["rule"] == "random":
        projection["probability"] = entry["probability"]
    return projection


def _same_tensors(expected: Any, actual: Any) -> bool:
    """Compare two NIR nodes' type and every array field, ignoring metadata."""
    if type(expected) is not type(actual):
        return False
    for field, value in vars(expected).items():
        if field == "metadata" or not isinstance(value, np.ndarray):
            continue
        if not np.array_equal(getattr(actual, field), value):
            return False
    return True


def _foreign_clock(metadata: Mapping[str, Any], notes: list[str]) -> tuple[float, float]:
    """Return the timestep and the duration of a file that another tool wrote.

    A file states no duration. It gets the default one, or as many steps as that has at
    the default timestep, whichever is shorter, so a small step needs no more of them. A
    step longer than the default duration is run once.

    Parameters
    ----------
    metadata : Mapping[str, Any]
        Metadata of the graph.
    notes : list[str]
        Notes for the caller; the origin of the timestep is added.

    Returns
    -------
    tuple[float, float]
        Timestep and duration in milliseconds.

    Raises
    ------
    NIRMappingRefused
        When the file states settings that cannot be read, or reset by subtraction.
    """
    recorded = _recorded_settings(metadata)
    if recorded is None:
        notes.append(
            f"the file states no timestep; the graph takes the Studio's default, {DEFAULT_DT_MS!r} ms"
        )
        return DEFAULT_DT_MS, DEFAULT_DURATION_MS
    if recorded.reset_mode != "reset":
        raise NIRMappingRefused(
            f"the file states the reset mode {recorded.reset_mode}: a spike lowers the membrane "
            "by the threshold; a Studio population resets it to a fixed potential and would "
            "fire at other times"
        )
    notes.append(f"the graph takes the timestep the file states, {recorded.dt!r}, in milliseconds")
    steps = round(DEFAULT_DURATION_MS / DEFAULT_DT_MS)
    return recorded.dt, max(recorded.dt, min(DEFAULT_DURATION_MS, steps * recorded.dt))


def _foreign_graph(nir: Any, nir_graph: Any) -> dict[str, Any]:
    """Read a file another tool wrote, where the Studio graph can hold it."""
    populations: dict[str, dict[str, Any]] = {}
    notes = [_TIME_UNIT_NOTE]
    dt, duration = _foreign_clock(nir_graph.metadata, notes)
    for name, node in nir_graph.nodes.items():
        if isinstance(node, (nir.Input, nir.Output, nir.Linear, nir.Delay)):
            continue
        if isinstance(node, nir.LIF):
            params = _uniform(name, node, ("tau", "r", "v_leak", "v_threshold", "v_reset"))
            populations[name] = _foreign_population(
                name,
                _LIF_MODEL,
                node.tau,
                {
                    "tau": params["tau"],
                    "resistance": params["r"],
                    "v_rest": params["v_leak"],
                    "v_threshold": params["v_threshold"],
                    "v_reset": params["v_reset"],
                },
            )
            notes.append(
                f"{name}: NIR LIF fires at v > v_threshold, {_LIF_MODEL} at v >= v_threshold"
            )
        elif isinstance(node, nir.IF):
            params = _uniform(name, node, ("r", "v_threshold", "v_reset"))
            populations[name] = _foreign_population(
                name,
                _IF_MODEL,
                node.r,
                {
                    "c_m": 1.0 / params["r"],
                    "v_threshold": params["v_threshold"],
                    "v_reset": params["v_reset"],
                },
            )
            notes.append(
                f"{name}: NIR IF fires at v > v_threshold, {_IF_MODEL} at v >= v_threshold"
            )
        else:
            raise NIRMappingRefused(
                f"{name}: {type(node).__name__} has no Studio population or projection; "
                "the Studio graph reads nir.LIF and nir.IF neurons joined by nir.Linear"
            )
    read: set[str] = set()
    projections = _foreign_projections(nir, nir_graph, populations, notes, read, dt)
    _foreign_neuron_types(populations, projections, notes)
    _foreign_ids(populations, projections, notes)
    graph = {
        "populations": list(populations.values()),
        "projections": projections,
        "dt": dt,
        "duration": duration,
    }
    try:
        resolve_graph(graph)
    except GraphRejected as exc:
        raise NIRMappingRefused(
            f"the imported network does not validate: {exc.field}: {exc.reason}"
        ) from exc
    _refuse_unread_transforms(nir, nir_graph, read)
    _refuse_lost_inputs(nir, nir_graph, populations, read, notes)
    return {"graph": graph, "origin": "foreign", "notes": notes}


def _refuse_unread_transforms(nir: Any, nir_graph: Any, read: set[str]) -> None:
    """Refuse every weight or delay that no population-to-population chain read.

    The node pass skips ``nir.Linear`` and ``nir.Delay``, and the projection pass reads
    them only between two populations. A weight anywhere else, such as the one between
    ``nir.Input`` and the first population, has no place in the Studio graph. Dropping it
    would import a different network with no word, so the file is refused instead,
    as an ``nir.Affine`` input already is.

    Parameters
    ----------
    nir : Any
        The NIR reference package.
    nir_graph : Any
        ``nir.NIRGraph``.
        The graph the file holds.
    read : set[str]
        Names of the ``nir.Linear`` and ``nir.Delay`` nodes the projections consumed.

    Raises
    ------
    NIRMappingRefused
        When a ``nir.Linear`` or ``nir.Delay`` node lies outside every projection.
    """
    feeders = _feeders(nir_graph)
    for name, node in nir_graph.nodes.items():
        if isinstance(node, (nir.Linear, nir.Delay)) and name not in read:
            fed_by = ", ".join(sorted(feeders.get(name, []))) or "no node"
            raise NIRMappingRefused(
                f"{name}: a {type(node).__name__} fed by {fed_by} does not join two "
                "populations; the Studio graph holds no input or output transform, so "
                "importing the file would drop its values"
            )


def _feeders(nir_graph: Any) -> dict[str, list[str]]:
    """Return the names of the nodes that feed each node of a graph."""
    feeders: dict[str, list[str]] = {}
    for source, target in nir_graph.edges:
        feeders.setdefault(target, []).append(source)
    return feeders


def _refuse_lost_inputs(
    nir: Any, nir_graph: Any, populations: Mapping[str, Any], read: set[str], notes: list[str]
) -> None:
    """Refuse an edge into a read node that the Studio graph has no place for.

    A weight or delay between two populations may have a second source, such as an
    ``nir.Input``. NIR adds the two. Reading the projection alone would import a network
    without that input, so the file is refused. An ``nir.Input`` that feeds a population
    itself is where a Studio drive belongs, and a note says that the file holds no values.

    Parameters
    ----------
    nir : Any
        The NIR reference package.
    nir_graph : Any
        The graph the file holds.
    populations : Mapping[str, Any]
        The populations already read, by node name.
    read : set[str]
        Names of the ``nir.Linear`` and ``nir.Delay`` nodes the projections consumed.
    notes : list[str]
        Notes for the caller; one is added for every population with an outside input.

    Raises
    ------
    NIRMappingRefused
        When a population, or a weight or delay of a projection, has such an input.
    """
    for target, sources in _feeders(nir_graph).items():
        node = nir_graph.nodes[target]
        held = read if target in populations or isinstance(node, nir.Delay) else set(populations)
        if target in populations:
            outside = {name for name in sources if isinstance(nir_graph.nodes[name], nir.Input)}
            held = held | outside
            notes.extend(
                f"{target}: fed from outside by {name}, whose values the file does not hold; "
                "the population has no drive until you give it one"
                for name in sorted(outside)
            )
        elif target not in read:
            continue
        lost = sorted(set(sources) - held)
        if lost:
            raise NIRMappingRefused(
                f"{target}: a {type(node).__name__} fed by {', '.join(sorted(sources))}; the "
                f"Studio graph has no place for what {', '.join(lost)} adds there, so importing "
                "the file would drop it"
            )


def _foreign_ids(
    populations: Mapping[str, dict[str, Any]],
    projections: list[dict[str, Any]],
    notes: list[str],
) -> None:
    """Give every foreign population and projection a generated id.

    A foreign node name, such as ``0`` or ``layers.0`` from a PyTorch export, need not be a
    Studio id, so populations become ``pop_<i>`` and projections ``proj_<i>`` in file order.
    A population keeps its node name as its label, and the notes record every mapping.
    """
    ids = {name: f"pop_{index}" for index, name in enumerate(populations)}
    for name, population in populations.items():
        population["id"] = ids[name]
        notes.append(f"{name}: read as population {ids[name]}")
    for index, projection in enumerate(projections):
        notes.append(f"{projection['id']}: read as projection proj_{index}")
        projection["id"] = f"proj_{index}"
        projection["source"] = ids[projection["source"]]
        projection["target"] = ids[projection["target"]]


def _foreign_neuron_types(
    populations: Mapping[str, dict[str, Any]],
    projections: list[dict[str, Any]],
    notes: list[str],
) -> None:
    """Type each population by the sign of its outgoing weights (Dale's principle)."""
    signs: dict[str, set[bool]] = {}
    for projection in projections:
        signs.setdefault(projection["source"], set()).add(projection["weight"] > 0)
    for name, positive in signs.items():
        if len(positive) > 1:
            raise NIRMappingRefused(
                f"{name}: its outgoing weights have both signs; a Studio population is "
                "either excitatory or inhibitory"
            )
        if positive == {False}:
            populations[name]["neuron_type"] = "inhibitory"
            notes.append(f"{name}: read as inhibitory, its outgoing weights are negative")


def _uniform(name: str, node: Any, fields: tuple[str, ...]) -> dict[str, float]:
    """Return each field's single value, refusing per-neuron values."""
    values: dict[str, float] = {}
    for field in fields:
        # NIR itself fills an omitted v_reset with zeros, so every field is an array.
        array = np.atleast_1d(np.asarray(getattr(node, field), dtype=np.float64))
        if array.size == 0 or not np.all(array == array.flat[0]):
            raise NIRMappingRefused(
                f"{name}: {field} differs between neurons; a Studio population has one value"
            )
        values[field] = float(array.flat[0])
    return values


def _foreign_population(
    name: str, model: str, sized: Any, params: dict[str, Any]
) -> dict[str, Any]:
    return {
        "id": name,
        "type": "population",
        "label": name,
        "model": model,
        "count": int(np.atleast_1d(np.asarray(sized)).size),
        "neuron_type": "excitatory",
        "params": params,
        "drive": {"kind": "none"},
        "position": {"x": 0, "y": 0},
    }


def _unrounded_delay(delay: float, dt: float) -> float:
    """Return the whole number of steps where a delay is one but for single precision."""
    steps = delay / dt
    whole = round(steps) * dt if math.isfinite(steps) else math.inf
    return whole if math.isclose(delay, whole, rel_tol=float(np.finfo(np.float32).eps)) else delay


def _foreign_projections(
    nir: Any,
    nir_graph: Any,
    populations: Mapping[str, Any],
    notes: list[str],
    read: set[str],
    dt: float,
) -> list[dict[str, Any]]:
    """Read population -> Linear -> (Delay ->) population chains as projections.

    Parameters
    ----------
    nir : Any
        The NIR reference package.
    nir_graph : Any
        ``nir.NIRGraph``.
        The graph the file holds.
    populations : Mapping[str, Any]
        The populations already read, by node name.
    notes : list[str]
        Notes for the caller; a projection without a delay adds one.
    read : set[str]
        Receives the name of every ``nir.Linear`` and ``nir.Delay`` node a projection
        consumes.
    dt : float
        The timestep of the graph in milliseconds.

    Returns
    -------
    list[dict[str, Any]]
        One all-to-all projection per chain, still named by its weight node.

    Raises
    ------
    NIRMappingRefused
        When a chain has no Studio projection.
    """
    successors: dict[str, list[str]] = {}
    for source, target in nir_graph.edges:
        successors.setdefault(source, []).append(target)
    projections: list[dict[str, Any]] = []
    for source in populations:
        for weight_name in successors.get(source, []):
            node = nir_graph.nodes[weight_name]
            if isinstance(node, nir.Output):
                continue
            if not isinstance(node, nir.Linear):
                raise NIRMappingRefused(
                    f"{source} -> {weight_name}: a population may feed only nir.Linear or nir.Output"
                )
            for after in successors.get(weight_name, []):
                latency_ms = PROJECTION_LATENCY_STEPS * dt
                if isinstance(nir_graph.nodes[after], nir.Delay):
                    stated = _uniform(after, nir_graph.nodes[after], ("delay",))["delay"]
                    total = _unrounded_delay(stated, dt)
                    if total < latency_ms:
                        raise NIRMappingRefused(
                            f"{after}: a delay of {total!r} ms is shorter than the Studio "
                            f"runtime's {latency_ms!r} ms propagation latency"
                        )
                    delay_ms = total - latency_ms
                    read.add(after)
                    targets = successors.get(after, [])
                else:
                    delay_ms, targets = 0.0, [after]
                    notes.append(
                        f"{weight_name}: the Studio runtime adds a {PROJECTION_LATENCY_STEPS}-step "
                        "propagation latency the file's instantaneous edge does not have"
                    )
                if len(targets) != 1 or targets[0] not in populations:
                    reached = ", ".join(targets) or "no node"
                    raise NIRMappingRefused(
                        f"{weight_name}: its output reaches {reached}, which is not one population"
                    )
                weight = np.asarray(node.weight)
                if weight.size == 0 or not np.all(weight == weight.flat[0]) or weight.flat[0] == 0:
                    raise NIRMappingRefused(
                        f"{weight_name}: the Studio graph holds only all-to-all projections of one "
                        "weight or seeded random ones it writes itself; this matrix is neither"
                    )
                read.add(weight_name)
                projections.append(
                    {
                        "id": weight_name,
                        "source": source,
                        "target": targets[0],
                        "weight": float(weight.flat[0]),
                        "delay": delay_ms,
                        "rule": "all_to_all",
                    }
                )
    return projections


__all__ = [
    "MAX_NIR_EXPORT_WEIGHTS",
    "NIR_EXPORT_FILENAME",
    "STUDIO_METADATA_KEY",
    "STUDIO_NIR_EXPORT_SCHEMA_VERSION",
    "NIRExport",
    "NIRMappingRefused",
    "dense_weight",
    "graph_to_nir_file",
    "decode_nir_upload",
    "nir_file_to_graph",
    "nir_path_to_graph",
]
