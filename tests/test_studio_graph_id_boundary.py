# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that a network graph's ids never reach generated C or Verilog

"""A caller's population or projection id is a label, never source text.

Two independent layers close the injection class. The graph boundary refuses an id that is not a
letter followed by letters, digits or underscores, or that is a C or Verilog reserved word. The
hardware lowering names every population ``pop_<index>``, so even an admitted id never appears in
the generated co-simulation C or the compiled Verilog.
"""

from __future__ import annotations

import base64
import dataclasses
import io
from typing import Any

import nir
import numpy as np
import pytest

from sc_neurocore.nir_bridge.fpga_compilation_result import NetworkCompilationResult
from sc_neurocore.studio import network_hardware, network_hardware_cosim
from sc_neurocore.studio.network_graph import envelope_to_graph
from sc_neurocore.studio.network_graph_spec import is_graph_id, validate_graph
from sc_neurocore.studio.network_nir import nir_file_to_graph
from tests.test_studio_network_hardware import _integrators

_ID_RULE = "must be a letter followed by at most 63 letters, digits or underscores"
_REFUSED_IDS = [
    "src[1]; /*injected*/ int marker",
    "src;marker",
    "src*/marker",
    "src]marker",
    "src\nmarker",
    "int",
    "module",
    "0src",
    "src-marker",
    "a" * 65,
]
_REFUSED_IDS_NAMES = [
    "statement",
    "semicolon",
    "comment-close",
    "bracket",
    "newline",
    "c-keyword",
    "verilog-keyword",
    "leading-digit",
    "hyphen",
    "too-long",
]


def _renamed_population(graph: dict[str, Any], old: str, new: str) -> dict[str, Any]:
    """Return ``graph`` with one population id replaced everywhere it is referenced.

    Parameters
    ----------
    graph : dict[str, Any]
        A Studio network graph.
    old : str
        The population id to replace.
    new : str
        Its replacement.

    Returns
    -------
    dict[str, Any]
        The renamed graph; ``graph`` is left unchanged.
    """
    renamed = {**graph, "populations": [dict(p) for p in graph["populations"]]}
    renamed["projections"] = [dict(p) for p in graph["projections"]]
    for population in renamed["populations"]:
        if population["id"] == old:
            population["id"] = new
    for projection in renamed["projections"]:
        for end in ("source", "target"):
            if projection[end] == old:
                projection[end] = new
    return renamed


@pytest.mark.parametrize("bad_id", _REFUSED_IDS, ids=_REFUSED_IDS_NAMES)
def test_a_population_id_outside_the_rule_is_refused(bad_id: str) -> None:
    """The graph boundary refuses a population id that could be read as source text.

    Parameters
    ----------
    bad_id : str
        An id outside the rule.
    """
    errors = validate_graph(_renamed_population(_integrators(), "src", bad_id))
    assert any(_ID_RULE in error for error in errors), errors


@pytest.mark.parametrize("bad_id", _REFUSED_IDS, ids=_REFUSED_IDS_NAMES)
def test_a_projection_id_outside_the_rule_is_refused(bad_id: str) -> None:
    """The graph boundary refuses a projection id that could be read as source text.

    Parameters
    ----------
    bad_id : str
        An id outside the rule.
    """
    graph = _integrators()
    graph["projections"][0]["id"] = bad_id
    errors = validate_graph(graph)
    assert any(_ID_RULE in error for error in errors), errors


def _generated_texts(compiled: NetworkCompilationResult) -> list[str]:
    """Return every string, and every string inside a mapping or sequence, of a compilation result.

    Parameters
    ----------
    compiled : NetworkCompilationResult
        A network compilation result.

    Returns
    -------
    list[str]
        The generated texts.
    """
    texts: list[str] = []
    for field in dataclasses.fields(compiled):
        value = getattr(compiled, field.name)
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, dict):
            texts.extend(v for v in value.values() if isinstance(v, str))
        elif isinstance(value, (list, tuple)):
            texts.extend(v for v in value if isinstance(v, str))
    return texts


def test_generated_c_and_verilog_carry_no_caller_id() -> None:
    """An admitted id is a label only: the generated C and Verilog use ``pop_<index>``."""
    graph = _renamed_population(
        _renamed_population(_integrators(), "src", "callerSourceLabel"), "dst", "callerTargetLabel"
    )
    graph["projections"][0]["id"] = "callerProjectionLabel"
    assert validate_graph(graph) == []
    lowered = network_hardware.lower_graph(graph)
    compiled = network_hardware_cosim.compile_lowered(lowered)
    sources = [
        network_hardware_cosim._model_source(lowered, compiled, 4),
        *_generated_texts(compiled),
    ]
    for marker in ("callerSourceLabel", "callerTargetLabel", "callerProjectionLabel"):
        assert all(marker not in source for source in sources), marker
    assert [p.name for p in lowered.graph.populations] == ["pop_0", "pop_1"]
    assert lowered.population_ids == ("callerSourceLabel", "callerTargetLabel")


def test_the_public_lowering_keeps_each_id_beside_its_generated_name() -> None:
    """The lowering's JSON still names each population by its Studio id."""
    public = network_hardware.lowering_public_dict(network_hardware.lower_graph(_integrators()))
    assert [(p["id"], p["hardware_name"]) for p in public["populations"]] == [
        ("src", "pop_0"),
        ("dst", "pop_1"),
    ]
    assert [lane["source"] for lane in public["drive_lanes"]] == ["drive_pop_0"]


def test_the_studio_raster_follows_ids_not_generated_names() -> None:
    """Renaming populations changes nothing in the Studio's spike-bus raster."""
    original = _integrators()
    renamed = _renamed_population(_renamed_population(original, "src", "alpha"), "dst", "beta")
    rows = network_hardware_cosim._studio_raster(
        original, network_hardware.lower_graph(original), 12
    )
    renamed_rows = network_hardware_cosim._studio_raster(
        renamed, network_hardware.lower_graph(renamed), 12
    )
    assert rows == renamed_rows


def _torch_style_nir(names: tuple[str, str, str]) -> str:
    """Return a base64 NIR file of Input, LIF, Linear, LIF and Output, named as another tool names them.

    Parameters
    ----------
    names : tuple of str
        The names of the first LIF, the Linear and the second LIF node.

    Returns
    -------
    str
        The file's bytes as base64 text, as the import route receives them.
    """
    first, weight, second = names
    lif = {
        "tau": np.full(2, 10.0),
        "r": np.full(2, 1.5),
        "v_leak": np.full(2, 0.0),
        "v_threshold": np.full(2, 1.0),
        "v_reset": np.full(2, 0.0),
    }
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            first: nir.LIF(**lif),
            weight: nir.Linear(weight=np.full((2, 2), 0.5)),
            second: nir.LIF(**lif),
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[("input", first), (first, weight), (weight, second), (second, "output")],
        type_check=False,
    )
    buffer = io.BytesIO()
    nir.write(buffer, graph)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@pytest.mark.parametrize(
    "names",
    [("0", "1", "2"), ("layers.0", "layers.1", "layers.2")],
    ids=["sequential", "nested"],
)
def test_a_foreign_nir_file_imports_under_generated_ids(names: tuple[str, str, str]) -> None:
    """A PyTorch-style export whose node names are not ids imports, keeping each name as label and note.

    Parameters
    ----------
    names : tuple of str
        The first LIF, Linear and second LIF node names.
    """
    first, weight, second = names
    imported = nir_file_to_graph(_torch_style_nir(names))
    graph = imported["graph"]
    assert validate_graph(graph) == []
    assert [(p["id"], p["label"]) for p in graph["populations"]] == [
        ("pop_0", first),
        ("pop_1", second),
    ]
    assert [(p["id"], p["source"], p["target"]) for p in graph["projections"]] == [
        ("proj_0", "pop_0", "pop_1")
    ]
    assert f"{first}: read as population pop_0" in imported["notes"]
    assert f"{second}: read as population pop_1" in imported["notes"]
    assert f"{weight}: read as projection proj_0" in imported["notes"]


def test_an_envelope_key_outside_the_rule_imports_under_a_generated_id() -> None:
    """An older envelope's ``exc-1`` and ``0`` keys and ``e1-2`` edge id import, reconnected, without collision."""
    notes: list[str] = []
    document = {
        "nodes": {"exc-1": {"count": 2}, "0": {"count": 2}, "pop_0": {"count": 2}},
        "edges": [
            {"id": "e1-2", "source": "exc-1", "target": "0", "weight": 0.5},
            {"id": "proj_0", "source": "0", "target": "pop_0", "weight": 0.5},
        ],
    }
    graph = envelope_to_graph(document, notes=notes)
    assert validate_graph(graph) == []
    assert [(p["id"], p["label"]) for p in graph["populations"]] == [
        ("pop_1", "exc-1"),
        ("pop_2", "0"),
        ("pop_0", "pop_0"),
    ]
    assert [(p["id"], p["source"], p["target"]) for p in graph["projections"]] == [
        ("proj_1", "pop_1", "pop_2"),
        ("proj_0", "pop_2", "pop_0"),
    ]
    assert notes == [
        "'exc-1' is not a Studio id; imported as pop_1",
        "'0' is not a Studio id; imported as pop_2",
        "'e1-2' is not a Studio id; imported as proj_1",
    ]


def test_an_envelope_of_admitted_ids_imports_unchanged() -> None:
    """A document whose ids are all admitted keeps them and reports nothing."""
    notes: list[str] = []
    document = {
        "nodes": {"exc": {"count": 2}, "inh": {"count": 2}},
        "edges": [{"id": "p_ei", "source": "exc", "target": "inh", "weight": 0.5}],
    }
    graph = envelope_to_graph(document, notes=notes)
    assert [p["id"] for p in graph["populations"]] == ["exc", "inh"]
    assert [p["id"] for p in graph["projections"]] == ["p_ei"]
    assert notes == []


@pytest.mark.parametrize(
    "text", ["pop_0", "a", "A" + "b" * 63], ids=["generated", "letter", "64-characters"]
)
def test_is_graph_id_admits_an_id(text: str) -> None:
    """The shared predicate admits generated and authored ids.

    Parameters
    ----------
    text : str
        An admitted id.
    """
    assert is_graph_id(text)


@pytest.mark.parametrize(
    "text",
    ["0", "layers.0", "exc-1", "_a", "int", "wire"],
    ids=["digit", "dot", "hyphen", "underscore", "c", "verilog"],
)
def test_is_graph_id_refuses_a_non_id(text: str) -> None:
    """The shared predicate refuses what the boundary refuses, including a leading underscore.

    Parameters
    ----------
    text : str
        A refused id.
    """
    assert not is_graph_id(text)
