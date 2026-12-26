# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Inputs of a NIR file that the Studio graph has no place for

"""Import networks of another tool in which a node has more than one source.

NIR adds what several edges bring to a node. The Studio graph holds the projections of
populations only, so an edge from elsewhere is refused by name, and never left out.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import nir
import numpy as np
import pytest

from sc_neurocore.nir_bridge import from_nir
from sc_neurocore.nir_bridge.execution_metadata import write_execution_metadata
from sc_neurocore.studio.network_graph import simulate_graph
from sc_neurocore.studio.network_nir import NIRMappingRefused, nir_file_to_graph

STEPS = 40
DT = 1.0
LIFT = 0.625
_CHAIN = [("drive", "a"), ("a", "w"), ("w", "d"), ("d", "b"), ("b", "out")]


def _cell() -> Any:
    return nir.IF(r=np.ones(1), v_threshold=np.array([0.875]))


def _nodes(**more: Any) -> dict[str, Any]:
    """Return a driven cell, a weight, a delay and a second cell, with further nodes."""
    return {
        "drive": nir.Input(input_type={"input": np.array([1])}),
        "a": _cell(),
        "w": nir.Linear(weight=np.ones((1, 1))),
        "d": nir.Delay(delay=np.array([4.0])),
        "b": _cell(),
        "out": nir.Output(output_type={"output": np.array([1])}),
        **more,
    }


def _imported(nodes: dict[str, Any], edges: list[tuple[str, str]], path: Path) -> dict[str, Any]:
    metadata = write_execution_metadata({}, dt=DT, reset_mode="reset")
    nir.write(path, nir.NIRGraph(nodes=nodes, edges=edges, metadata=metadata))
    return nir_file_to_graph(base64.b64encode(path.read_bytes()).decode("ascii"))


def _spikes_of(graph: dict[str, Any], drives: dict[str, float], label: str) -> list[int]:
    """Run an imported graph with its cells driven, and return the steps of one of them."""
    graph["duration"] = STEPS * DT
    for population in graph["populations"]:
        if population["label"] in drives:
            population["drive"] = {"kind": "constant", "current": drives[population["label"]]}
    result = simulate_graph(graph)
    index = [population["label"] for population in graph["populations"]].index(label)
    return [int(step) for step in result["populations"][index]["events"]["step"]]


@pytest.mark.parametrize(
    ("added", "reason"),
    [
        ([("drive", "w")], "w: a Linear fed by a, drive; .* no place for what drive adds there"),
        ([("drive", "d")], "d: a Delay fed by drive, w; .* no place for what drive adds there"),
        ([("side", "w")], "w: a Linear fed by a, side; .* no place for what side adds there"),
        ([("out", "w")], "w: a Linear fed by a, out; .* no place for what out adds there"),
        (
            [("drive", "d"), ("side", "d")],
            "d: a Delay fed by drive, side, w; .* no place for what drive, side adds there",
        ),
        ([("out", "a")], "a: a IF fed by drive, out; .* no place for what out adds there"),
    ],
)
def test_a_second_source_is_refused_with_all_the_names(
    added: list[tuple[str, str]], reason: str, tmp_path: Path
) -> None:
    """Every case would import as the plain chain if the added edge were left out."""
    edges, more = _CHAIN + added, {}
    if ("side", added[-1][1]) in added:
        more["side"] = nir.Input(input_type={"input": np.array([1])})
    if added[0][0] == "out":
        # NIR wants an output that leads nowhere.
        more["end"] = nir.Output(output_type={"output": np.array([1])})
        edges = [*edges, ("b", "end")]
    with pytest.raises(NIRMappingRefused, match=reason):
        _imported(_nodes(**more), edges, tmp_path / "network.nir")


def test_the_chain_alone_runs_as_in_the_bridge(tmp_path: Path) -> None:
    """The control: without a second source the file is read, and it runs the same."""
    path = tmp_path / "network.nir"
    imported = _imported(_nodes(), _CHAIN, path)
    outputs = from_nir(path).run({"drive": np.full(1, LIFT)}, steps=STEPS)
    fired = [int(step) for step in np.nonzero(np.asarray(outputs["out"]).reshape(STEPS))[0]]
    assert _spikes_of(imported["graph"], {"a": LIFT}, "b") == fired == list(range(5, STEPS, 2))
    assert (
        "a: fed from outside by drive, whose values the file does not hold; "
        "the population has no drive until you give it one"
    ) in imported["notes"]
    assert not any(note.startswith("b: fed from outside") for note in imported["notes"])


@pytest.mark.parametrize("shared", ["weight", "delay"])
def test_two_populations_may_share_a_weight_or_a_delay(shared: str, tmp_path: Path) -> None:
    """The sum of two populations through one node is one projection of each."""
    more = {
        "second": nir.Input(input_type={"input": np.array([1])}),
        "c": _cell(),
        "v": nir.Linear(weight=np.ones((1, 1))),
    }
    edges = [*_CHAIN, ("second", "c")]
    if shared == "weight":
        del more["v"]
        edges.append(("c", "w"))
    else:
        edges += [("c", "v"), ("v", "d")]
    path = tmp_path / "network.nir"
    imported = _imported(_nodes(**more), edges, path)
    # The second cell is slower, so both of them show in the spikes of the common target.
    drives = {"drive": np.full(1, LIFT), "second": np.full(1, 0.3)}
    outputs = from_nir(path).run(drives, steps=STEPS)
    fired = [int(step) for step in np.nonzero(np.asarray(outputs["out"]).reshape(STEPS))[0]]

    assert len(imported["graph"]["projections"]) == 2
    both = _spikes_of(imported["graph"], {"a": LIFT, "c": 0.3}, "b")
    assert both == fired
    assert set(both) > set(range(5, STEPS, 2))


def test_a_name_with_a_comma_is_one_target(tmp_path: Path) -> None:
    """The names of two targets, joined for the message, are not taken for a population."""
    nodes = _nodes(c=_cell())
    nodes["b, c"] = _cell()
    edges = [*_CHAIN, ("d", "c"), ("drive", "b, c")]
    with pytest.raises(NIRMappingRefused, match="^w: its output reaches b, c, which is not one"):
        _imported(nodes, edges, tmp_path / "network.nir")
