# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Authored Studio graph-envelope validation contracts

"""Exercise malformed envelopes through the public graph import and export APIs."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.studio_linked_installation import run_in_installation
from tests.studio_model_descriptor_installation import installation_with_descriptors

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.network_graph import (
    GraphEnvelopeFormatTypeError,
    GraphEnvelopeRefusal,
    envelope_to_graph,
    graph_to_envelope,
)


@pytest.mark.parametrize("declared", [["nir"], {"name": "nir"}, 3, False])
def test_envelope_format_requires_a_name(declared: object) -> None:
    """A malformed format has a field-specific diagnosis even for a valid graph."""
    with pytest.raises(
        GraphEnvelopeFormatTypeError, match="Graph envelope format must be a string"
    ):
        envelope_to_graph({"format": declared, "nodes": {"p": {}}, "edges": []})


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ([], "Network graph payload must be an object"),
        (
            {"nodes": {"p": {"type": "LIF"}}},
            "Graph envelope node 'p' type 'LIF' is not a catalogue model",
        ),
        ({"edges": [{"target": "p"}]}, "Graph envelope edge 0 source must be a non-empty string"),
        ({"nodes": []}, "Graph envelope nodes must be an object"),
        ({"edges": {}}, "Graph envelope edges must be a list"),
        ({"nodes": {"": {}}}, "Graph envelope node ids must be non-empty strings"),
        ({"nodes": {"a": 1}}, "Graph envelope node 'a' must be an object"),
        ({"edges": [1]}, "Graph envelope edge 0 must be an object"),
        (
            {"edges": [{"source": "a", "target": None}]},
            "Graph envelope edge 0 target must be a non-empty string",
        ),
    ],
)
def test_envelope_import_uses_explicit_authored_refusals(payload: object, reason: str) -> None:
    """Each structural rule retains its sentence and ValueError compatibility."""
    with pytest.raises(GraphEnvelopeRefusal) as refusal:
        envelope_to_graph(payload)
    assert str(refusal.value) == reason
    assert isinstance(refusal.value, AuthoredRefusal)
    assert isinstance(refusal.value, ValueError)


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ([], "Network graph must be an object"),
        ({"populations": []}, "Invalid network graph: Network has no populations"),
    ],
)
def test_envelope_export_uses_explicit_authored_refusals(payload: object, reason: str) -> None:
    """The public exporter preserves schema refusals without trusting plain ValueError."""
    with pytest.raises(GraphEnvelopeRefusal) as refusal:
        graph_to_envelope(payload)
    assert str(refusal.value) == reason
    assert isinstance(refusal.value, AuthoredRefusal)


_POPULATION_READS = """
import json
from pathlib import Path
import sys

from sc_neurocore.studio.network_graph import (
    create_population, graph_to_envelope, simulate_graph,
)

descriptor = Path(sys.argv[1])
reads = []

def observe(event, args):
    if event == "open" and args[0] == str(descriptor) and args[1] == "r":
        reads.append(args[0])

populations = [
    dict(create_population(count=2, params={"tau": tau}), id=name)
    for name, tau in (("fast", 10.0), ("slow", 30.0))
]
graph = {"populations": populations, "projections": [], "duration": 1.0}
sys.addaudithook(observe)
exported = graph_to_envelope(graph)
export_reads = len(reads)
reads.clear()
result = simulate_graph(graph)
simulation_reads = len(reads)
descriptor.write_text("[metadata", encoding="utf-8")
rejected = simulate_graph(graph)
print(json.dumps({
    "export_reads": export_reads,
    "simulation_reads": simulation_reads,
    "nodes": exported["nodes"],
    "executed": result["spec"]["populations"],
    "rejected": rejected,
}))
"""


def test_one_descriptor_per_graph_and_fresh_validation_on_next_run(tmp_path: Path) -> None:
    """Sharing metadata keeps distinct overrides and detects later on-disk corruption."""
    source, descriptor = installation_with_descriptors(
        tmp_path / "installation", "SCLapicqueLIFNeuron"
    )
    result = run_in_installation(source, _POPULATION_READS, str(descriptor))
    for index, (name, tau) in enumerate((("fast", 10.0), ("slow", 30.0))):
        assert result["nodes"][name]["params"] == {"tau": tau}
        executed = result["executed"][index]
        assert executed["id"] == name
        assert executed["parameters"]["tau"] == tau
    assert result["rejected"] == {
        "success": False,
        "errors": [
            "Population fast name: the model's input contract cannot be resolved",
            "Population slow name: the model's input contract cannot be resolved",
        ],
    }
    assert result["export_reads"] == 1
    assert result["simulation_reads"] == 1
