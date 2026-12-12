# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Property-based fuzz tests for Studio graph JSON inputs

"""Property-based fuzz tests for Studio network graph validation and JSON envelope round trips."""

from __future__ import annotations

import json

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from sc_neurocore.studio.network_graph import (
    GraphEnvelopeRefusal,
    graph_to_envelope,
    envelope_to_graph,
    validate_graph,
)
from sc_neurocore.studio.network_graph_spec import resolve_graph

_JSON_SCALAR = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text()
)
_JSON_VALUE = st.recursive(
    _JSON_SCALAR,
    lambda children: (
        st.lists(children, max_size=4) | st.dictionaries(st.text(max_size=12), children, max_size=4)
    ),
    max_leaves=24,
)


@given(payload=_JSON_VALUE)
@settings(max_examples=120, deadline=None)
def test_fuzz_validate_graph_never_crashes_on_json_payloads(payload: object) -> None:
    """Report validation problems as nonempty messages for arbitrary JSON."""
    errors = validate_graph(payload)
    assert isinstance(errors, list)
    assert all(isinstance(error, str) and error for error in errors)


@given(payload=_JSON_VALUE)
@settings(max_examples=120, deadline=None)
@example(
    payload={
        "populations": [
            {
                "id": "a",
                "model": "SCLapicqueLIFNeuron",
                "count": 2,
                "neuron_type": "excitatory",
                "position": {"x": 0, "y": 0},
                "params": {},
            }
        ],
        "projections": [],
    }
)
def test_fuzz_graph_to_envelope_is_structured_or_rejected(payload: object) -> None:
    """Export a Studio envelope or return an explicit graph refusal."""
    try:
        envelope = graph_to_envelope(payload)
    except GraphEnvelopeRefusal as exc:
        assert str(exc)
        return

    assert envelope["format"] == "sc-neurocore.studio.network-graph"
    assert isinstance(envelope["nodes"], dict)
    assert isinstance(envelope["edges"], list)


@given(payload=_JSON_VALUE)
@settings(max_examples=120, deadline=None)
@example(payload={"nodes": {"a": {"type": "SCLapicqueLIFNeuron"}}, "edges": []})
def test_fuzz_envelope_to_graph_is_structured_or_rejected(payload: object) -> None:
    """Only executable population graphs may survive an import."""
    try:
        graph = envelope_to_graph(payload)
    except GraphEnvelopeRefusal as exc:
        assert str(exc)
        return

    assert isinstance(graph["populations"], list)
    assert isinstance(graph["projections"], list)
    assert graph["populations"]
    assert validate_graph(graph) == []


@given(
    label=st.text(max_size=32),
    count=st.integers(min_value=1, max_value=64),
    seed=st.integers(min_value=0, max_value=65535),
    probability=st.floats(min_value=0.001, max_value=1.0),
)
@settings(max_examples=120, deadline=None)
def test_saved_population_preserves_the_executable_graph(
    label: str, count: int, seed: int, probability: float
) -> None:
    """A valid export must reopen with the same population and seeded connectivity."""
    graph = {
        "populations": [
            {
                "id": "source",
                "label": label,
                "count": count,
                "model": "SCLapicqueLIFNeuron",
                "neuron_type": "excitatory",
                "position": {"x": 25, "y": 50},
                "drive": {"kind": "constant", "current": 20.0},
            }
        ],
        "projections": [
            {
                "id": "feedback",
                "source": "source",
                "target": "source",
                "weight": 0.25,
                "rule": "random",
                "probability": probability,
                "autapses": True,
                "seed": seed,
            }
        ],
        "seed": seed,
    }
    before = resolve_graph(graph).to_public_dict()
    saved = json.loads(json.dumps(graph_to_envelope(graph), allow_nan=False))
    assert saved["format"] == "sc-neurocore.studio.network-graph"
    assert saved["version"] == "3"
    restored = envelope_to_graph(saved)
    assert restored["populations"][0]["label"] == label
    assert resolve_graph(restored).to_public_dict() == before


def test_validate_graph_reports_malformed_population_and_projection() -> None:
    """Locate invalid populations and their malformed projection endpoints."""
    errors = validate_graph(
        {
            "populations": [{"count": 4}, "bad-population"],
            "projections": [{"id": "p0", "source": "missing"}, "bad-projection"],
        }
    )
    assert any("id must be a non-empty string" in error for error in errors)
    assert any("must be an object" in error for error in errors)
    assert any("target must be a non-empty string" in error for error in errors)


@pytest.mark.parametrize(
    "payload",
    [
        {"nodes": [], "edges": []},
        {"nodes": {"": {}}, "edges": []},
        {"nodes": {"a": []}, "edges": []},
        {"nodes": {"a": {}}, "edges": [{}]},
        {"nodes": {"a": {}}, "edges": ["bad-edge"]},
    ],
)
def test_envelope_to_graph_rejects_malformed_payloads(payload: dict[str, object]) -> None:
    """Refuse malformed node and edge structures before creating a population."""
    with pytest.raises(GraphEnvelopeRefusal):
        envelope_to_graph(payload)
