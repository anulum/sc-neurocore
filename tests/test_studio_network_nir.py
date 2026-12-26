# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the Studio network graph as a real NIR file

"""Every test here writes or reads a real NIR (HDF5) file through ``nir``."""

from __future__ import annotations

import base64
import copy
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

nir = pytest.importorskip("nir")

from sc_neurocore.nir_bridge import from_nir
from sc_neurocore.studio.network_execution import connectivity_arrays
from sc_neurocore.studio.network_graph import simulate_graph
from sc_neurocore.studio.network_graph_spec import GraphRejected, resolve_graph
from sc_neurocore.studio.network_nir import (
    NIR_EXPORT_FILENAME,
    STUDIO_METADATA_KEY,
    STUDIO_NIR_EXPORT_SCHEMA_VERSION,
    NIRMappingRefused,
    graph_to_nir_file,
    nir_file_to_graph,
)
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"

#: Export a network where NIR is not installed and report the refusal.
_EXPORT_WITHOUT_NIR = """
import importlib.util
import json
import sys

from sc_neurocore.studio.network_nir import NIRMappingRefused, graph_to_nir_file

try:
    graph_to_nir_file(json.loads(sys.argv[1]))
except NIRMappingRefused as refusal:
    answer = {"refused": type(refusal).__name__, "reason": str(refusal)}
else:
    answer = {"refused": None, "reason": None}
answer["nir_installed"] = importlib.util.find_spec("nir") is not None
print(json.dumps(answer))
"""


def _population(pop_id: str, model: str, count: int, **fields: Any) -> dict[str, Any]:
    population: dict[str, Any] = {
        "id": pop_id,
        "type": "population",
        "label": pop_id.upper(),
        "model": model,
        "count": count,
        "neuron_type": "excitatory",
        "params": {},
        "drive": {"kind": "none"},
        "position": {"x": 0, "y": 0},
    }
    population.update(fields)
    return population


def _network() -> dict[str, Any]:
    """Build a driven LIF population projecting at random onto an IF population."""
    return {
        "populations": [
            _population(
                "lif",
                "SCLapicqueLIFNeuron",
                4,
                params={"tau": 12.0, "resistance": 2.0, "v_threshold": 0.8},
                drive={"kind": "constant", "current": 0.6},
                position={"x": 10, "y": 20},
            ),
            _population(
                "acc",
                "PerfectIntegratorNeuron",
                3,
                params={"c_m": 2.0, "v_threshold": 1.5},
                position={"x": 210, "y": 20},
            ),
        ],
        "projections": [
            {
                "id": "p_ff",
                "source": "lif",
                "target": "acc",
                "weight": 0.4,
                "delay": 2.0,
                "rule": "random",
                "probability": 0.6,
                "seed": 3,
            }
        ],
        "dt": 1.0,
        "duration": 30.0,
        "seed": 9,
    }


def _pilot_and(second: str) -> dict[str, Any]:
    """Build a driven cell that feeds a second one whose name the test chooses."""
    cell = {"c_m": 1.0, "v_threshold": 0.875}
    return {
        "populations": [
            _population(
                "pilot",
                "PerfectIntegratorNeuron",
                1,
                params=dict(cell),
                drive={"kind": "constant", "current": 0.5},
            ),
            _population(second, "PerfectIntegratorNeuron", 1, params=dict(cell)),
        ],
        "projections": [
            {
                "id": "feed",
                "source": "pilot",
                "target": second,
                "weight": 1.0,
                "delay": 0.0,
                "rule": "all_to_all",
            }
        ],
        "dt": 1.0,
        "duration": 48.0,
    }


def _encode(graph: Any) -> str:
    return base64.b64encode(_write(graph)).decode("ascii")


def _write(graph: Any) -> bytes:
    """Write an in-memory NIR graph to bytes, as another tool would."""
    buffer = io.BytesIO()
    nir.write(buffer, graph)
    return buffer.getvalue()


def _read(export_bytes: bytes, tmp_path: Path) -> Any:
    path = tmp_path / NIR_EXPORT_FILENAME
    path.write_bytes(export_bytes)
    return nir.read(path)


def _lif(count: int, **overrides: Any) -> Any:
    fields = {
        "tau": np.full(count, 10.0),
        "r": np.full(count, 1.5),
        "v_leak": np.full(count, 0.1),
        "v_threshold": np.full(count, 1.0),
        "v_reset": np.full(count, 0.0),
    }
    fields.update(overrides)
    return nir.LIF(**fields)


def _if(count: int, **overrides: Any) -> Any:
    fields = {"r": np.full(count, 0.5), "v_threshold": np.full(count, 2.0)}
    fields.update(overrides)
    return nir.IF(**fields)


def _output(count: int) -> Any:
    return nir.Output(output_type={"output": np.array([count])})


def _foreign(nodes: dict[str, Any], edges: list[tuple[str, str]]) -> str:
    return _encode(nir.NIRGraph(nodes=nodes, edges=edges, type_check=False))


class TestExport:
    """Verify exported NIR tensors against the graph and realised connectivity."""

    def test_the_export_is_a_real_nir_file_of_the_network(self, tmp_path: Path) -> None:
        """Read the exported HDF5 and verify each primitive, edge, latency and metadata field."""
        exported = graph_to_nir_file(_network())
        assert exported.content.startswith(HDF5_SIGNATURE)
        assert exported.nir_version == nir.version

        read = _read(exported.content, tmp_path)
        lif, acc = read.nodes["lif"], read.nodes["acc"]
        assert isinstance(lif, nir.LIF)
        np.testing.assert_array_equal(lif.tau, np.full(4, 12.0))
        np.testing.assert_array_equal(lif.r, np.full(4, 2.0))
        np.testing.assert_array_equal(lif.v_leak, np.zeros(4))
        np.testing.assert_array_equal(lif.v_threshold, np.full(4, 0.8))
        assert isinstance(acc, nir.IF)
        np.testing.assert_array_equal(acc.r, np.full(3, 0.5))
        np.testing.assert_array_equal(acc.v_threshold, np.full(3, 1.5))
        assert isinstance(read.nodes["input_lif"], nir.Input)
        assert "input_acc" not in read.nodes
        assert isinstance(read.nodes["output_acc"], nir.Output)
        # The runtime delivers a spike delay + 1 steps after it was emitted.
        np.testing.assert_array_equal(read.nodes["p_ff_delay"].delay, np.full(3, 3.0))
        assert sorted(read.edges) == sorted(
            [
                ("input_lif", "lif"),
                ("lif", "output_lif"),
                ("acc", "output_acc"),
                ("lif", "p_ff_weight"),
                ("p_ff_weight", "p_ff_delay"),
                ("p_ff_delay", "acc"),
            ]
        )
        graph_metadata = json.loads(read.metadata[STUDIO_METADATA_KEY])
        assert graph_metadata == {
            "schema_version": STUDIO_NIR_EXPORT_SCHEMA_VERSION,
            "dt": 1.0,
            "duration": 30.0,
            "seed": 9,
            "time_unit": "ms",
        }

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize(
        ("second", "renamed"),
        [
            ("receiver", {}),
            ("output_pilot", {"output_pilot": "output_pilot_0"}),
            ("input_pilot", {"input_pilot": "input_pilot_0"}),
            ("feed_weight", {"feed_weight": "feed_weight_0"}),
            ("feed_delay", {"feed_delay": "feed_delay_0"}),
        ],
    )
    def test_a_population_may_have_the_name_of_a_helper_node(
        self, second: str, renamed: dict[str, str], reverse: bool, tmp_path: Path
    ) -> None:
        """The file joins what the network joins, whatever its populations are called."""
        graph = _pilot_and(second)
        if reverse:
            graph["populations"].reverse()
        exported = graph_to_nir_file(graph)
        written = _read(exported.content, tmp_path)

        def helper(name: str) -> str:
            return renamed.get(name, name)

        assert sorted(written.edges) == sorted(
            [
                (helper("input_pilot"), "pilot"),
                ("pilot", helper("output_pilot")),
                (second, f"output_{second}"),
                ("pilot", helper("feed_weight")),
                (helper("feed_weight"), helper("feed_delay")),
                (helper("feed_delay"), second),
            ]
        )
        assert {name: type(node) for name, node in written.nodes.items()} == {
            "pilot": nir.IF,
            second: nir.IF,
            helper("input_pilot"): nir.Input,
            helper("output_pilot"): nir.Output,
            f"output_{second}": nir.Output,
            helper("feed_weight"): nir.Linear,
            helper("feed_delay"): nir.Delay,
        }
        assert [note for note in exported.notes if note.startswith("node ")] == [
            f"node {name}: the name {wanted} is taken by another node"
            for wanted, name in renamed.items()
        ]
        assert any(f"input node {helper('input_pilot')} and" in note for note in exported.notes)
        back = nir_file_to_graph(_encode(written))
        assert back["origin"] == "studio"
        assert [row["id"] for row in back["graph"]["populations"]] == [
            row["id"] for row in graph["populations"]
        ]
        assert back["graph"]["projections"][0]["id"] == "feed"

    def test_a_number_that_is_taken_is_passed_over(self, tmp_path: Path) -> None:
        """Helper nodes of a population and of a projection can want one name as well."""
        graph = _pilot_and("output_pilot")
        graph["populations"] += [
            _population("output_pilot_0", "PerfectIntegratorNeuron", 1),
            _population("a_weight", "PerfectIntegratorNeuron", 1),
        ]
        graph["projections"][0]["id"] = "output_a"
        written = _read(graph_to_nir_file(graph).content, tmp_path)
        assert ("pilot", "output_pilot_1") in written.edges
        assert ("a_weight", "output_a_weight") in written.edges
        assert ("pilot", "output_a_weight_0") in written.edges
        # Every population, its output, the inputs of the three that nothing feeds, one projection.
        assert len(written.nodes) == 4 + 4 + 3 + 2

    def test_the_input_of_a_silent_population_has_a_free_name(self, tmp_path: Path) -> None:
        """A population without drive and connection gets an input node, named as NIR names it."""
        graph = _pilot_and("input_pilot")
        graph["projections"] = []
        graph["populations"][0]["drive"] = {"kind": "none"}
        exported = graph_to_nir_file(graph)
        assert sorted(_read(exported.content, tmp_path).edges) == [
            ("input_input_pilot", "input_pilot"),
            ("input_pilot", "output_input_pilot"),
            ("input_pilot_0", "pilot"),
            ("pilot", "output_pilot"),
        ]
        assert "node input_pilot_0: the name input_pilot is taken by another node" in exported.notes
        assert not any("its drive" in note for note in exported.notes)
        before = nir.NIRGraph(
            nodes={
                name: node
                for name, node in _read(exported.content, tmp_path).nodes.items()
                if not isinstance(node, nir.Input)
            },
            edges=[("input_pilot", "output_input_pilot"), ("pilot", "output_pilot")],
        )
        assert sorted(before.nodes) == sorted(_read(exported.content, tmp_path).nodes)

    def test_the_weight_is_the_connectivity_the_runtime_realises(self, tmp_path: Path) -> None:
        """The exported dense weights must equal the public runtime's realised projection."""
        graph = _network()
        weight = _read(graph_to_nir_file(graph).content, tmp_path).nodes["p_ff_weight"].weight
        projection = resolve_graph(graph).projections[0]
        indptr, indices, data, _removed = connectivity_arrays(projection, 4, 3)

        assert weight.shape == (3, 4)
        realised = {
            (int(target), source)
            for source in range(4)
            for target in indices[indptr[source] : indptr[source + 1]]
        }
        assert {tuple(map(int, pair)) for pair in zip(*np.nonzero(weight))} == {
            (target, source) for target, source in realised
        }
        assert set(np.unique(weight[weight != 0])) == set(np.unique(data))

    def test_the_notes_state_what_the_file_does_not_carry(self) -> None:
        """Export notes identify units, threshold comparisons, external drive and propagation."""
        notes = graph_to_nir_file(_network()).notes
        assert any("milliseconds" in note for note in notes)
        assert any(
            note.startswith("population lif:")
            and "v >= v_threshold, NIR LIF at v > v_threshold" in note
            for note in notes
        )
        assert any(
            "population acc: profile sc_inclusive fires at v >= v_threshold" in note
            for note in notes
        )
        assert any("constant current 0.6" in note and "input_lif" in note for note in notes)
        assert any("1-step spike propagation latency at dt = 1.0 ms" in note for note in notes)
        assert not any("initial membrane" in note for note in notes)

    def test_a_poisson_drive_and_initial_state_are_named_in_the_notes(self) -> None:
        """Export notes retain the declared Poisson drive and identify omitted initial voltage."""
        graph = _network()
        graph["populations"][0]["params"]["v"] = 0.3
        graph["populations"][1]["params"]["v"] = 0.2
        graph["populations"][1]["drive"] = {
            "kind": "poisson",
            "rate_hz": 40.0,
            "weight": 0.5,
            "seed": 4,
        }
        notes = graph_to_nir_file(graph).notes
        assert any("population lif: initial membrane 0.3 is not carried" in n for n in notes)
        assert any("population acc: initial membrane 0.2 is not carried" in n for n in notes)
        assert any("Poisson input at 40.0 Hz, weight 0.5, seed 4" in n for n in notes)

    def test_the_public_dict_carries_the_file_bytes(self) -> None:
        """The JSON projection must retain the exact NIR bytes, filename, version and notes."""
        exported = graph_to_nir_file(_network())
        public = exported.to_public_dict()
        assert public["schema_version"] == STUDIO_NIR_EXPORT_SCHEMA_VERSION
        assert public["filename"] == NIR_EXPORT_FILENAME
        assert public["media_type"] == "application/x-hdf5"
        assert public["nir_version"] == nir.version
        content_base64 = public["content_base64"]
        assert isinstance(content_base64, str)
        assert base64.b64decode(content_base64) == exported.content
        assert public["notes"] == list(exported.notes)

    def test_a_model_without_an_nir_primitive_is_refused_by_name(self) -> None:
        """Export must identify an unsupported AdEx population instead of substituting LIF."""
        graph = _network()
        graph["populations"][1]["model"] = "AdExNeuron"
        graph["populations"][1]["params"] = {}
        with pytest.raises(NIRMappingRefused, match=r"population acc: model AdExNeuron has no NIR"):
            graph_to_nir_file(graph)

    def test_a_refused_model_with_a_profile_names_the_profile(self) -> None:
        """An unsupported model refusal identifies its selected dynamics profile."""
        graph = _network()
        graph["populations"][1]["model"] = "QuadraticIFNeuron"
        graph["populations"][1]["params"] = {}
        with pytest.raises(NIRMappingRefused, match=r"QuadraticIFNeuron \(profile sc_symmetric\)"):
            graph_to_nir_file(graph)

    def test_an_invalid_graph_is_rejected_before_export(self) -> None:
        """Graph validation must refuse a non-object before writing an NIR file."""
        with pytest.raises(GraphRejected):
            graph_to_nir_file([])

    def test_a_population_without_params_drive_or_position_exports(self, tmp_path: Path) -> None:
        """An export without optional population fields records their documented defaults."""
        graph = {
            "populations": [
                {
                    "id": "bare",
                    "type": "population",
                    "label": "Bare",
                    "model": "PerfectIntegratorNeuron",
                    "count": 2,
                    "neuron_type": "excitatory",
                }
            ],
            "projections": [],
            "dt": 1.0,
        }
        read = _read(graph_to_nir_file(graph).content, tmp_path)
        metadata = json.loads(read.nodes["bare"].metadata[STUDIO_METADATA_KEY])
        assert metadata["params"] == {}
        assert metadata["drive"] == {"kind": "none"}
        assert metadata["position"] is None

    def test_without_the_nir_package_export_says_which_extra_to_install(
        self, tmp_path: Path
    ) -> None:
        """Where the NIR package is genuinely not installed, export names the extra to install."""
        python = reduced_interpreter(tmp_path / "without-nir", withheld=["nir"])

        answer = run_in_reduced_interpreter(python, _EXPORT_WITHOUT_NIR, json.dumps(_network()))

        assert answer["nir_installed"] is False
        assert answer["refused"] == "NIRMappingRefused"
        assert 'pip install "sc-neurocore[studio]"' in answer["reason"]


class TestStudioRoundTrip:
    """Reconstruct saved metadata without accepting edits to its NIR tensors."""

    def test_a_studio_file_reads_back_as_the_same_network(self) -> None:
        """Studio metadata reconstructs every population and the resolved autapse decision."""
        graph = _network()
        imported = nir_file_to_graph(_export_base64(graph))
        assert imported["origin"] == "studio"
        assert imported["notes"] == []
        expected = copy.deepcopy(graph)
        # The runtime's resolved autapse decision is written out explicitly.
        expected["projections"][0]["autapses"] = False
        assert imported["graph"] == expected

    def test_the_graph_order_and_the_seeds_derived_from_it_survive(self) -> None:
        """HDF5 lists nodes by name; the order Studio seeds from must come back."""
        graph = _network()
        graph["populations"].reverse()
        graph["populations"][0]["id"] = "zeta"
        graph["projections"][0]["target"] = "zeta"
        del graph["projections"][0]["seed"]
        graph["populations"][0]["drive"] = {"kind": "poisson", "rate_hz": 30.0, "weight": 0.2}
        graph["populations"][1]["drive"] = {"kind": "poisson", "rate_hz": 30.0, "weight": 0.2}

        imported = nir_file_to_graph(_export_base64(graph))["graph"]
        assert [p["id"] for p in imported["populations"]] == ["zeta", "lif"]
        original, rebuilt = resolve_graph(graph), resolve_graph(imported)
        assert [p.drive.seed for p in rebuilt.populations] == [
            p.drive.seed for p in original.populations
        ]
        assert rebuilt.projections[0].seed == original.projections[0].seed
        assert simulate_graph(imported)["populations"] == simulate_graph(graph)["populations"]

    def test_an_all_to_all_poisson_network_reads_back(self) -> None:
        """A round trip retains all-to-all connectivity and the explicit Poisson seed."""
        graph = _network()
        graph["populations"][1]["drive"] = {
            "kind": "poisson",
            "rate_hz": 25.0,
            "weight": 0.3,
            "seed": 8,
        }
        projection = graph["projections"][0]
        del projection["probability"]
        projection.update(rule="all_to_all", delay=0.0)
        imported = nir_file_to_graph(_export_base64(graph))["graph"]
        assert imported["populations"][1]["drive"] == graph["populations"][1]["drive"]
        assert imported["projections"][0]["rule"] == "all_to_all"
        assert "probability" not in imported["projections"][0]
        assert resolve_graph(imported) == resolve_graph(graph)

    def test_a_population_without_a_position_is_laid_out(self) -> None:
        """Imported populations with no saved position receive deterministic layout coordinates."""
        graph = _network()
        for population in graph["populations"]:
            del population["position"]
        populations = nir_file_to_graph(_export_base64(graph))["graph"]["populations"]
        assert [p["position"] for p in populations] == [{"x": 0, "y": 0}, {"x": 200, "y": 0}]

    def test_an_edited_tensor_is_refused(self, tmp_path: Path) -> None:
        """An edited time constant must not be silently replaced by the saved metadata."""
        read = _read(graph_to_nir_file(_network()).content, tmp_path)
        read.nodes["lif"].tau = np.full(4, 13.0)
        with pytest.raises(NIRMappingRefused, match="node lif does not match"):
            nir_file_to_graph(base64.b64encode(_write(read)).decode("ascii"))

    def test_a_resized_tensor_is_refused(self, tmp_path: Path) -> None:
        """NIR's own type check on reading refuses it before Studio compares."""
        read = _read(graph_to_nir_file(_network()).content, tmp_path)
        read.nodes["p_ff_delay"] = nir.Delay(
            delay=np.full(5, 3.0), metadata=read.nodes["p_ff_delay"].metadata
        )
        with pytest.raises(NIRMappingRefused, match="^the file is not a readable NIR graph$"):
            nir_file_to_graph(base64.b64encode(_write(read)).decode("ascii"))

    def test_a_replaced_primitive_is_refused(self, tmp_path: Path) -> None:
        """Replacing IF with LIF must fail the comparison with the saved Studio network."""
        read = _read(graph_to_nir_file(_network()).content, tmp_path)
        metadata = read.nodes["acc"].metadata
        read.nodes["acc"] = _lif(3)
        read.nodes["acc"].metadata = metadata
        with pytest.raises(NIRMappingRefused, match="node acc does not match"):
            nir_file_to_graph(base64.b64encode(_write(read)).decode("ascii"))

    def test_a_removed_edge_is_refused(self, tmp_path: Path) -> None:
        """An edited edge set must fail the comparison with the saved Studio network."""
        read = _read(graph_to_nir_file(_network()).content, tmp_path)
        read.edges.remove(("lif", "output_lif"))
        with pytest.raises(NIRMappingRefused, match="nodes or edges differ"):
            nir_file_to_graph(base64.b64encode(_write(read)).decode("ascii"))

    @pytest.mark.parametrize(
        ("graph_metadata", "reason"),
        [
            (
                json.dumps({"schema_version": "sc-neurocore.studio.nir-export.v0"}),
                "unknown version",
            ),
            ("{not json", "the graph: its Studio metadata is not JSON"),
            (json.dumps([1, 2]), "the graph: its Studio metadata is not an object"),
            (
                json.dumps({"schema_version": STUDIO_NIR_EXPORT_SCHEMA_VERSION, "dt": 1.0}),
                "the file's Studio metadata is missing a required field",
            ),
        ],
    )
    def test_unreadable_graph_metadata_is_refused(
        self, tmp_path: Path, graph_metadata: str, reason: str
    ) -> None:
        """Malformed graph metadata receives its authored refusal without parser diagnostics."""
        read = _read(graph_to_nir_file(_network()).content, tmp_path)
        read.metadata[STUDIO_METADATA_KEY] = graph_metadata
        with pytest.raises(NIRMappingRefused, match=reason):
            nir_file_to_graph(base64.b64encode(_write(read)).decode("ascii"))

    def test_graph_metadata_written_as_a_group_is_read(self, tmp_path: Path) -> None:
        """HDF5 stores a dict as a group; the version check still applies to it."""
        read = _read(graph_to_nir_file(_network()).content, tmp_path)
        read.metadata[STUDIO_METADATA_KEY] = {"schema_version": "other"}
        with pytest.raises(NIRMappingRefused, match="unknown version"):
            nir_file_to_graph(base64.b64encode(_write(read)).decode("ascii"))

    @pytest.mark.parametrize(
        ("node", "entry", "reason"),
        [
            ("acc", {"kind": "synapse"}, "node acc: its Studio metadata names an unknown kind"),
            (
                "acc",
                {"kind": "population"},
                "the file's Studio metadata is missing a required field",
            ),
            (
                "acc",
                {"kind": "population", "index": 1},
                "the file's Studio metadata is missing a required field",
            ),
            (
                "p_ff_weight",
                {"kind": "projection", "index": 0, "id": "p_ff"},
                "the file's Studio metadata is missing a required field",
            ),
        ],
    )
    def test_unreadable_node_metadata_is_refused(
        self, tmp_path: Path, node: str, entry: dict[str, Any], reason: str
    ) -> None:
        """Incomplete population or projection metadata receives an authored missing-field refusal."""
        read = _read(graph_to_nir_file(_network()).content, tmp_path)
        read.nodes[node].metadata[STUDIO_METADATA_KEY] = json.dumps(entry)
        with pytest.raises(NIRMappingRefused, match=reason):
            nir_file_to_graph(base64.b64encode(_write(read)).decode("ascii"))

    def test_metadata_describing_an_invalid_network_is_refused(self, tmp_path: Path) -> None:
        """A zero population count in saved metadata must be refused before tensor comparison."""
        read = _read(graph_to_nir_file(_network()).content, tmp_path)
        entry = json.loads(read.nodes["acc"].metadata[STUDIO_METADATA_KEY])
        entry["count"] = 0
        read.nodes["acc"].metadata[STUDIO_METADATA_KEY] = json.dumps(entry)
        with pytest.raises(NIRMappingRefused, match="does not validate"):
            nir_file_to_graph(base64.b64encode(_write(read)).decode("ascii"))

    def test_the_studio_network_runs_the_same_through_the_nir_bridge(self, tmp_path: Path) -> None:
        """The exported file, executed by the NIR bridge, spikes as Studio does."""
        graph = {
            "populations": [
                _population(
                    "src",
                    "PerfectIntegratorNeuron",
                    4,
                    params={"c_m": 1.0, "v_threshold": 1.0},
                    drive={"kind": "constant", "current": 0.37},
                ),
                _population(
                    "dst",
                    "PerfectIntegratorNeuron",
                    3,
                    params={"c_m": 1.0, "v_threshold": 1.0},
                ),
            ],
            "projections": [
                {
                    "id": "p",
                    "source": "src",
                    "target": "dst",
                    "weight": 0.53,
                    "delay": 2.0,
                    "rule": "random",
                    "probability": 0.7,
                    "seed": 11,
                }
            ],
            "dt": 1.0,
            "duration": 40.0,
            "seed": 5,
        }
        result = simulate_graph(graph)
        steps = result["n_steps"]
        path = tmp_path / NIR_EXPORT_FILENAME
        path.write_bytes(graph_to_nir_file(graph).content)
        outputs = from_nir(str(path), dt=1.0).run({"input_src": np.full(4, 0.37)}, steps=steps)

        for population in result["populations"]:
            studio = np.zeros((steps, population["count"]), dtype=int)
            studio[population["events"]["step"], population["events"]["neuron"]] = 1
            bridged = np.asarray(outputs[f"output_{population['id']}"]).astype(int)
            assert studio.any(), population["id"]
            np.testing.assert_array_equal(bridged, studio)


def test_a_cell_nobody_drives_stays_silent_whatever_it_is_called(tmp_path: Path) -> None:
    """Run the written file of two cells without a connection, named as a helper node is."""
    graph = _pilot_and("output_pilot")
    graph["projections"] = []
    studio = simulate_graph(graph)
    path = tmp_path / NIR_EXPORT_FILENAME
    path.write_bytes(graph_to_nir_file(graph).content)
    outputs = from_nir(str(path), dt=1.0).run({"input_pilot": np.full(1, 0.5)}, steps=48)

    assert sorted(outputs) == ["output_output_pilot", "output_pilot_0"]
    assert np.asarray(outputs["output_output_pilot"]).sum() == 0
    assert np.asarray(outputs["output_pilot_0"]).sum() == studio["n_spikes"] > 0


def _export_base64(graph: dict[str, Any]) -> str:
    return str(graph_to_nir_file(copy.deepcopy(graph)).to_public_dict()["content_base64"])


class TestForeignImport:
    """Read representable foreign graphs and refuse unsupported semantics."""

    def test_lif_and_if_populations_joined_by_linear_weights_are_read(self) -> None:
        """A foreign graph preserves uniform neuron parameters, signed weights and delay semantics."""
        content = _foreign(
            {
                "in": nir.Input(input_type={"input": np.array([2])}),
                "a": _lif(2),
                "b": _if(3, v_reset=np.full(3, 0.25)),
                "w_ab": nir.Linear(weight=np.full((3, 2), 0.7)),
                "d_ab": nir.Delay(delay=np.full(3, 4.0)),
                "w_ba": nir.Linear(weight=np.full((2, 3), -0.2)),
                "out": _output(3),
            },
            [
                ("in", "a"),
                ("a", "w_ab"),
                ("w_ab", "d_ab"),
                ("d_ab", "b"),
                ("b", "w_ba"),
                ("w_ba", "a"),
                ("b", "out"),
            ],
        )
        imported = nir_file_to_graph(content)
        assert imported["origin"] == "foreign"
        graph = imported["graph"]
        a, b = graph["populations"]
        # Foreign node names need not be Studio ids: ids are generated, names kept as labels.
        assert [(a["id"], a["label"]), (b["id"], b["label"])] == [("pop_0", "a"), ("pop_1", "b")]
        assert (a["model"], a["count"]) == ("SCLapicqueLIFNeuron", 2)
        assert a["params"] == {
            "tau": 10.0,
            "resistance": 1.5,
            "v_rest": 0.1,
            "v_threshold": 1.0,
            "v_reset": 0.0,
        }
        assert a["neuron_type"] == "excitatory"
        assert (b["model"], b["count"], b["neuron_type"]) == (
            "PerfectIntegratorNeuron",
            3,
            "inhibitory",
        )
        assert b["params"] == {"c_m": 2.0, "v_threshold": 2.0, "v_reset": 0.25}
        assert graph["projections"] == [
            {
                "id": "proj_0",
                "source": "pop_0",
                "target": "pop_1",
                "weight": 0.7,
                "delay": 4.0 - 0.1,
                "rule": "all_to_all",
            },
            {
                "id": "proj_1",
                "source": "pop_1",
                "target": "pop_0",
                "weight": -0.2,
                "delay": 0.0,
                "rule": "all_to_all",
            },
        ]
        notes = imported["notes"]
        assert any("milliseconds" in note for note in notes)
        assert (
            "a: NIR LIF fires at v > v_threshold, SCLapicqueLIFNeuron at v >= v_threshold" in notes
        )
        assert (
            "b: NIR IF fires at v > v_threshold, PerfectIntegratorNeuron at v >= v_threshold"
            in notes
        )
        assert any(note.startswith("w_ba: the Studio runtime adds a 1-step") for note in notes)
        assert "b: read as inhibitory, its outgoing weights are negative" in notes
        assert not any(note.startswith("w_ab: the Studio runtime") for note in notes)
        assert {"a: read as population pop_0", "b: read as population pop_1"} <= set(notes)
        assert {"w_ab: read as projection proj_0", "w_ba: read as projection proj_1"} <= set(notes)
        resolve_graph(graph)

    @pytest.mark.parametrize(
        ("nodes", "edges", "reason"),
        [
            (
                {"a": _lif(2, tau=np.array([10.0, 11.0]))},
                [],
                "a: tau differs between neurons",
            ),
            (
                {"a": nir.IF(r=np.array([]), v_threshold=np.array([]))},
                [],
                "a: r differs between neurons",
            ),
            (
                {
                    "a": nir.CubaLIF(
                        tau_syn=np.ones(2),
                        tau_mem=np.ones(2),
                        r=np.ones(2),
                        v_leak=np.zeros(2),
                        v_threshold=np.ones(2),
                    )
                },
                [],
                "a: CubaLIF has no Studio population or projection",
            ),
            (
                {"a": _if(2), "b": _if(2), "d": nir.Delay(delay=np.full(2, 2.0))},
                [("a", "d"), ("d", "b")],
                "a -> d: a population may feed only nir.Linear or nir.Output",
            ),
            (
                {
                    "a": _if(2),
                    "b": _if(2),
                    "w": nir.Linear(weight=np.ones((2, 2))),
                    "d": nir.Delay(delay=np.full(2, 0.05)),
                },
                [("a", "w"), ("w", "d"), ("d", "b")],
                "d: a delay of 0.05 ms is shorter than the Studio runtime's 0.1 ms",
            ),
            (
                {
                    "a": _if(2),
                    "b": _if(2),
                    "w_up": nir.Linear(weight=np.ones((2, 2))),
                    "w_down": nir.Linear(weight=np.full((2, 2), -1.0)),
                },
                [("a", "w_up"), ("w_up", "b"), ("a", "w_down"), ("w_down", "b")],
                "a: its outgoing weights have both signs",
            ),
            (
                {
                    "a": _if(2),
                    "b": _if(2),
                    "c": _if(2),
                    "w": nir.Linear(weight=np.ones((2, 2))),
                    "d": nir.Delay(delay=np.full(2, 2.0)),
                },
                [("a", "w"), ("w", "d"), ("d", "b"), ("d", "c")],
                "w: its output reaches b, c, which is not one population",
            ),
            (
                {"a": _if(2), "w": nir.Linear(weight=np.ones((2, 2))), "o": _output(2)},
                [("a", "w"), ("w", "o")],
                "w: its output reaches o, which is not one population",
            ),
            (
                {"a": _if(2), "b": _if(2), "w": nir.Linear(weight=np.eye(2))},
                [("a", "w"), ("w", "b")],
                "w: the Studio graph holds only all-to-all projections",
            ),
            (
                {"a": _if(2), "b": _if(2), "w": nir.Linear(weight=np.zeros((2, 2)))},
                [("a", "w"), ("w", "b")],
                "w: the Studio graph holds only all-to-all projections",
            ),
            (
                {"a": _if(2001)},
                [],
                "the imported network does not validate",
            ),
        ],
    )
    def test_what_the_studio_graph_cannot_hold_is_refused(
        self, nodes: dict[str, Any], edges: list[tuple[str, str]], reason: str
    ) -> None:
        """Unsupported primitives, tensors, topology and budgets fail with the stated mapping reason."""
        with pytest.raises(NIRMappingRefused, match=reason):
            nir_file_to_graph(_foreign(nodes, edges))

    @pytest.mark.parametrize("weight", [0.5, 2.0])
    def test_an_input_weight_is_refused_not_dropped(self, weight: float) -> None:
        """Two files that differ only in the input weight never import as one graph.

        The weight between ``nir.Input`` and the first population has no Studio place,
        so the file is refused by name instead of read without it.

        Parameters
        ----------
        weight : float
            The input weight the file carries.
        """
        content = _foreign(
            {
                "in": nir.Input(input_type={"input": np.array([1])}),
                "w_in": nir.Linear(weight=np.array([[weight]])),
                "a": _lif(1),
                "out": _output(1),
            },
            [("in", "w_in"), ("w_in", "a"), ("a", "out")],
        )
        with pytest.raises(
            NIRMappingRefused, match="w_in: a Linear fed by in does not join two populations"
        ):
            nir_file_to_graph(content)

    def test_a_multi_channel_input_matrix_is_refused(self) -> None:
        """A dense input matrix over several channels is refused the same way."""
        content = _foreign(
            {
                "in": nir.Input(input_type={"input": np.array([2])}),
                "w_in": nir.Linear(weight=np.array([[0.2, 0.9], [1.4, -0.3], [0.5, 0.5]])),
                "a": _lif(3),
                "out": _output(3),
            },
            [("in", "w_in"), ("w_in", "a"), ("a", "out")],
        )
        with pytest.raises(NIRMappingRefused, match="w_in: a Linear fed by in"):
            nir_file_to_graph(content)

    def test_an_input_delay_is_refused(self) -> None:
        """A delay on the input line would be lost as well, so it is refused by name."""
        content = _foreign(
            {
                "in": nir.Input(input_type={"input": np.array([1])}),
                "d_in": nir.Delay(delay=np.array([3.0])),
                "a": _lif(1),
                "out": _output(1),
            },
            [("in", "d_in"), ("d_in", "a"), ("a", "out")],
        )
        with pytest.raises(NIRMappingRefused, match="d_in: a Delay fed by in"):
            nir_file_to_graph(content)

    def test_an_input_without_a_weight_still_imports(self) -> None:
        """The control: an input that feeds a population directly reads as before."""
        imported = nir_file_to_graph(
            _foreign(
                {
                    "in": nir.Input(input_type={"input": np.array([2])}),
                    "a": _lif(2),
                    "out": _output(2),
                },
                [("in", "a"), ("a", "out")],
            )
        )
        assert [(p["label"], p["count"]) for p in imported["graph"]["populations"]] == [("a", 2)]
        assert imported["graph"]["projections"] == []


class TestUnreadableInput:
    """Refuse malformed base64, unreadable HDF5 and unrelated file contents."""

    @pytest.mark.parametrize("payload", [None, "", 12, b"abc"])
    def test_an_import_needs_base64_text(self, payload: object) -> None:
        """The file importer refuses absent, empty and non-text payloads."""
        with pytest.raises(NIRMappingRefused, match="needs the file's bytes as base64 text"):
            nir_file_to_graph(payload)

    def test_text_that_is_not_base64_is_refused(self) -> None:
        """Malformed base64 must be refused before invoking the NIR reader."""
        with pytest.raises(NIRMappingRefused, match="not valid base64"):
            nir_file_to_graph("not*base64!")

    def test_bytes_that_are_not_nir_are_refused(self) -> None:
        """Plain-text bytes must be refused by the real HDF5 reader."""
        with pytest.raises(NIRMappingRefused, match="not a readable NIR graph"):
            nir_file_to_graph(base64.b64encode(b"plain text, not HDF5").decode("ascii"))

    def test_an_hdf5_file_that_is_not_nir_is_refused(self, tmp_path: Path) -> None:
        """An unrelated HDF5 dataset must not be accepted as a neuron graph."""
        import h5py

        path = tmp_path / "other.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("values", data=np.arange(3))
        with pytest.raises(NIRMappingRefused, match="not a readable NIR graph"):
            nir_file_to_graph(base64.b64encode(path.read_bytes()).decode("ascii"))
