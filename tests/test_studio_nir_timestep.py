# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One timestep of a NIR file in Studio, the bridge and the compiler

"""Run one network from its file in Studio, in the NIR bridge and through the compiler.

Every reader takes the timestep that the file states. The files are real HDF5 files of
Studio, of the bridge and of the NIR package, and the tests compare spikes and circuits.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import nir
import numpy as np
import pytest
from starlette.testclient import TestClient

from sc_neurocore.ir.scnir_convert import SCNIRConversionConfig, export_scnir_from_nir
from sc_neurocore.nir_bridge import from_nir, to_nir
from sc_neurocore.nir_bridge.execution_metadata import (
    EXECUTION_METADATA_KEY,
    STUDIO_METADATA_KEY,
    write_execution_metadata,
)
from sc_neurocore.nir_bridge.refusals import NirRefusal
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.network_graph import simulate_graph
from sc_neurocore.studio.network_nir import NIRMappingRefused, graph_to_nir_file, nir_file_to_graph
from sc_neurocore.studio.nir_compile import compile_nir_file_bytes, compile_nir_graph
from tests.cli_test_support import run_cli

STEPS = 48
#: Current that lifts the first cell by 0.625 in a step, whatever the step is.
LIFT = 0.625


def _cell(name: str, drive: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": name,
        "type": "population",
        "label": name,
        "model": "PerfectIntegratorNeuron",
        "count": 1,
        "neuron_type": "excitatory",
        "params": {"c_m": 1.0, "v_threshold": 0.875},
        "drive": drive,
        "position": {"x": 0, "y": 0},
    }


def _studio_graph(dt: float) -> dict[str, Any]:
    """Build a driven cell that makes a second one fire three steps later, at any timestep."""
    return {
        "populations": [
            _cell("first", {"kind": "constant", "current": LIFT / dt}),
            _cell("second", {"kind": "none"}),
        ],
        "projections": [
            {
                "id": "feed",
                "source": "first",
                "target": "second",
                "weight": 1.0 / dt,
                "delay": 2 * dt,
                "rule": "all_to_all",
            }
        ],
        "dt": dt,
        "duration": STEPS * dt,
    }


def _native_graph(dt: float) -> Any:
    """Build the same network as another tool would, without any metadata."""
    return nir.NIRGraph(
        nodes={
            "drive": nir.Input(input_type={"input": np.array([1])}),
            "first": nir.IF(r=np.ones(1), v_threshold=np.array([0.875])),
            "weight": nir.Linear(weight=np.array([[1.0 / dt]])),
            "delay": nir.Delay(delay=np.array([3 * dt])),
            "second": nir.IF(r=np.ones(1), v_threshold=np.array([0.875])),
            "spikes": nir.Output(output_type={"output": np.array([1])}),
        },
        edges=[
            ("drive", "first"),
            ("first", "weight"),
            ("weight", "delay"),
            ("delay", "second"),
            ("second", "spikes"),
        ],
    )


def _written(graph: Any, path: Path) -> bytes:
    nir.write(path, graph)
    return path.read_bytes()


def _studio_file(dt: float, path: Path, *, before: bool) -> bytes:
    """Export the network, on request as Studio did before it wrote execution metadata."""
    content = graph_to_nir_file(_studio_graph(dt)).content
    if not before:
        path.write_bytes(content)
        return content
    source = path.with_suffix(".export.nir")
    source.write_bytes(content)
    graph = nir.read(source)
    del graph.metadata[EXECUTION_METADATA_KEY]
    assert list(graph.metadata) == [STUDIO_METADATA_KEY]
    return _written(graph, path)


def _steps_of(studio: dict[str, Any], population: int) -> list[int]:
    return [int(step) for step in studio["populations"][population]["events"]["step"]]


def _fired(output: Any) -> list[int]:
    return [int(step) for step in np.nonzero(np.asarray(output).reshape(STEPS))[0]]


def _base64(content: bytes) -> str:
    return base64.b64encode(content).decode("ascii")


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Serve the production router with the supported loopback security profile."""
    with TestClient(
        create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as http:
        yield http


@pytest.mark.parametrize("before", [False, True], ids=["now", "before"])
@pytest.mark.parametrize("dt", [0.5, 1.0, 0.25])
def test_the_bridge_runs_a_studio_file_at_its_own_step(
    dt: float, before: bool, tmp_path: Path
) -> None:
    """Without an option, the bridge fires at the steps at which Studio fires."""
    path = tmp_path / "network.nir"
    _studio_file(dt, path, before=before)
    studio = simulate_graph(_studio_graph(dt))
    assert studio["n_steps"] == STEPS
    network = from_nir(path)
    outputs = network.run({"input_first": np.full(1, LIFT / dt)}, steps=STEPS)

    assert network.dt == dt and network.reset_mode == "reset"
    assert network.interchange_notes == []
    # Two lifts of 0.625 pass 0.875, so the first cell fires at every second step from step 1.
    assert _steps_of(studio, 0) == _fired(outputs["output_first"]) == list(range(1, STEPS, 2))
    assert _steps_of(studio, 1) == _fired(outputs["output_second"]) == list(range(4, STEPS, 2))


def test_an_option_that_contradicts_a_studio_file_is_refused(tmp_path: Path) -> None:
    """A step given by the caller confirms the one of the file or is refused."""
    path = tmp_path / "network.nir"
    _studio_file(0.5, path, before=True)
    assert from_nir(path, dt=0.5, reset_mode="reset").dt == 0.5
    for option in ({"dt": 1.0}, {"reset_mode": "subtract"}):
        with pytest.raises(NirRefusal, match="conflict with recorded execution settings"):
            from_nir(path, **option)


@pytest.mark.parametrize("writer", ["studio", "studio-before", "bridge"])
def test_a_circuit_is_compiled_for_the_step_of_its_file(writer: str, tmp_path: Path) -> None:
    """The circuit is the one of the stated step, and the result names that step."""
    path = tmp_path / "network.nir"
    if writer == "bridge":
        to_nir(from_nir(_native_graph(0.5), dt=0.5), path)
        content = path.read_bytes()
    else:
        content = _studio_file(0.5, path, before=writer == "studio-before")
    compiled = compile_nir_file_bytes(content)
    bare = nir.read(path)
    bare.metadata = {}
    at_its_step, at_one = (compile_nir_graph(bare, dt=dt) for dt in (0.5, 1.0))

    assert compiled["dt"] == 0.5
    circuit = ("top_module", "neuron_modules", "weight_rom", "source_modules")
    assert {name: compiled[name] for name in circuit} == {
        name: at_its_step[name] for name in circuit
    }
    assert any(compiled[name] != at_one[name] for name in circuit)
    assert compiled["interchange_notes"] == []


def test_a_graph_in_memory_is_compiled_for_the_step_that_it_records(tmp_path: Path) -> None:
    """Without ``dt`` nothing is imposed on the graph, and another step than its own is refused."""
    path = tmp_path / "network.nir"
    _studio_file(0.5, path, before=False)
    assert compile_nir_graph(nir.read(path))["dt"] == 0.5
    with pytest.raises(NirRefusal, match="conflict with recorded execution settings"):
        compile_nir_graph(nir.read(path), dt=1.0)


def test_a_file_without_a_step_is_compiled_for_one_time_unit_and_says_so(tmp_path: Path) -> None:
    """The default is unchanged, and the result states it as an assumption."""
    compiled = compile_nir_file_bytes(_written(_native_graph(1.0), tmp_path / "network.nir"))
    assert compiled["dt"] == 1.0
    assert [note["kind"] for note in compiled["interchange_notes"]] == ["assumed", "assumed"]
    assert "dt=1.0" in compiled["interchange_notes"][0]["detail"]


def test_the_compile_route_takes_a_file_with_another_step(
    client: TestClient, tmp_path: Path
) -> None:
    """A file of the bridge with a step of 0.5 is compiled and answered with that step."""
    path = tmp_path / "network.nir"
    to_nir(from_nir(_native_graph(0.5), dt=0.5), path)
    response = client.post(
        "/api/nir/compile",
        content=path.read_bytes(),
        headers={"Content-Type": "application/octet-stream"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["dt"] == 0.5


@pytest.mark.parametrize("dt", [0.1, 0.5, 1.0])
def test_studio_reads_a_file_of_the_bridge_at_its_step(dt: float, tmp_path: Path) -> None:
    """The imported network fires at the steps at which the bridge fires."""
    path = tmp_path / "network.nir"
    network = from_nir(_native_graph(dt), dt=dt)
    to_nir(network, path)
    imported = nir_file_to_graph(_base64(path.read_bytes()))
    graph = imported["graph"]

    assert imported["origin"] == "foreign"
    assert graph["dt"] == dt
    # One step of the delay is the propagation of the Studio runtime.
    assert graph["projections"][0]["delay"] == pytest.approx(2 * dt)
    assert (
        f"the graph takes the timestep the file states, {dt!r}, in milliseconds"
        in (imported["notes"])
    )
    graph["duration"] = STEPS * dt
    graph["populations"][0]["drive"] = {"kind": "constant", "current": LIFT / dt}
    studio = simulate_graph(graph)
    outputs = network.run({"drive": np.full(1, LIFT / dt)}, steps=STEPS)
    assert _steps_of(studio, 1) == _fired(outputs["spikes"]) == list(range(4, STEPS, 2))


@pytest.mark.parametrize("dt", [0.01, 0.1, 0.7, 0.9])
@pytest.mark.parametrize("steps", [1, 3, 7])
def test_a_delay_in_single_precision_keeps_its_steps(dt: float, steps: int, tmp_path: Path) -> None:
    """Many tools write 32-bit numbers, which lie a little beside the multiple of the step."""
    graph = _native_graph(dt)
    graph.nodes["delay"] = nir.Delay(delay=np.array([steps * dt], dtype=np.float32))
    graph.metadata = write_execution_metadata({}, dt=dt, reset_mode="reset")
    imported = nir_file_to_graph(_base64(_written(graph, tmp_path / "network.nir")))["graph"]
    assert imported["projections"][0]["delay"] == pytest.approx((steps - 1) * dt)
    assert simulate_graph(imported)["dt"] == dt


@pytest.mark.parametrize("share", [0.5, 0.999999, 1.5])
def test_a_delay_between_two_steps_is_refused(share: float, tmp_path: Path) -> None:
    """More than the rounding of 32 bits is no rounding."""
    graph = _native_graph(0.1)
    graph.nodes["delay"] = nir.Delay(delay=np.array([share * 0.1]))
    graph.metadata = write_execution_metadata({}, dt=0.1, reset_mode="reset")
    content = _base64(_written(graph, tmp_path / "network.nir"))
    with pytest.raises(NIRMappingRefused, match="shorter than the Studio|not a whole number"):
        nir_file_to_graph(content)


def test_a_file_without_a_step_takes_the_default_and_a_note_says_so(tmp_path: Path) -> None:
    """The graph keeps the default of Studio where the file leaves the step open."""
    imported = nir_file_to_graph(_base64(_written(_native_graph(1.0), tmp_path / "network.nir")))
    assert (imported["graph"]["dt"], imported["graph"]["duration"]) == (0.1, 200.0)
    assert (
        "the file states no timestep; the graph takes the Studio's default, 0.1 ms"
        in (imported["notes"])
    )


@pytest.mark.parametrize(
    ("dt", "duration"), [(0.001, 2.0), (0.1, 200.0), (2.0, 200.0), (250.0, 250.0)]
)
def test_a_small_step_needs_no_more_steps_than_the_default(
    dt: float, duration: float, tmp_path: Path
) -> None:
    """The duration, which no file states, follows a step below the default."""
    path = tmp_path / "network.nir"
    to_nir(from_nir(_native_graph(dt), dt=dt), path)
    graph = nir_file_to_graph(_base64(path.read_bytes()))["graph"]
    assert graph["duration"] == pytest.approx(duration)
    assert simulate_graph(graph)["n_steps"] == round(duration / dt)


@pytest.mark.parametrize("mode", ["subtract", "snntorch-subtract"])
def test_studio_refuses_reset_by_subtraction_by_name(
    mode: str, client: TestClient, tmp_path: Path
) -> None:
    """A population resets to a potential, so such a file is refused and not read as another."""
    path = tmp_path / "network.nir"
    to_nir(from_nir(_native_graph(1.0), dt=1.0, reset_mode=mode), path)
    response = client.post(
        "/api/graph/import-nir", json={"content_base64": _base64(path.read_bytes())}
    )
    assert response.status_code == 422
    assert response.json()["detail"]["reason"].startswith(f"the file states the reset mode {mode}:")


def test_studio_refuses_settings_that_it_cannot_read(tmp_path: Path) -> None:
    """A malformed statement of a step is no reason to take the default."""
    graph = _native_graph(1.0)
    graph.metadata = {EXECUTION_METADATA_KEY: "{"}
    content = _written(graph, tmp_path / "network.nir")
    with pytest.raises(NIRMappingRefused, match="^NIR execution metadata is not readable JSON$"):
        nir_file_to_graph(_base64(content))


@pytest.mark.parametrize("before", [False, True], ids=["now", "before"])
def test_studio_reads_its_own_files_of_both_kinds(before: bool, tmp_path: Path) -> None:
    """A file from before the execution metadata gives the same graph as one of today."""
    graph = _studio_graph(0.5)
    imported = nir_file_to_graph(
        _base64(_studio_file(0.5, tmp_path / "network.nir", before=before))
    )
    assert imported["origin"] == "studio"
    assert (imported["graph"]["dt"], imported["graph"]["duration"]) == (0.5, STEPS * 0.5)
    assert simulate_graph(imported["graph"])["n_spikes"] == simulate_graph(graph)["n_spikes"] > 0


@pytest.mark.parametrize("change", [{"dt": 1.0}, {"reset_mode": "subtract"}])
def test_a_studio_file_with_two_statements_is_refused(
    change: dict[str, Any], tmp_path: Path
) -> None:
    """Studio does not choose between its own metadata and other execution settings."""
    path = tmp_path / "network.nir"
    _studio_file(0.5, path, before=False)
    graph = nir.read(path)
    settings: dict[str, Any] = {"dt": 0.5, "reset_mode": "reset", **change}
    graph.metadata = write_execution_metadata(graph.metadata, **settings)
    with pytest.raises(NIRMappingRefused, match="the timestep or the reset in the file's"):
        nir_file_to_graph(_base64(_written(graph, path)))


def test_the_metadata_export_keeps_the_step_of_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A delay of three steps stays three steps, from Python and from the command line."""
    path, output = tmp_path / "network.nir", tmp_path / "network.scnir.json"
    _studio_file(0.5, path, before=False)
    config = SCNIRConversionConfig(bitstream_length=256)
    document = export_scnir_from_nir(path, output_path=output, config=config, dt=None)
    from_python = json.loads(output.read_text(encoding="utf-8"))
    assert document == export_scnir_from_nir(path, output_path=output, config=config, dt=0.5)
    with pytest.raises(ValueError, match="conflict with recorded execution settings"):
        export_scnir_from_nir(path, output_path=output, config=config)

    assert run_cli("scnir", "export", str(path), "--output", str(output)) == 0
    assert "SC-NIR exported" in capsys.readouterr().out
    assert json.loads(output.read_text(encoding="utf-8")) == from_python
    assert run_cli("scnir", "export", str(path), "--output", str(output), "--dt", "1") == 1
    assert "conflict with recorded execution settings" in capsys.readouterr().out
