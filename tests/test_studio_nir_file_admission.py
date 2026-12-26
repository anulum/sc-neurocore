# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — which NIR files Studio reads

"""Send real NIR files that do not hold their own values to both readers of Studio."""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import nir
import numpy as np
import pytest
from starlette.testclient import TestClient

from sc_neurocore.nir_bridge.refusals import NirRefusal
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.network_graph import create_population
from sc_neurocore.studio.network_nir import (
    MAX_NIR_EXPORT_WEIGHTS,
    STUDIO_METADATA_KEY,
    NIRMappingRefused,
    decode_nir_upload,
    graph_to_nir_file,
    nir_file_to_graph,
)
from sc_neurocore.studio.nir_compile import (
    MAX_NIR_CONTENT_BYTES,
    MAX_NIR_UPLOAD_BYTES,
    compile_nir_file_bytes,
)
from sc_neurocore.studio.platform import StudioRuntimeSettings
from tests import nir_file_support as files

ELSEWHERE = [
    files.external_link,
    files.external_version,
    files.external_graph,
    files.external_storage,
    files.virtual_weight,
    files.soft_link,
]
INCOMPLETE = [
    files.loop,
    files.shared_group,
    files.nested_graph_twice,
    files.short_chunk,
    files.cut_gzip_read_as_values,
    files.double_gzip,
]
TOO_LARGE = [
    files.stated_values,
    files.wrapping_shape,
    files.tiny_chunks,
    files.oversized_chunk,
    files.wide_items,
    files.repeated_text,
    files.overlong_text,
]


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Serve Studio with its jobs and its log below the folder of the test."""
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"), audit_log_path=str(tmp_path / "audit.jsonl")
    )
    with TestClient(
        create_app(settings),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as http:
        yield http


def _names(change: Any) -> str:
    """Return the name of a change of a file for the report."""
    return next(name for name, value in vars(files).items() if value is change)


def _base64(content: bytes) -> str:
    return base64.b64encode(content).decode("ascii")


def _import(client: TestClient, content: bytes) -> Any:
    return client.post("/api/graph/import-nir", json={"content_base64": _base64(content)})


def _compile(client: TestClient, content: bytes) -> Any:
    return client.post(
        "/api/nir/compile", content=content, headers={"Content-Type": "application/octet-stream"}
    )


def _assert_nothing_foreign(text: str, folder: Path) -> None:
    """No value, version or name of the file next to the graph is in an answer."""
    foreign = [*(str(value) for value in files.FOREIGN.flat), "foreign", str(folder)]
    assert [item for item in foreign if item in text] == []


def test_the_graph_that_the_changes_start_from_is_read_by_both_routes(
    client: TestClient, tmp_path: Path
) -> None:
    """Without a change the file is imported and compiled."""
    content = files.write_graph(tmp_path / "graph.nir").read_bytes()
    imported = _import(client, content)
    assert imported.status_code == 200
    assert [item["weight"] for item in imported.json()["graph"]["projections"]] == [0.5]
    compiled = _compile(client, content)
    assert compiled.status_code == 200
    assert compiled.json()["total_synapses"] == 4


@pytest.mark.parametrize("change", [*ELSEWHERE, *INCOMPLETE, *TOO_LARGE], ids=_names)
def test_the_importer_refuses_the_file_with_the_reason(tmp_path: Path, change: Any) -> None:
    """The reason is authored and holds nothing from outside the file."""
    content = files.changed_graph(tmp_path / "graph.nir", change).read_bytes()
    with pytest.raises(NIRMappingRefused, match="this NIR file") as refusal:
        nir_file_to_graph(_base64(content))
    _assert_nothing_foreign(str(refusal.value), tmp_path)


@pytest.mark.parametrize("change", [*ELSEWHERE, files.short_chunk, files.stated_values], ids=_names)
def test_the_import_route_answers_with_the_reason(
    client: TestClient, tmp_path: Path, change: Any
) -> None:
    """The reason of the worker process arrives, and nothing from outside the file."""
    content = files.changed_graph(tmp_path / "graph.nir", change).read_bytes()
    response = _import(client, content)
    assert response.status_code == 422
    reason = response.json()["detail"]["reason"]
    assert "this NIR file" in reason
    _assert_nothing_foreign(response.text, tmp_path)


@pytest.mark.parametrize("change", [*ELSEWHERE, *INCOMPLETE, *TOO_LARGE], ids=_names)
def test_the_compiler_refuses_the_file_before_it_reads_a_value(tmp_path: Path, change: Any) -> None:
    """The refusal of the compiler names no file and no value from outside either."""
    content = files.changed_graph(tmp_path / "graph.nir", change).read_bytes()
    with pytest.raises(NirRefusal, match="this NIR file") as refusal:
        compile_nir_file_bytes(content)
    _assert_nothing_foreign(str(refusal.value), tmp_path)


@pytest.mark.parametrize("change", ELSEWHERE, ids=_names)
def test_the_compile_route_returns_nothing_from_another_file(
    client: TestClient, tmp_path: Path, change: Any
) -> None:
    """The route answers with the reason alone, without a weight or a version."""
    content = files.changed_graph(tmp_path / "graph.nir", change).read_bytes()
    response = _compile(client, content)
    assert response.status_code == 422
    assert list(response.json()["detail"]) == ["reason"]
    assert "this NIR file" in response.json()["detail"]["reason"]
    _assert_nothing_foreign(response.text, tmp_path)


@pytest.mark.parametrize("kind", ["Conv1d", "Conv2d", "SumPool2d", "AvgPool2d"])
def test_an_operator_that_is_large_as_a_matrix_is_not_compiled(tmp_path: Path, kind: str) -> None:
    """The refusal comes from the sizes, before the matrix takes memory."""
    path = tmp_path / "wide.nir"
    nir.write(path, files.wide_graph(kind))
    with pytest.raises(NirRefusal, match="^node 'wide' becomes .* may hold 1048576 more$"):
        compile_nir_file_bytes(path.read_bytes())


def test_groups_too_deep_for_the_reader_are_refused(client: TestClient, tmp_path: Path) -> None:
    """The reader of NIR calls itself for every group; the answer says that it cannot."""
    path = files.write_graph(tmp_path / "graph.nir")
    with h5py.File(path, "a") as handle:
        group = handle.create_group("node/metadata")
        for _ in range(1200):
            group = group.create_group("n")
    with pytest.raises(NIRMappingRefused, match="^the file is not a readable NIR graph$"):
        nir_file_to_graph(_base64(path.read_bytes()))


def test_an_import_has_the_size_limit_of_a_compile_upload() -> None:
    """The limit of the request body can be set higher, the limit of the file cannot."""
    signature = b"\x89HDF\r\n\x1a\n"
    content = signature + bytes(MAX_NIR_UPLOAD_BYTES - len(signature))
    with pytest.raises(NIRMappingRefused, match="^the file is not a readable NIR graph$"):
        nir_file_to_graph(_base64(content))
    with pytest.raises(NIRMappingRefused, match=f"larger than {MAX_NIR_UPLOAD_BYTES} bytes$"):
        nir_file_to_graph(_base64(content + b"\0"))
    higher = 2 * MAX_NIR_UPLOAD_BYTES
    assert decode_nir_upload(_base64(content), max_bytes=higher) == content
    with pytest.raises(NIRMappingRefused, match=f"larger than {MAX_NIR_UPLOAD_BYTES} bytes$"):
        decode_nir_upload(_base64(content + b"\0"), max_bytes=higher)


@pytest.mark.parametrize("extra", ["!", "\n"])
def test_a_character_that_is_not_base64_is_not_skipped(tmp_path: Path, extra: str) -> None:
    """The text of a good file is refused with one character too many, not read without it."""
    text = _base64(files.write_graph(tmp_path / "graph.nir").read_bytes())
    assert decode_nir_upload(text).startswith(b"\x89HDF")
    with pytest.raises(NIRMappingRefused, match="^the NIR import is not valid base64$"):
        decode_nir_upload(text[:8] + extra + text[8:])


def _full_network(projections: int) -> dict[str, Any]:
    """Return 2,000 neurons with every pair joined by each projection."""
    population = create_population(count=2000)
    population |= {"id": "a", "drive": {"kind": "constant", "current": 1.0}}
    joined = {"source": "a", "target": "a", "weight": 0.1, "rule": "all_to_all", "autapses": True}
    return {
        "populations": [population],
        "projections": [joined | {"id": f"p{index}"} for index in range(projections)],
        "duration": 10.0,
    }


def test_the_largest_export_can_be_read_back() -> None:
    """An export at the limit of the weights stays inside the limit of a file."""
    graph = _full_network(2)
    assert MAX_NIR_EXPORT_WEIGHTS == 2 * 2000**2
    assert 2 * MAX_NIR_EXPORT_WEIGHTS * 8 <= MAX_NIR_CONTENT_BYTES
    result = nir_file_to_graph(_base64(graph_to_nir_file(graph).content))
    assert [item["weight"] for item in result["graph"]["projections"]] == [0.1, 0.1]


def test_an_export_above_the_limit_is_refused(client: TestClient) -> None:
    """Three full projections become twelve million weights, which are not built."""
    response = client.post("/api/graph/export-nir", json=_full_network(3))
    assert response.status_code == 422
    assert response.json()["detail"]["reason"] == (
        "the projections become 12000000 weights, because NIR stores one for every pair of "
        "neurons; at most 8000000 are written or read here"
    )


def test_metadata_cannot_describe_a_larger_network_than_an_export(client: TestClient) -> None:
    """The network in the metadata of a file is rebuilt only up to the same limit."""
    population = create_population(count=1) | {"id": "a"}
    population["drive"] = {"kind": "constant", "current": 1.0}
    content = graph_to_nir_file(
        {"populations": [population], "projections": [], "duration": 10.0}
    ).content
    exported = nir.read(io.BytesIO(content))
    entry = json.loads(exported.nodes["a"].metadata[STUDIO_METADATA_KEY])
    exported.nodes["a"].metadata[STUDIO_METADATA_KEY] = json.dumps(entry | {"count": 2000})
    joined = {
        "kind": "projection",
        "source": "a",
        "target": "a",
        "weight": 0.1,
        "rule": "all_to_all",
        "probability": None,
        "seed": 1,
        "autapses": True,
        "delay": 0.0,
    }
    for index in range(3):
        node = nir.Scale(scale=np.ones(1))
        node.metadata[STUDIO_METADATA_KEY] = json.dumps(
            joined | {"index": index, "id": f"p{index}"}
        )
        exported.nodes[f"p{index}"] = node
    changed = io.BytesIO()
    nir.write(changed, exported)
    response = _import(client, changed.getvalue())
    assert response.status_code == 422
    assert response.json()["detail"]["reason"].startswith("the projections become 12000000 weights")
