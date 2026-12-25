# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Security tests for Studio NIR compile isolation and synthesis tool caching

"""Verify isolated NIR HDF5 compilation, upload validation, tool-status caching and estimate bounds."""

from __future__ import annotations

import base64
import json
import shutil
import sys
import threading
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

import nir
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.nir_compile import compile_nir_file_bytes, compile_nir_graph
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs import StudioJobContext
from sc_neurocore.studio.platform.nir_compile_process import run_nir_compile_process_task
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter


def _two_layer_nir_bytes(tmp_path: Path) -> bytes:
    """Write and read back a minimal valid two-layer NIR HDF5 graph."""
    rng = np.random.default_rng(0)
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "fc1": nir.Affine(weight=rng.normal(size=(3, 2)), bias=np.zeros(3)),
            "lif1": nir.LIF(
                tau=np.full(3, 10.0), r=np.ones(3), v_leak=np.zeros(3), v_threshold=np.ones(3)
            ),
            "output": nir.Output(output_type={"output": np.array([3])}),
        },
        edges=[("input", "fc1"), ("fc1", "lif1"), ("lif1", "output")],
    )
    path = tmp_path / "model.nir"
    nir.write(str(path), graph)
    return path.read_bytes()


def _client(tmp_path: Path) -> TestClient:
    """Create a Studio test client backed by isolated temp job and audit paths."""
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
    )
    return TestClient(
        create_app(settings),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    )


@pytest.mark.parametrize(
    "bad_module",
    [
        "",
        "123bad",
        "bad; initial $finish;//",
        "bad\nendmodule",
        "bad name",
        "a" * 129,
    ],
)
def test_nir_compile_rejects_invalid_module_name(tmp_path: Path, bad_module: str) -> None:
    """Invalid Verilog identifiers must be refused at both direct and HTTP NIR compile boundaries."""
    data = _two_layer_nir_bytes(tmp_path)
    with pytest.raises(ValueError, match="module_name"):
        compile_nir_file_bytes(data, module_name=bad_module)

    response = _client(tmp_path).post(
        "/api/nir/compile",
        params={"module_name": bad_module},
        content=data,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert response.status_code == 422


def test_nir_compile_rejects_non_hdf5_and_oversized_payloads(tmp_path: Path) -> None:
    """Uploads without the HDF5 signature or above the byte limit must fail before libhdf5."""
    with pytest.raises(ValueError, match="HDF5"):
        compile_nir_file_bytes(b"NOT_AN_HDF5_FILE_PAYLOAD")

    oversized = b"\x89HDF\r\n\x1a\n" + (b"\x00" * (10 * 1024 * 1024))
    with pytest.raises(ValueError, match="size|limit|bytes"):
        compile_nir_file_bytes(oversized)

    client = _client(tmp_path)
    bad_magic = client.post(
        "/api/nir/compile",
        content=b"NOT_AN_HDF5_FILE_PAYLOAD",
        headers={"Content-Type": "application/octet-stream"},
    )
    assert bad_magic.status_code == 422

    bad_source = client.post(
        "/api/nir/compile",
        params={"source_kind": "invalid_rng"},
        content=_two_layer_nir_bytes(tmp_path),
        headers={"Content-Type": "application/octet-stream"},
    )
    assert bad_source.status_code == 422


_WITHOUT_NIR = """
import base64, json, sys
from pathlib import Path
from starlette.testclient import TestClient
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.nir_compile import compile_nir_file_bytes
from sc_neurocore.studio.platform import StudioRuntimeSettings

raw, root = Path(sys.argv[1]).read_bytes(), Path(sys.argv[2])
settings = StudioRuntimeSettings(job_root_path=str(root / "jobs"), audit_log_path=str(root / "audit"))
with TestClient(
    create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
) as client:
    capability = "/api/studio/capabilities/studio."
    answer = {
        "nir": client.get(capability + "nir").json(),
        "canvas": client.get(capability + "network_canvas").json()["healthy"],
        "before": client.get("/api/studio/jobs").json(),
    }
    replies = [
        client.post("/api/graph/export-nir", json={"populations": [], "projections": []}),
        client.post(
            "/api/graph/import-nir", json={"content_base64": base64.b64encode(raw).decode()}
        ),
        client.post("/api/nir/compile", content=raw),
    ]
    answer["replies"] = [[reply.status_code, reply.json()] for reply in replies]
    answer["after"] = client.get("/api/studio/jobs").json()
    answer["health"] = client.get("/api/health").json()
try:
    compile_nir_file_bytes(raw)
except RuntimeError as refused:
    answer["worker"] = str(refused)
print(json.dumps(answer))
"""


def test_nir_routes_refuse_a_missing_runtime_before_job_admission(tmp_path: Path) -> None:
    """Exercise the actual routes in an environment where NIR was never installed."""
    data_path = tmp_path / "net.nir"
    data_path.write_bytes(_two_layer_nir_bytes(tmp_path))
    python = reduced_interpreter(tmp_path / "plain", withheld=["nir"])

    answer = run_in_reduced_interpreter(python, _WITHOUT_NIR, str(data_path), str(tmp_path))

    reason = 'NIR support is unavailable. Install it with pip install "sc-neurocore[studio]".'
    refusal = {"detail": {"code": "nir_dependency_unavailable", "reason": reason}}
    assert (answer["nir"]["status"], answer["nir"]["healthy"]) == ("unavailable", False)
    assert answer["nir"]["requirements"] == [{"name": "nir", "available": False, "detail": reason}]
    assert answer["canvas"] is True
    assert answer["replies"] == [[422, refusal]] * 3
    assert answer["after"] == answer["before"]
    assert answer["health"] == {"status": "ok"}
    assert answer["worker"] == reason
    assert not list((tmp_path / "jobs").rglob("compiler/nir-result.json"))


def test_nir_worker_processing_failure_keeps_the_generic_http_500(tmp_path: Path) -> None:
    """Keep failed HDF5 parsing in the compiler job failure contract."""
    path = tmp_path / "non-nir.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("observed_voltage", data=[0.0, 1.0])
    response = _client(tmp_path).post(
        "/api/nir/compile",
        content=path.read_bytes(),
        headers={"Content-Type": "application/octet-stream"},
    )
    assert response.status_code == 500
    assert (
        response.json()["detail"].items()
        >= {
            "error": "studio_job_failed",
            "message": "Studio job failed.",
        }.items()
    )


def test_api_nir_compile_executes_in_isolated_worker_process(tmp_path: Path) -> None:
    """``POST /api/nir/compile`` must offload HDF5 parsing to an isolated Studio process job."""
    client = _client(tmp_path)
    data = _two_layer_nir_bytes(tmp_path)

    response = client.post(
        "/api/nir/compile",
        params={"module_name": "isolated_nir_net", "source_kind": "sobol"},
        content=data,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["module_name"] == "isolated_nir_net"
    assert "module isolated_nir_net" in body["top_module"]

    (job,) = client.get("/api/studio/jobs").json()["jobs"]
    assert (job["kind"], job["owner"], job["status"]) == (
        "compiler",
        "studio-nir-compiler",
        "completed",
    )
    (artifact,) = (tmp_path / "jobs").rglob("compiler/nir-result.json")
    assert json.loads(artifact.read_bytes()) == body


_TOOL_ARRIVES = """
import json, os, sys
from pathlib import Path
from starlette.testclient import TestClient
from sc_neurocore.studio.api.synthesis import clear_tools_status_cache
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings

tool, folder, root = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
settings = StudioRuntimeSettings(job_root_path=str(root / "jobs"), audit_log_path=str(root / "audit"))
seen = []
with TestClient(
    create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
) as client:
    def look():
        seen.append(client.get("/api/synth/tools-status").json()["yosys"]["available"])

    look()
    (folder / "yosys").symlink_to(tool)
    look()
    clear_tools_status_cache()
    look()
    os.environ["PATH"] = str(root)
    look()
print(json.dumps({"seen": seen}))
"""


@pytest.mark.skipif(shutil.which("yosys") is None, reason="yosys not installed")
def test_the_tool_list_is_kept_until_it_is_cleared_or_the_path_changes(tmp_path: Path) -> None:
    """A tool that arrives on the same search path shows after the list was cleared."""
    tool = shutil.which("yosys")
    assert tool is not None
    folder = tmp_path / "tools"
    folder.mkdir()

    answer = run_in_reduced_interpreter(
        Path(sys.executable),
        _TOOL_ARRIVES,
        tool,
        str(folder),
        str(tmp_path),
        environment={"PATH": str(folder)},
    )

    assert answer == {"seen": [False, False, True, False]}


@pytest.mark.parametrize(
    "payload",
    [
        {"ir_op_count": True, "target": "ice40"},
        {"ir_op_count": False, "target": "ice40"},
        {"ir_op_count": 100_000_000, "target": "ice40"},
        {"ir_op_count": 10, "target": "not_a_real_target"},
    ],
)
def test_synth_estimate_rejects_booleans_oversized_counts_and_unknown_targets(
    tmp_path: Path, payload: dict[str, Any]
) -> None:
    """``POST /api/synth/estimate`` must reject boolean counts, huge counts and unknown targets."""
    response = _client(tmp_path).post("/api/synth/estimate", json=payload)
    assert response.status_code == 422


def test_nir_compile_graph_and_process_task_validation(tmp_path: Path) -> None:
    """Direct ``compile_nir_graph`` and ``run_nir_compile_process_task`` validate all inputs."""
    rng = np.random.default_rng(1)
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "fc1": nir.Affine(weight=rng.normal(size=(3, 2)), bias=np.zeros(3)),
            "lif1": nir.LIF(
                tau=np.full(3, 10.0), r=np.ones(3), v_leak=np.zeros(3), v_threshold=np.ones(3)
            ),
            "output": nir.Output(output_type={"output": np.array([3])}),
        },
        edges=[("input", "fc1"), ("fc1", "lif1"), ("lif1", "output")],
    )
    with pytest.raises(ValueError, match="module_name"):
        compile_nir_graph(graph, module_name="bad;name")
    bad_kind: Any = "halton"
    with pytest.raises(ValueError, match="source_kind"):
        compile_nir_graph(graph, source_kind=bad_kind)

    work_dir = tmp_path / "worker"
    work_dir.mkdir()
    ctx = StudioJobContext(
        job_id="nir-unit",
        work_dir=work_dir,
        cancel_event=threading.Event(),
        max_artifact_bytes=8 * 1024 * 1024,
    )
    with pytest.raises(ValueError, match="requires string"):
        run_nir_compile_process_task(
            ctx, {"nir_bytes_b64": 123, "module_name": "ok", "source_kind": "lfsr"}
        )
    with pytest.raises(ValueError, match="base64"):
        run_nir_compile_process_task(
            ctx, {"nir_bytes_b64": "!!!not-base64!!!", "module_name": "ok", "source_kind": "lfsr"}
        )

    raw_bytes = _two_layer_nir_bytes(tmp_path)
    result = run_nir_compile_process_task(
        ctx,
        {
            "nir_bytes_b64": base64.b64encode(raw_bytes).decode("ascii"),
            "module_name": "direct_worker_net",
            "source_kind": "lfsr",
        },
    )
    assert result["module_name"] == "direct_worker_net"
    assert (work_dir / "compiler" / "nir-result.json").is_file()
