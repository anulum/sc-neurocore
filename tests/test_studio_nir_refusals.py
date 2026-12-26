# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the reason why an uploaded NIR graph cannot become a circuit

"""Upload graphs that cannot be compiled and read the reason from the real route."""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import h5py
import nir
import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from starlette.testclient import TestClient

from sc_neurocore.studio.api.compiler_result import decode_nir_compile_response
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.nir_compile import compile_nir_file_bytes
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.nir_compile_process import (
    MAX_REFUSAL_CHARACTERS,
    NIR_COMPILE_PROCESS_TASK,
)
from tools.host_limits import time_limit

_UNREADABLE = (
    "NIR cannot read this file as a graph: a node, one of its parameters or an edge is missing, "
    "or the widths of two connected nodes differ"
)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Start a Studio with its own jobs and audit log."""
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"), audit_log_path=str(tmp_path / "audit.jsonl")
    )
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as studio:
        yield studio


def _neurons(**changed: Any) -> Any:
    """Return two leaky neurons, with the changed parameters."""
    ones = np.ones(2)
    usual = {"tau": 5 * ones, "r": ones, "v_leak": 0 * ones, "v_threshold": ones}
    return nir.LIF(**{**usual, "v_reset": 0 * ones, **changed})


def _document(folder: Path, nodes: dict[str, Any]) -> bytes:
    """Return the file of a chain of the named nodes between an input and an output."""
    path = ["input", *nodes, "output"]
    graph = nir.NIRGraph(
        nodes={"input": nir.Input(np.array([2])), **nodes, "output": nir.Output(np.array([2]))},
        edges=list(zip(path, path[1:], strict=False)),
        type_check=False,
    )
    file = folder / "network.nir"
    nir.write(str(file), graph)
    return file.read_bytes()


_REFUSED = {
    "NIR node 'cells': v_threshold holds a value that is not a number": {
        "cells": _neurons(v_threshold=np.array([1.0, np.nan]))
    },
    "equation v: divisor 'tau' encodes zero in Q8.8; use a nonzero divisor or a format that "
    "preserves it": {"cells": _neurons(tau=np.full(2, 1e-3))},
    "NeuronGraph requires at least one neuron population. The NIR graph may contain only "
    "pass-through nodes.": {"weights": nir.Linear(np.eye(2))},
    "population 'a b' and population 'a_b' both become the SC-NIR stream 'pop.a_b.spike'; "
    "rename one of the nodes": {
        "a b": _neurons(),
        "weights": nir.Linear(np.eye(2)),
        "a_b": _neurons(),
    },
}


@pytest.mark.parametrize("reason", _REFUSED)
def test_a_graph_that_cannot_be_compiled_answers_with_its_reason(
    client: TestClient, tmp_path: Path, reason: str
) -> None:
    """The job is finished, its stored result is the refusal and no circuit is stored."""
    answer = client.post("/api/nir/compile", content=_document(tmp_path, _REFUSED[reason]))

    assert (answer.status_code, answer.json()) == (422, {"detail": {"reason": reason}})
    (job,) = client.get("/api/studio/jobs").json()["jobs"]
    assert job["status"] == "completed"
    (stored,) = (tmp_path / "jobs").rglob("compiler/nir-result.json")
    assert json.loads(stored.read_bytes()) == {"refused": reason}
    (evidence,) = (tmp_path / "jobs").rglob("compiler/nir-evidence.json")
    assert json.loads(evidence.read_bytes())["status"] == "failed"


def test_files_that_nir_cannot_read_receive_a_fixed_sentence(
    client: TestClient, tmp_path: Path
) -> None:
    """Neither the message of NIR nor the path of the temporary file reaches the caller."""
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as handle:
        handle.create_dataset("observed_voltage", data=[0.0, 1.0])
    whole = _document(tmp_path, {"cells": _neurons()})
    widths = _document(tmp_path, {"weights": nir.Linear(np.ones((3, 2))), "cells": _neurons()})

    for document in (other.read_bytes(), whole[: len(whole) // 2], widths):
        answer = client.post("/api/nir/compile", content=document)
        assert (answer.status_code, answer.json()) == (422, {"detail": {"reason": _UNREADABLE}})


def _reason_for_a_name_of(client: TestClient, folder: Path, letters: int) -> str:
    """Return the reason for a wrong parameter in a node whose name has that many letters."""
    nodes = {"n" * letters: _neurons(tau=np.zeros(2))}
    answer = client.post("/api/nir/compile", content=_document(folder, nodes))
    assert answer.status_code == 422
    return str(answer.json()["detail"]["reason"])


def test_a_reason_is_cut_at_its_limit(client: TestClient, tmp_path: Path) -> None:
    """A reason of 2000 characters stays whole; one more letter ends it in an ellipsis."""
    whole = "NIR node '{}': tau has to be positive, got 0.0"
    fitting = MAX_REFUSAL_CHARACTERS - len(whole.format(""))

    assert MAX_REFUSAL_CHARACTERS == 2000
    assert _reason_for_a_name_of(client, tmp_path, fitting) == whole.format("n" * fitting)
    longer = whole.format("n" * (fitting + 1))
    assert _reason_for_a_name_of(client, tmp_path, fitting + 1) == longer[:1999] + "…"


def test_a_fault_of_the_worker_keeps_its_text_in_the_service(
    client: TestClient, tmp_path: Path
) -> None:
    """A payload that the route never sends fails the job and becomes no refusal."""
    manager = cast(FastAPI, client.app).state.studio_job_manager
    document = base64.b64encode(_document(tmp_path, {"cells": _neurons()})).decode("ascii")

    submitted = manager.submit_process_task(
        kind="compiler",
        owner="studio-nir-compiler",
        request_id=None,
        task_path=NIR_COMPILE_PROCESS_TASK,
        payload={"nir_bytes_b64": document, "module_name": "9 lives", "source_kind": "lfsr"},
    )
    failed = manager.wait(submitted.job_id, timeout_seconds=time_limit(60.0))

    assert (failed.status, failed.result) == ("failed", None)
    assert "module_name" not in json.dumps(failed.to_public_dict())


@pytest.mark.parametrize("ending", ["\n", "\r", " "])
def test_a_module_name_ends_with_its_last_letter(
    client: TestClient, tmp_path: Path, ending: str
) -> None:
    """A line break after the name is no part of an identifier."""
    document = _document(tmp_path, {"cells": _neurons()})

    answer = client.post(
        "/api/nir/compile", params={"module_name": f"net{ending}"}, content=document
    )

    assert answer.status_code == 422
    assert answer.json()["detail"].startswith("Invalid module_name")
    with pytest.raises(ValueError, match="Invalid module_name"):
        compile_nir_file_bytes(document, module_name=f"net{ending}")


@pytest.mark.parametrize("refused", ["", 3, None, "x" * (MAX_REFUSAL_CHARACTERS + 1)])
def test_a_malformed_refusal_is_a_fault_of_the_service(refused: object) -> None:
    """The route repeats no text that the worker's own contract does not allow."""
    with pytest.raises(HTTPException) as failed:
        decode_nir_compile_response({"refused": refused})
    assert (failed.value.status_code, failed.value.detail) == (
        500,
        "studio_compiler_result_invalid",
    )
