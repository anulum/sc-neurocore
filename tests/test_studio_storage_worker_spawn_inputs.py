# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — worker startup checks for operator-selected recording inputs

"""Check worker startup with the Spike Log and dataset approval inputs selected.

The launcher passes the operator's catalogue selections to the worker bootstrap
and, before starting, runs the same provider and catalogue checks the worker
needs. These tests run those checks in this process with real catalogues and
run the startup command through the real interpreter.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

import pytest

from sc_neurocore.studio import project_dataset_export, spike_log_recording
from sc_neurocore.studio.platform import storage_dataset_approval_configuration as approvals
from sc_neurocore.studio.platform import storage_spike_log_worker_configuration as spike_log
from sc_neurocore.studio.platform.storage_launcher_configuration import LauncherConfiguration
from sc_neurocore.studio.platform.storage_worker_spawn import (
    BOOTSTRAP_MODULE,
    WorkerInterpreterRefused,
    _require_dataset_export_worker,
    _require_spike_log_worker,
    check_worker_interpreter,
)
from tests.studio_storage_launcher_support import configuration, launcher_base

_SOURCE = sha256(b"source recording").hexdigest()


def _write_json(path: Path, document: object) -> str:
    """Write exact JSON bytes and return their SHA-256.

    Parameters
    ----------
    path : pathlib.Path
        Destination file.
    document : object
        JSON value to serialise.

    Returns
    -------
    str
        Hex digest of the bytes written.
    """
    data = json.dumps(document, sort_keys=True).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


@pytest.fixture
def base() -> Iterator[Path]:
    """Short private base directory so every socket path fits the Unix limit.

    Yields
    ------
    pathlib.Path
        The launcher base folder.
    """
    with launcher_base() as path:
        yield path


@pytest.fixture
def inputs(base: Path) -> dict[str, object]:
    """Create a Spike Log catalogue and an approval catalogue in the base.

    Parameters
    ----------
    base : pathlib.Path
        The launcher base folder.

    Returns
    -------
    dict of str to object
        The two launcher input selections.
    """
    evidence = (base / "evidence").resolve()
    entry = evidence / _SOURCE
    (entry / "objects").mkdir(parents=True)
    names = ("manifest", "selection", "registry", "declaration", "limits", "wire_limits")
    controls = {name: _write_json(entry / f"{name}.json", {"input": name}) for name in names}
    digest = sha256(b"object").hexdigest()
    (entry / "objects" / digest).write_bytes(b"object")
    closure = _write_json(
        entry / "closure.json", {"controls": controls, "objects": {digest: digest}}
    )
    approved = (base / "approvals").resolve()
    approved.mkdir()
    return {
        "spike_log_input": {
            "root": str(evidence),
            "catalogue_sha256": _write_json(evidence / "catalogue.json", {_SOURCE: closure}),
            "closure_max_bytes": 65536,
        },
        "dataset_approval_input": {
            "root": str(approved),
            "catalogue_sha256": _write_json(approved / "catalogue.json", {"approvals": []}),
        },
    }


def _select(monkeypatch: pytest.MonkeyPatch, inputs: dict[str, object]) -> None:
    """Set the worker environment for both selected catalogues.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores the environment after the test.
    inputs : dict of str to object
        The launcher input selections.
    """
    evidence = inputs["spike_log_input"]
    approved = inputs["dataset_approval_input"]
    assert isinstance(evidence, dict) and isinstance(approved, dict)
    monkeypatch.setenv(spike_log.ROOT_ENV, str(evidence["root"]))
    monkeypatch.setenv(spike_log.DIGEST_ENV, str(evidence["catalogue_sha256"]))
    monkeypatch.setenv(spike_log.BYTES_ENV, str(evidence["closure_max_bytes"]))
    monkeypatch.setenv(approvals.ROOT_ENV, str(approved["root"]))
    monkeypatch.setenv(approvals.DIGEST_ENV, str(approved["catalogue_sha256"]))


def test_the_spike_log_worker_check_needs_its_provider_and_catalogue(
    monkeypatch: pytest.MonkeyPatch, inputs: dict[str, object]
) -> None:
    """A missing provider, a missing selection and a changed index are refused."""
    monkeypatch.setattr(spike_log_recording, "spike_log_available", lambda: False)
    with pytest.raises(WorkerInterpreterRefused, match="provider is unavailable"):
        _require_spike_log_worker()
    monkeypatch.setattr(spike_log_recording, "spike_log_available", lambda: True)
    for name in (spike_log.ROOT_ENV, spike_log.DIGEST_ENV, spike_log.BYTES_ENV):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(WorkerInterpreterRefused, match="catalogue is unreadable"):
        _require_spike_log_worker()
    _select(monkeypatch, inputs)
    _require_spike_log_worker()


def test_the_export_worker_check_needs_its_index_and_provider(
    monkeypatch: pytest.MonkeyPatch, inputs: dict[str, object]
) -> None:
    """A missing approval index or export provider is refused before startup."""
    monkeypatch.delenv(approvals.ROOT_ENV, raising=False)
    with pytest.raises(WorkerInterpreterRefused, match="approval catalogue is unreadable"):
        _require_dataset_export_worker()
    _select(monkeypatch, inputs)
    monkeypatch.setattr(project_dataset_export, "dataset_export_available", lambda: False)
    with pytest.raises(WorkerInterpreterRefused, match="export provider is unavailable"):
        _require_dataset_export_worker()
    monkeypatch.setattr(project_dataset_export, "dataset_export_available", lambda: True)
    _require_dataset_export_worker()


def test_selected_inputs_reach_the_worker_startup_command(
    base: Path, inputs: dict[str, object]
) -> None:
    """The startup command runs both checks with the selections in its environment."""
    record = base / "record.json"
    recorder = (
        "import json, os, sys; json.dump({'args': sys.argv[2:], 'env': dict(os.environ)}, "
        "open(sys.argv[1], 'w', encoding='utf-8'))"
    )
    interpreter = base / "recording-python"
    interpreter.write_text(
        f'#!/bin/sh\n"{sys.executable}" -I -c "{recorder}" "{record}" "$@"\n'
        "echo 'provider check failed' >&2\nexit 1\n",
        encoding="utf-8",
    )
    interpreter.chmod(0o755)
    config = LauncherConfiguration.model_validate_json(
        json.dumps(configuration(base, python_executable=str(interpreter), **inputs)),
        strict=True,
    )
    with pytest.raises(WorkerInterpreterRefused) as refused:
        check_worker_interpreter(config, privileged=False)
    assert str(refused.value) == (
        f"worker interpreter {interpreter} failed configured Spike Log startup checks "
        "with -s: provider check failed"
    )
    seen = json.loads(record.read_text(encoding="utf-8"))
    flags, startup = seen["args"][:3], seen["args"][3]
    assert flags == ["-s", "-B", "-c"]
    assert startup.startswith(f"import {BOOTSTRAP_MODULE}\n")
    assert "_require_spike_log_worker()" in startup
    assert "_require_dataset_export_worker()" in startup
    evidence = inputs["spike_log_input"]
    approved = inputs["dataset_approval_input"]
    assert isinstance(evidence, dict) and isinstance(approved, dict)
    assert seen["env"][spike_log.ROOT_ENV] == evidence["root"]
    assert seen["env"][spike_log.BYTES_ENV] == "65536"
    assert seen["env"][approvals.DIGEST_ENV] == approved["catalogue_sha256"]
