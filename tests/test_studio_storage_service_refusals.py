# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What an operator reads when a storage service cannot use its configuration

"""Both storage services end with one readable line when their configuration file is unusable."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from sc_neurocore.studio.platform import storage_launcher_service, storage_service
from sc_neurocore.studio.platform.jobs_process_protocol import _process_worker_environment
from tools.host_limits import time_limit

SERVICES = {
    "studio-storage-service": storage_service,
    "studio-worker-launcher": storage_launcher_service,
}
REQUIRED = {
    "studio-storage-service": (
        "boundary",
        "max_concurrent",
        "max_queued",
        "audit_log_path",
        "reconcile_seconds",
    ),
    "studio-worker-launcher": (
        "api_uid",
        "worker_uid",
        "worker_gid",
        "spool_root",
        "socket_path",
        "python_executable",
        "python_path",
        "max_workers",
        "max_records",
        "max_memory_bytes",
        "max_cpu_seconds",
        "max_open_files",
        "max_file_bytes",
        "max_processes",
        "stop_rounds",
        "transfer_timeout_seconds",
    ),
}


@pytest.mark.parametrize("name", SERVICES)
def test_an_empty_object_names_every_missing_entry(name: str, tmp_path: Path) -> None:
    """The operator reads all of them at once, in a run of the service as it is installed."""
    path = tmp_path / "service.json"
    path.write_text("{}", "utf-8")
    module = SERVICES[name].__name__
    child = subprocess.run(
        [sys.executable, "-m", module, "--configuration", str(path)],
        env=_process_worker_environment(),
        capture_output=True,
        text=True,
        timeout=time_limit(60.0),
        check=False,
    )
    missing = "; ".join(f"{entry}: Field required" for entry in REQUIRED[name])
    assert child.stderr == f"{name} refused: {path}: {missing}\n"
    assert (child.returncode, child.stdout) == (1, "")


@pytest.mark.parametrize("name", SERVICES)
@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (None, "No such file or directory"),
        (b"[]", "Input should be an object"),
        (b'{"max_queued": 1, "max_queued": 1}', "duplicate"),
        (b'{"stop_rounds": "secret", "max_queued": "secret"}', "Input should be a valid integer"),
    ],
)
def test_a_file_that_cannot_be_used_is_named_with_its_fault(
    name: str,
    content: bytes | None,
    reason: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One line gives the file and the fault, but no value from the file."""
    path = tmp_path / "service.json"
    if content is not None:
        path.write_bytes(content)
    assert SERVICES[name].main(["--configuration", str(path)]) == 1
    told = capsys.readouterr()
    assert told.out == ""
    assert told.err.startswith(f"{name} refused: {path}: ")
    assert told.err.count("\n") == 1 and told.err.endswith("\n")
    assert reason in told.err
    assert "secret" not in told.err
