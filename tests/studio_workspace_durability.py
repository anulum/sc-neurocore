# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Workspace durability under traced system-call failures

"""Linux release cases for storage faults at each workspace commit boundary."""

from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore.studio.project import load_project, save_project
from sc_neurocore.studio.project_paths import PROJECT_ROOT_ENV
from tools.host_limits import time_limit


SAVE_SECOND_REVISION = """
import json
from sc_neurocore.studio.project import save_project

try:
    receipt = save_project("workspace", {"note": "second"}, expected_revision=1)
except OSError as exc:
    print(json.dumps({"revision": None, "errno": exc.errno}))
else:
    print(json.dumps({"revision": receipt["revision"], "errno": None}))
"""


@pytest.mark.parametrize(
    ("error", "call", "subdirectory", "saved", "visible_head"),
    [
        ("EIO", 2, "revisions", False, 1),
        ("EIO", 4, ".", False, 2),
        ("EINVAL", 2, "revisions", True, 2),
        ("EOPNOTSUPP", 2, "revisions", True, 2),
    ],
    ids=["revision-sync-error", "head-sync-error", "unsupported-sync", "operation-unsupported"],
)
def test_workspace_save_respects_directory_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: str,
    call: int,
    subdirectory: str,
    saved: bool,
    visible_head: int,
) -> None:
    """Keep prior revisions and allow a retry after the child loses directory sync."""
    tracer = shutil.which("strace")
    assert tracer is not None, "the Linux workspace durability check requires strace"
    root = tmp_path / "projects"
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(root))
    assert save_project("workspace", {"note": "first"})["revision"] == 1

    script = tmp_path / "save_second_revision.py"
    script.write_text(SAVE_SECOND_REVISION, encoding="utf-8")
    python = [sys.executable]
    if os.environ.get("SC_NEUROCORE_WORKSPACE_TRACE_COVERAGE") == "1":
        python.extend(("-m", "coverage", "run"))
    trace = tmp_path / "fsync.log"
    result = subprocess.run(
        [
            tracer,
            "-qq",
            "-yy",
            "-e",
            "trace=fsync",
            "-e",
            f"inject=fsync:error={error}:when={call}",
            "-o",
            str(trace),
            *python,
            str(script),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(600),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    injected = [line for line in trace.read_text().splitlines() if "(INJECTED)" in line]
    directory = (root / "workspace" / subdirectory).resolve()
    assert len(injected) == 1
    assert f"<{directory}>) = -1 {error}" in injected[0]

    expected = {"revision": 2, "errno": None} if saved else {"revision": None, "errno": errno.EIO}
    assert json.loads(result.stdout) == expected
    assert load_project("workspace")["revision"] == visible_head
    assert load_project("workspace", revision=1)["state"] == {"note": "first"}

    retry = save_project("workspace", {"note": "retry"}, expected_revision=visible_head)
    assert retry["revision"] == 3
    assert retry["parent_revision"] == visible_head
    assert load_project("workspace")["state"] == {"note": "retry"}
    assert load_project("workspace", revision=2)["state"] == {"note": "second"}
