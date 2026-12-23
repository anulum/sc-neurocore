# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio audit log on a disk that has no room for the row

"""An event that does not fit on the disk costs only itself.

The room ends where the kernel's limit of a file's size ends it: a write up to the limit is
short, and the next one fails, as on a disk that is full.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.policy import JsonlAuditSink
from tests.studio_audit_lock_support import EVENT

ROOT = Path(__file__).resolve().parents[1]
RECORD_WITHOUT_ROOM = """
import resource, sys
from pathlib import Path
from sc_neurocore.studio.platform.policy import AuditSinkError, JsonlAuditSink
from tests.studio_audit_lock_support import EVENT

path, room, rotation = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
sink = JsonlAuditSink(path, rotation_bytes=rotation)
unlimited = resource.getrlimit(resource.RLIMIT_FSIZE)
resource.setrlimit(resource.RLIMIT_FSIZE, (room, unlimited[1]))
try:
    sink.record(EVENT)
except AuditSinkError:
    print("refused", sink.status().last_error, *sorted(p.name for p in path.parent.glob("*.jsonl*")))
resource.setrlimit(resource.RLIMIT_FSIZE, unlimited)
sink.record(EVENT)
print("recorded", sink.status().last_error)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no limit of a file's size")
@pytest.mark.parametrize("rotates", [False, True], ids=["one log", "after a rotation"])
@pytest.mark.parametrize("room", [0, 1, 40], ids=["none", "one byte", "a part of the row"])
def test_an_event_without_room_leaves_no_part_of_itself(
    tmp_path: Path, room: int, rotates: bool
) -> None:
    """It is refused by name, no log moves, and the next one that fits continues the chain."""
    path = tmp_path / "audit.jsonl"
    JsonlAuditSink(path).record(EVENT)
    held = path.stat().st_size
    size_limit, rotation = (room, held) if rotates else (held + room, held + 1)

    child = subprocess.run(
        [
            sys.executable,
            "-P",
            "-c",
            RECORD_WITHOUT_ROOM,
            str(path),
            str(size_limit),
            str(rotation),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT)))},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    refused = "refused OSError audit.jsonl audit.jsonl.lock"
    assert child.stdout.splitlines() == [refused, "recorded None"], child.stderr
    status = JsonlAuditSink(path).status()
    assert (status.integrity_verified, status.retained_event_count) == (True, 2)
    assert path.with_name("audit.jsonl.1").exists() is rotates
