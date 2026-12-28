# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Managed orphan lifetime

"""Supervisor death must stop admitted compute without a replacement manager."""

from __future__ import annotations

import os
import time
from contextlib import closing
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.jobs_process_state import group_survivors
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from tests.studio_job_process_support import supervised_worker
from tools.host_limits import time_limit


@pytest.mark.parametrize("collect_supervisor", [False, True])
@pytest.mark.parametrize("native_descendant", [False, True])
def test_supervisor_death_stops_worker_without_reconciliation(
    tmp_path: Path, collect_supervisor: bool, native_descendant: bool
) -> None:
    """Exercise the managed entrypoint, real supervisor death and whole-group stop."""
    task = (
        "tests.studio_job_tasks:native_blocking_descendant_task"
        if native_descendant
        else "tests.studio_job_tasks:peer_cancel_process_task"
    )

    with (
        closing(StudioJobLedger(root=tmp_path)) as ledger,
        supervised_worker(ledger, task, timeout_seconds=time_limit(30.0)) as worker,
    ):
        child = worker.supervisor
        group = worker.group
        assert os.getpgid(group) == group
        assert group_survivors(group)
        if native_descendant:
            descendant = int(worker.marker.with_name("descendant.pid").read_text())
            assert os.getpgid(descendant) == group
            worker_stat = Path(f"/proc/{group}/stat")
            deadline = time.monotonic() + time_limit(3.0)
            while worker_stat.read_text().rsplit(")", 1)[-1].split()[0] != "S":
                assert time.monotonic() < deadline
                time.sleep(0.01)
        child.kill()
        if collect_supervisor:
            child.wait(timeout=time_limit(3.0))
        else:
            stat = Path(f"/proc/{child.pid}/stat")
            deadline = time.monotonic() + time_limit(3.0)
            while stat.read_text().rsplit(")", 1)[-1].split()[0] != "Z":
                assert time.monotonic() < deadline
                time.sleep(0.01)
        deadline = time.monotonic() + time_limit(3.0)
        while group_survivors(group) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not group_survivors(group), "Managed compute outlived its dead supervisor"
        if not collect_supervisor:
            assert stat.read_text().rsplit(")", 1)[-1].split()[0] == "Z"
