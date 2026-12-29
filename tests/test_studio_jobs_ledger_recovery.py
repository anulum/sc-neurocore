# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio job recovery rules

"""Leases, supervisor identity, and what recovery concludes from them.

Recovery has exactly three answers about a job it finds alive: someone is still
running it, nobody is, or this host cannot tell. These cases pin each one,
including the case a lazier implementation would get wrong — a supervisor on
another host, which is unknown rather than dead.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.jobs import StudioJobManager
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_models import StudioJobRejected, StudioJobStatus
from sc_neurocore.studio.platform.jobs_ledger_supervisor import (
    _process_start_token,
    supervisor_identity,
    supervisor_is_alive,
)
from tools.host_limits import time_limit

UTC_CLOCK_START = datetime.fromisoformat("2026-09-06T00:00:00+00:00")


def _admit(ledger: StudioJobLedger) -> None:
    """Record one pending analysis job."""
    ledger.create(
        job_id="sj_0000000000000001",
        kind="analysis",
        actor="alice",
        workspace="default",
        request_id=None,
        idempotency_key=None,
        experiment_sha256=None,
        admission=None,
        execution_model="thread",
    )


def _manager(root: Path) -> StudioJobManager:
    """Open a manager over the shared root, reconciling on construction."""
    return StudioJobManager(
        root=root, allowed_kinds=frozenset({"analysis"}), default_timeout_seconds=time_limit(120)
    )


class TestLease:
    """Who may extend the hold on a job, and for how long."""

    @pytest.mark.parametrize("elapsed", [10, 90])
    def test_a_peer_cannot_take_a_lease_by_heartbeat(self, tmp_path: Path, elapsed: int) -> None:
        """Expiry does not authorise another supervisor to claim the worker."""
        owner = StudioJobLedger(root=tmp_path, supervisor="owner", clock=lambda: UTC_CLOCK_START)
        _admit(owner)
        before = owner.record("sj_0000000000000001")
        peer = StudioJobLedger(
            root=tmp_path,
            supervisor="peer",
            clock=lambda: UTC_CLOCK_START + timedelta(seconds=elapsed),
        )
        with pytest.raises(StudioJobRejected, match="lease"):
            peer.heartbeat(before.job_id)
        assert owner.record(before.job_id) == before
        assert len(owner.transitions(before.job_id)) == 1

    @pytest.mark.parametrize("status", ["cancelling", "unknown"])
    def test_peer_transition_is_not_a_supervisor_heartbeat(
        self, tmp_path: Path, status: StudioJobStatus
    ) -> None:
        """Control and recovery observations preserve the actual supervisor's lease evidence."""
        owner = StudioJobLedger(root=tmp_path, supervisor="owner", clock=lambda: UTC_CLOCK_START)
        _admit(owner)
        before = owner.record("sj_0000000000000001")
        peer = StudioJobLedger(
            root=tmp_path,
            supervisor="peer",
            clock=lambda: UTC_CLOCK_START + timedelta(seconds=90),
        )
        observed = peer.transition(before.job_id, status)
        assert observed.status == status
        assert observed.lease_owner == before.lease_owner
        assert observed.heartbeat_at_utc == before.heartbeat_at_utc
        assert observed.lease_expires_at_utc == before.lease_expires_at_utc
        assert len(owner.transitions(before.job_id)) == 2

    @pytest.mark.parametrize(
        "status", ["completed", "failed", "cancelled", "timed_out", "interrupted"]
    )
    def test_heartbeat_leaves_every_terminal_record_unchanged(
        self, tmp_path: Path, status: StudioJobStatus
    ) -> None:
        """A heartbeat cannot revive a terminal lease or change its record."""
        moment = {"now": UTC_CLOCK_START}
        ledger = StudioJobLedger(root=tmp_path, clock=lambda: moment["now"])
        _admit(ledger)
        ledger.transition("sj_0000000000000001", "running")
        before = ledger.transition("sj_0000000000000001", status)
        moment["now"] += timedelta(seconds=10)
        ledger.heartbeat(before.job_id)
        assert ledger.record(before.job_id) == before
        ledger.heartbeat("sj_0000000000000009")
        assert ledger.list_records() == (before,)
        ledger.close()

    def test_a_heartbeat_extends_a_live_lease_only(self, tmp_path: Path) -> None:
        """A heartbeat moves the end of the lease of an open job and gives a finished one none."""
        moment = {"now": UTC_CLOCK_START}
        ledger = StudioJobLedger(root=tmp_path, clock=lambda: moment["now"], lease_seconds=30.0)
        _admit(ledger)
        first = ledger.record("sj_0000000000000001").lease_expires_at_utc

        moment["now"] = UTC_CLOCK_START + timedelta(seconds=10)
        ledger.heartbeat("sj_0000000000000001")
        extended = ledger.record("sj_0000000000000001").lease_expires_at_utc
        assert extended is not None and first is not None and extended > first

        ledger.transition("sj_0000000000000001", "running")
        ledger.transition("sj_0000000000000001", "completed")
        ledger.heartbeat("sj_0000000000000001")
        assert ledger.record("sj_0000000000000001").lease_expires_at_utc is None

    def test_a_positive_lease_is_required(self, tmp_path: Path) -> None:
        """A ledger whose leases would last no time is refused."""
        with pytest.raises(ValueError, match="positive"):
            StudioJobLedger(root=tmp_path, lease_seconds=0.0)


class TestSupervisorIdentity:
    """Whether the supervisor that a record names still lives."""

    def test_this_process_is_alive(self) -> None:
        """The identity of the running process is one that lives."""
        assert supervisor_is_alive(supervisor_identity()) is True

    def test_a_foreign_host_cannot_be_probed(self) -> None:
        """Nothing is concluded about a process of another machine."""
        assert supervisor_is_alive("some-other-host:1:2") is None

    def test_a_malformed_identity_cannot_be_probed(self) -> None:
        """Nothing is concluded from a text that names no process."""
        assert supervisor_is_alive("nonsense") is None

    def test_a_reused_process_id_is_not_the_same_supervisor(self) -> None:
        """The same number with another start time belongs to another process, so the supervisor is dead."""
        host, pid, token = supervisor_identity().split(":", 2)
        assert supervisor_is_alive(f"{host}:{pid}:{int(token) + 1}") is False

    @pytest.mark.parametrize("token", ["", "0", "garbled", "-1", "1:2"])
    def test_invalid_start_token_is_unknown_not_proof_of_death(self, token: str) -> None:
        """Malformed metadata for this live process must not authorise recovery."""
        host, pid, _ = supervisor_identity().split(":", 2)
        assert supervisor_is_alive(f"{host}:{pid}:{token}") is None

    def test_unrepresentable_pid_is_unknown(self) -> None:
        """A corrupt persisted PID cannot crash a recovery scan."""
        host, _, token = supervisor_identity().split(":", 2)
        assert supervisor_is_alive(f"{host}:{10**100}:{token}") is None


class TestReconciliationRules:
    """What recovery makes of a running job by the supervisor it finds on record."""

    def _admit_running(self, manager: StudioJobManager, job_id: str, **fields: object) -> None:
        """Write a running job with the given lease straight into the ledger."""
        with manager._ledger.transaction() as connection:
            connection.execute(
                "INSERT INTO jobs (job_id, kind, actor, workspace, request_id,"
                " idempotency_key, experiment_sha256, admission, execution_model, status,"
                " created_at_utc, artifacts, lease_owner, lease_expires_at_utc,"
                " heartbeat_at_utc, sequence)"
                " VALUES (?, 'analysis', 'alice', 'default', NULL, NULL, NULL, '{}',"
                " 'thread', 'running', '2026-09-06T00:00:00Z', '[]', ?, ?, ?, 1)",
                (
                    job_id,
                    fields["lease_owner"],
                    fields["lease_expires_at_utc"],
                    "2026-09-06T00:00:00Z",
                ),
            )

    def test_a_job_owned_by_a_live_supervisor_is_left_alone(self, tmp_path: Path) -> None:
        """Recovery does not touch the job of another process that lives."""
        root = tmp_path / "jobs"
        manager = _manager(root)
        future = (datetime.now(tz=None).astimezone() + timedelta(hours=1)).isoformat()
        # Exercise another live process here; the real-task restart suite also
        # checks reconciliation while this process owns the active job.
        peer = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(300)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            peer_identity = f"{os.uname().nodename}:{peer.pid}:{_process_start_token(peer.pid)}"
            self._admit_running(
                manager,
                "sj_00000000000000aa",
                lease_owner=peer_identity,
                lease_expires_at_utc=future,
            )

            decisions = {decision.job_id: decision for decision in manager.reconcile()}
        finally:
            peer.kill()
            peer.wait(timeout=time_limit(300))

        assert decisions["sj_00000000000000aa"].status == "running"
        assert "still running" in decisions["sj_00000000000000aa"].reason
        assert manager.record("sj_00000000000000aa").status == "running"

    def test_a_job_on_another_host_is_unknown_rather_than_declared_dead(
        self, tmp_path: Path
    ) -> None:
        """A job of another machine becomes unknown, and its end can still be recorded."""
        root = tmp_path / "jobs"
        manager = _manager(root)
        future = (datetime.now(tz=None).astimezone() + timedelta(hours=1)).isoformat()
        self._admit_running(
            manager,
            "sj_00000000000000bb",
            lease_owner="a-different-host:4242:1",
            lease_expires_at_utc=future,
        )

        decisions = {decision.job_id: decision for decision in manager.reconcile()}

        assert decisions["sj_00000000000000bb"].status == "unknown"
        assert "cannot be probed" in decisions["sj_00000000000000bb"].reason
        assert manager.record("sj_00000000000000bb").status == "unknown"
        # Unknown is not terminal: verification can still resolve it.
        assert (
            manager._ledger.transition(
                "sj_00000000000000bb", "interrupted", reason="verified by the operator"
            ).status
            == "interrupted"
        )

    @pytest.mark.parametrize("expiry", ["2026-01-01T00:00:00Z", None])
    def test_expired_or_missing_lease_does_not_prove_an_unprobeable_worker_stopped(
        self, tmp_path: Path, expiry: str | None
    ) -> None:
        """An absent heartbeat must not grant terminal custody or purge authority."""
        root = tmp_path / "jobs"
        manager = _manager(root)
        self._admit_running(
            manager,
            "sj_00000000000000cc",
            lease_owner="a-different-host:4242:1",
            lease_expires_at_utc=expiry,
        )

        decisions = {decision.job_id: decision for decision in manager.reconcile()}

        assert decisions["sj_00000000000000cc"].status == "unknown"
        assert "not proof that the worker stopped" in decisions["sj_00000000000000cc"].reason
