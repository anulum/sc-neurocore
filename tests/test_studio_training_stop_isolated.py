# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stop of a training run whose recorded state changes in the same moment

"""Stop answers with the state the storage service recorded, whoever wrote it first.

The requests go over real same-account sockets to the real handlers of the storage service.
Another writer changes the ledger before the stop or between its two requests.
"""

from __future__ import annotations

import pytest

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_ledger_schema import ALLOWED_TRANSITIONS, TERMINAL_STATUSES
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.jobs_models import StudioJobStatus
from sc_neurocore.studio.platform.jobs_shared_admission import SharedJobAdmission
from sc_neurocore.studio.platform.storage_isolated_jobs import IsolatedJobManager
from sc_neurocore.studio.training import stop_training
from tests.studio_storage_generation_runs import (
    authority as authority,
    base as base,
    launcher as launcher,
    ledger as ledger,
)
from tests.studio_storage_generation_support import Authority
from tests.studio_storage_supervision_support import JOB
from tests.test_studio_storage_isolated_jobs import manager as manager, request_on


def _admit_run(ledger: StudioJobLedger) -> None:
    """Admit one training run whose supervisor is this process."""
    SharedJobAdmission(ledger, max_concurrent=1, max_queued=0).admit(
        job_id=JOB,
        kind="training",
        actor="studio-training",
        workspace="default",
        request_id=None,
        idempotency_key=None,
        experiment_sha256=None,
        admission=None,
        execution_model="process",
        supervisor=supervisor_identity(),
    )


def test_a_run_of_unknown_state_is_left_as_it_is(
    manager: IsolatedJobManager, ledger: StudioJobLedger, authority: Authority
) -> None:
    """Nobody here can tell whether it still runs, so no cancellation is asked for."""
    _admit_run(ledger)
    ledger.transition(JOB, "unknown")
    with request_on("/api/training/stop"):
        assert stop_training(JOB, manager) == {"job_id": JOB, "status": "unknown"}
    assert "cancel" not in authority.seen
    assert ledger.record(JOB).status == "unknown"


def test_only_a_job_of_unknown_state_refuses_a_cancellation() -> None:
    """After such a refusal the job is still unknown, or it has ended; it never runs again."""
    refusing = {
        state
        for state, targets in ALLOWED_TRANSITIONS.items()
        if state not in TERMINAL_STATUSES | {"cancelling"} and "cancelling" not in targets
    }
    assert refusing == {"unknown"}
    assert ALLOWED_TRANSITIONS["unknown"] <= TERMINAL_STATUSES


@pytest.mark.parametrize(
    ("meanwhile", "reported"),
    [("unknown", "unknown"), ("interrupted", "interrupted"), ("cancelled", "stopped")],
)
def test_a_run_that_changes_while_it_is_stopped_is_reported_as_it_became(
    manager: IsolatedJobManager,
    ledger: StudioJobLedger,
    authority: Authority,
    meanwhile: StudioJobStatus,
    reported: str,
) -> None:
    """Another writer is faster than the cancellation, and Stop names what that writer recorded."""
    _admit_run(ledger)

    def compete(served: StudioJobLedger) -> None:
        """Change the job after Stop has read it and before the cancellation is handled."""
        if authority.seen[-1] == "cancel":
            served.transition(JOB, meanwhile)

    authority.before = compete
    with request_on("/api/training/stop"):
        assert stop_training(JOB, manager) == {"job_id": JOB, "status": reported}
    assert "cancel" in authority.seen
    assert ledger.record(JOB).status == meanwhile


def test_a_run_of_unknown_state_that_is_removed_while_it_is_stopped_is_not_found(
    manager: IsolatedJobManager, ledger: StudioJobLedger, authority: Authority
) -> None:
    """The run is found to have ended, and is purged, between the refusal and Stop's question."""
    _admit_run(ledger)

    def compete(served: StudioJobLedger) -> None:
        """Lose sight of the run ahead of its cancellation; end and purge it ahead of the rest."""
        if authority.seen[-1] == "cancel":
            served.transition(JOB, "unknown")
        elif "cancel" in authority.seen and "purge" not in authority.seen:
            served.transition(JOB, "interrupted")
            SharedJobAdmission(served, max_concurrent=1, max_queued=0).release(
                job_id=JOB, supervisor=supervisor_identity()
            )
            with request_on("/api/studio/audit/quarantine/archive/purge"):
                assert manager.purge_terminal_record(JOB).status == "interrupted"

    authority.before = compete
    with request_on("/api/training/stop"):
        assert stop_training(JOB, manager) == {"error": f"Job {JOB} not found"}
    assert authority.seen.count("purge") == 1
    assert ledger.list_records() == ()
