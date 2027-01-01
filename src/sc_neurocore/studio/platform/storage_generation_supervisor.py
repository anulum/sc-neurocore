# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — API supervision of one launched worker generation

"""Drive one admitted job through a launched worker generation to its finish.

The trusted API stages the compute spool, opens the generation's grant
endpoint, asks the launcher for the exact generation, and grants the verified
worker only after the storage authority registered it. It then renews the
delegated lease, watches for cancellation and the execution deadline, stops
the generation and finishes the job with the artefacts read from the spool.
Lost replies follow the rules of :mod:`storage_generation_exchanges`.

Outcomes mirror the embedded supervisor: a worker that exits by itself ends
``completed`` only with a completed result and exit status 0; cancellation
and the deadline stop it; a generation whose processes cannot be confirmed
stopped finishes with ``worker_reaped`` false and keeps its capacity.
"""

from __future__ import annotations

import secrets
import threading
import time

from sc_neurocore.studio.platform.jobs_failures import (
    StudioJobError,
    authored_job_error,
    job_failure,
    public_job_error,
)
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.jobs_worker_refusals import HOST_TOO_BUSY
from sc_neurocore.studio.platform.storage_finish_client import FinishPayload, spool_finish_request
from sc_neurocore.studio.platform.storage_finish_protocol import (
    FINISH_SCHEMA_VERSION,
    FinishOutcome,
    StorageFinishRequest,
    StorageFinishResponse,
)
from sc_neurocore.studio.platform.storage_generation_exchanges import (
    GenerationExchanges,
    GenerationJob,
    GenerationRuntime,
    StartRefused,
)
from sc_neurocore.studio.platform.storage_spool_staging import StagedGeneration, stage_generation
from sc_neurocore.studio.platform.storage_worker_bootstrap import WorkerDescriptor
from sc_neurocore.studio.platform.storage_worker_grant import (
    GRANT_ENDPOINT_NAME,
    ExpectedWorker,
    GrantEndpointPathTooLong,
    WorkerExitedBeforeGrant,
    WorkerGrantEndpoint,
)

from sc_neurocore.studio.platform.storage_recording_seed import pull_recording_seed
from sc_neurocore.studio.platform.storage_seed_files import ReceivedStorageSeedFile
from sc_neurocore.studio.recording_request import RECORDING_NAMED_TASK, RecordingTask

_UNREAPED = "The worker processes were not confirmed stopped."
_Finish = tuple[StorageFinishRequest, tuple[FinishPayload, ...]]
_Verdict = tuple[FinishOutcome | None, str | None, int | None]


class GenerationSupervisor:
    """Supervise one job generation from spool staging to its finish reply.

    Parameters
    ----------
    runtime : GenerationRuntime
        The settings and services that every generation uses.
    job : GenerationJob
        The admitted job.
    cancel : threading.Event
        Set when the job has to stop.
    """

    def __init__(
        self, runtime: GenerationRuntime, job: GenerationJob, *, cancel: threading.Event
    ) -> None:
        self._runtime = runtime
        self._job = job
        self._cancel = cancel
        self._generation = secrets.token_hex(16)
        self._exchanges = GenerationExchanges(
            runtime, job_id=job.job_id, generation=self._generation
        )

    @property
    def generation(self) -> str:
        """Return the 128-bit launch generation of this supervisor."""
        return self._generation

    def _failed(self, error: str, *, reaped: bool, outcome: FinishOutcome = "failed") -> _Finish:
        """Build an unsuccessful finish that declares no artefacts."""
        request = StorageFinishRequest(
            schema_version=FINISH_SCHEMA_VERSION,
            operation="finish",
            request_id=secrets.token_hex(16),
            workspace=self._runtime.workspace,
            job_id=self._job.job_id,
            outcome=outcome,
            result=None,
            error=error[:1024],
            public_error=(public_job_error(error) or "")[:1024],
            artifacts=(),
            worker_reaped=reaped,
        )
        return request, ()

    def _request(
        self,
        staged: StagedGeneration,
        outcome: FinishOutcome | None,
        *,
        error: str | None,
        exit_status: int | None,
        reaped: bool,
    ) -> _Finish:
        """Build the finish request from the spool.

        Output the API refuses to read fails a job that ended by itself; a
        verdict the API already reached (cancelled, timed out) is kept.
        """
        try:
            return spool_finish_request(
                staged.work,
                workspace=self._runtime.workspace,
                job_id=self._job.job_id,
                outcome=outcome,
                exit_status=exit_status,
                frame_max_bytes=self._runtime.frame_max_bytes,
                max_artifact_bytes=(
                    RecordingTask.model_validate_json(self._job.payload).max_bytes
                    if self._job.task_name == RECORDING_NAMED_TASK
                    else self._runtime.artifact_total_bytes
                ),
                max_artifact_entries=self._runtime.artifact_entries,
                error=error,
                worker_reaped=reaped,
                stream_recording=self._job.task_name == RECORDING_NAMED_TASK,
            )
        except (OSError, ValueError) as exc:
            refused = job_failure(
                exc,
                fallback="Studio worker output was refused.",
                prefix="Studio worker output was refused: ",
            )
            return self._failed(
                refused
                if error is None
                else StudioJobError(
                    f"{error} {refused}",
                    public_message=f"{public_job_error(error)} {refused.public_message}",
                ),
                reaped=reaped,
                outcome=outcome or "failed",
            )

    def _watch(self) -> _Verdict:
        """Supervise the granted worker until it exits or must be stopped.

        Returns the API's verdict (``None`` when the worker exited by itself),
        its error, and the exit status when the worker exited by itself.
        """
        runtime, exchanges = self._runtime, self._exchanges
        deadline = time.monotonic() + self._job.timeout_seconds
        renew_at = time.monotonic() + runtime.heartbeat_seconds
        while True:
            status = exchanges.launcher("status")
            if status is not None and status.state == "stopped":
                return None, None, status.exit_status
            if status is not None and status.state == "absent":
                return (
                    "failed",
                    authored_job_error("Studio worker generation is unknown to its launcher."),
                    None,
                )
            if self._cancel.is_set():
                return "cancelled", None, None
            now = time.monotonic()
            if now >= deadline:
                return "timed_out", authored_job_error("Studio job exceeded its timeout."), None
            if now >= renew_at:
                renew_at = now + runtime.heartbeat_seconds
                renewed = exchanges.heartbeat()
                if renewed is not None and renewed.outcome == "cancelling":
                    return "cancelled", None, None
                if renewed is not None and renewed.outcome == "refused":
                    return (
                        "failed",
                        authored_job_error(f"Studio job lease was refused: {renewed.reason}."),
                        None,
                    )
            self._cancel.wait(runtime.poll_seconds)

    def _worker_exit_status(self) -> int | None:
        """Return the launched worker's exit status once its launcher reports it stopped."""
        status = self._exchanges.launcher("status")
        if status is not None and status.state == "stopped":
            return status.exit_status
        return None

    def _grant(self, endpoint: WorkerGrantEndpoint, pid: int, token: str) -> _Verdict | None:
        """Grant the launched worker; a verdict when it must not run.

        The launcher is asked at every poll whether the worker still runs, so a
        worker that ends before connecting is reported as such at once rather
        than after the whole grant deadline.
        """
        try:
            endpoint.grant(
                ExpectedWorker(uid=self._runtime.worker_uid, pid=pid, start_token=token),
                deadline=time.monotonic() + self._runtime.grant_timeout_seconds,
                max_refusals=self._runtime.attempts,
                register=self._exchanges.register,
                exited=self._worker_exit_status,
                poll_seconds=self._runtime.poll_seconds,
            )
        except StartRefused as refused:
            return refused.outcome, refused.error, None
        except WorkerExitedBeforeGrant as gone:
            when = (
                "after requesting its grant, before it was given"
                if gone.requested
                else "before requesting its grant"
            )
            return (
                "failed",
                authored_job_error(f"Studio process worker exited with {gone.exit_status} {when}."),
                gone.exit_status,
            )
        except TimeoutError as late:
            # The worker lives and did not come this far: its host was too slow for it.
            return (
                "failed",
                StudioJobError(f"Studio worker grant failed: {late}", public_message=HOST_TOO_BUSY),
                None,
            )
        except (OSError, ValueError) as exc:
            return (
                "failed",
                job_failure(
                    exc,
                    fallback="Studio worker grant failed.",
                    prefix="Studio worker grant failed: ",
                ),
                None,
            )
        return None

    def _supervise(self, staged: StagedGeneration) -> _Finish:
        """Launch, grant and watch the worker; return the request to finish with."""
        exchanges = self._exchanges
        endpoint = WorkerGrantEndpoint(staged.directory, staged.path, GRANT_ENDPOINT_NAME)
        try:
            endpoint.open()
        except GrantEndpointPathTooLong as refusal:
            return self._failed(
                authored_job_error(f"Studio worker could not start: {refusal}."), reaped=True
            )
        except (OSError, ValueError) as exc:
            return self._failed(
                job_failure(
                    exc,
                    fallback="Studio worker could not start: grant endpoint.",
                    prefix="Studio worker could not start: grant endpoint: ",
                ),
                reaped=True,
            )
        try:
            launched = exchanges.launch()
            if launched is None:
                # A launch may have happened; only a confirmed stop reaps it.
                unanswered = authored_job_error(
                    "Studio worker could not start: launcher unanswered."
                )
                return self._failed(unanswered, reaped=exchanges.stop() is not None)
            if launched.state == "refused":
                refused = authored_job_error(
                    f"Studio worker could not start: launcher refused ({launched.reason})."
                )
                # A conflicting generation of this job may still be running.
                return self._failed(refused, reaped=launched.reason != "conflict")
            verdict: _Verdict | None = None
            if launched.state == "running":
                # A running reply always carries both; the protocol validates
                # it, and a missing value would be refused by ExpectedWorker.
                verdict = self._grant(endpoint, launched.pid or 0, launched.start_token or "")
        finally:
            endpoint.close()
        outcome, error, exit_status = verdict or self._watch()
        stopped = exchanges.stop()
        if stopped is None:
            error = (
                authored_job_error(_UNREAPED)
                if error is None
                else StudioJobError(
                    f"{error} {_UNREAPED}", public_message=f"{public_job_error(error)} {_UNREAPED}"
                )
            )
            outcome = outcome or "failed"
        elif exit_status is None:
            exit_status = stopped.exit_status
        return self._request(
            staged, outcome, error=error, exit_status=exit_status, reaped=stopped is not None
        )

    def run(self) -> StorageFinishResponse:
        """Run the generation to the authority's final finish reply.

        Returns
        -------
        StorageFinishResponse
            ``sealed``/``already_sealed``, or the authority's refusal for a job
            that ended or changed ownership elsewhere.

        Raises
        ------
        ValueError
            If a recording job has no admitted requester.

        Notes
        -----
        A called function raises ``TimeoutError``: the finish was never answered; custody stays with
        the authority.
        """
        runtime, job = self._runtime, self._job
        descriptor = WorkerDescriptor(
            version="studio.worker.descriptor.v1",
            job_id=job.job_id,
            generation=self._generation,
            task_name=job.task_name,
            authorized_route=job.authorized_route,
            supervisor=supervisor_identity(),
            max_artifact_bytes=runtime.max_artifact_bytes,
        )
        recording_seed = None
        try:
            seeds: dict[str, bytes | ReceivedStorageSeedFile] = dict(job.seeds)
            if job.task_name == RECORDING_NAMED_TASK:
                if job.recording_requester is None:
                    raise ValueError("recording generation has no admitted requester")
                task = RecordingTask.model_validate_json(job.payload)
                recording_seed = pull_recording_seed(
                    runtime, job.job_id, job.recording_requester, task
                )
                seeds[recording_seed.name] = recording_seed
            staged = stage_generation(
                runtime.spool_root,
                descriptor,
                payload=job.payload,
                seeds=seeds,
                group=runtime.worker_gid,
            )
        except (OSError, ValueError) as exc:
            failed = self._failed(
                job_failure(
                    exc,
                    fallback="Studio worker could not start: spool.",
                    prefix="Studio worker could not start: spool: ",
                ),
                reaped=True,
            )
            return self._exchanges.finish(*failed)
        finally:
            if recording_seed is not None:
                recording_seed.stream.close()
        runtime.live.attach(job.job_id, staged.directory)
        try:
            with staged:
                return self._exchanges.finish(*self._supervise(staged))
        finally:
            runtime.live.retire(job.job_id)


def supervise_generation(
    runtime: GenerationRuntime, job: GenerationJob, *, cancel: threading.Event
) -> StorageFinishResponse:
    """Supervise one admitted job's launched generation to its finish reply.

    Parameters
    ----------
    runtime : GenerationRuntime
        Trusted API settings and the storage connection factory.
    job : GenerationJob
        Admitted job whose delegated lease this API generation owns.
    cancel : threading.Event
        Set by the API to cancel the job; the worker is stopped and the job
        finishes ``cancelled``.

    Returns
    -------
    StorageFinishResponse
        The authority's final reply.

    Notes
    -----
    A called function raises ``TimeoutError``: the finish was never answered.
    """
    return GenerationSupervisor(runtime, job, cancel=cancel).run()


__all__ = ["GenerationSupervisor", "supervise_generation"]
