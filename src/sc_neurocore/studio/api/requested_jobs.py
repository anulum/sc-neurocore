# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — routes on which a person follows the jobs they asked for

"""Let a person read and cancel their own analysis and model-scan jobs.

A job that belongs to somebody else, a job of another family and an unknown one give the
same answer, so an address tells nobody that a foreign job exists.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from sc_neurocore.studio.platform.jobs_models import (
    STUDIO_JOB_ID_PATTERN,
    StudioJobRecord,
    StudioJobRejected,
)
from sc_neurocore.studio.platform.policy_models import Principal
from sc_neurocore.studio.platform.requested_jobs import LOCAL_OWNER
from sc_neurocore.studio.platform.studio_job_service import StudioJobService


def requester_of(request: Request) -> str:
    """Return who owns the jobs that a request submits.

    Parameters
    ----------
    request : Request
        A request that the policy layer has admitted.

    Returns
    -------
    str
        The authenticated principal, or the local owner where no identity is asked for.
    """
    principal = getattr(request.state, "studio_principal", None)
    return principal.principal_id if isinstance(principal, Principal) else LOCAL_OWNER


@dataclass(frozen=True)
class RequestedJobs:
    """The jobs of one family, open to the person who asked for each of them.

    Attributes
    ----------
    manager : StudioJobService
        The embedded job manager or the isolated storage service.
    address : str
        The address that submits a job; the two routes stand below it.
    family : str
        Name of the family in the error codes, for example ``analysis_job``.
    belongs : Callable[[StudioJobRecord], bool]
        Whether a record is a job of this family.
    """

    manager: StudioJobService
    address: str
    family: str
    belongs: Callable[[StudioJobRecord], bool]

    def read(self, job_id: str, request: Request) -> StudioJobRecord:
        """Return a job of this family that the caller asked for.

        Parameters
        ----------
        job_id : str
            The identifier from the address.
        request : Request
            The request that names the caller.

        Returns
        -------
        StudioJobRecord
            The present record of the job.

        Raises
        ------
        HTTPException
            404 for an unknown job, a foreign one and one of another family; 503 when the
            record cannot be read.
        """
        missing = f"{self.family}_not_found"
        if not STUDIO_JOB_ID_PATTERN.fullmatch(job_id):
            raise HTTPException(404, missing)
        try:
            record = self.manager.record(job_id)
        except (KeyError, PermissionError):
            raise HTTPException(404, missing) from None
        except (ValueError, EOFError, OSError) as exc:
            raise HTTPException(503, f"{self.family}_observation_unavailable") from exc
        if record.owner != requester_of(request) or not self.belongs(record):
            raise HTTPException(404, missing)
        return record

    def cancel(self, job_id: str, request: Request) -> StudioJobRecord:
        """Ask for the end of a job of this family that the caller asked for.

        Parameters
        ----------
        job_id : str
            The identifier from the address.
        request : Request
            The request that names the caller.

        Returns
        -------
        StudioJobRecord
            The record after the request: ending, ended, or finished before it.

        Raises
        ------
        HTTPException
            404 as for reading; 409 when the job cannot be cancelled in its state; 503 when
            the service gives no usable answer.
        """
        self.read(job_id, request)
        try:
            return self.manager.cancel(job_id)
        except (KeyError, PermissionError):
            raise HTTPException(404, f"{self.family}_not_found") from None
        except StudioJobRejected as exc:
            raise HTTPException(409, f"{self.family}_cancellation_refused") from exc
        except (ValueError, EOFError, OSError) as exc:
            raise HTTPException(503, f"{self.family}_cancellation_unavailable") from exc


def add_requested_job_routes(router: APIRouter, jobs: RequestedJobs) -> None:
    """Add the status route and the cancellation route of one job family.

    Parameters
    ----------
    router : APIRouter
        The router that already submits the jobs of this family.
    jobs : RequestedJobs
        The family with its address.
    """

    @router.get(jobs.address + "/{job_id}", name=f"{jobs.family}_status")
    def requested_job_status(job_id: str, request: Request) -> dict[str, Any]:
        """Return the state of a job that the caller asked for, with its result once it is done."""
        return jobs.read(job_id, request).to_public_dict()

    @router.post(jobs.address + "/{job_id}/cancel", name=f"{jobs.family}_cancel")
    def requested_job_cancel(job_id: str, request: Request) -> dict[str, Any]:
        """Ask for the end of a job that the caller asked for, and return its present state."""
        return jobs.cancel(job_id, request).to_public_dict()
