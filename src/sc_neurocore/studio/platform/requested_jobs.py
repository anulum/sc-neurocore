# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — job families that belong to the person who asked for them

"""Recognise the analysis and model-scan jobs that their requester may follow.

Several families share the ledger kind ``analysis``. An analysis job therefore carries
a mark of its own from admission. A record without the mark is not one of them, so a
family that is added later never appears under the analysis routes by accident.
"""

from __future__ import annotations

from typing import Final

from sc_neurocore.studio.platform.jobs_models import StudioJobRecord

LOCAL_OWNER: Final = "studio"
"""Owner of a job in the local profile, which has no identities."""

ANALYSIS_TASK_MARK: Final = "analysis_task"
"""Admission field that names the analysis of a job submitted through ``/api/analysis/jobs``."""


def is_analysis_job(record: StudioJobRecord) -> bool:
    """Return whether a record was submitted through ``/api/analysis/jobs``.

    Parameters
    ----------
    record : StudioJobRecord
        The durable record of any job.

    Returns
    -------
    bool
        True for an analysis job that carries its mark from admission.
    """
    return record.kind == "analysis" and isinstance(record.admission.get(ANALYSIS_TASK_MARK), str)


def is_model_scan_job(record: StudioJobRecord) -> bool:
    """Return whether a record was submitted through ``/api/models/scan/jobs``.

    Parameters
    ----------
    record : StudioJobRecord
        The durable record of any job.

    Returns
    -------
    bool
        True for a scan of the model catalogue.
    """
    return record.kind == "model_scan"
