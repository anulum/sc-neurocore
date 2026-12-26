# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Working folders of a job's worker

"""Remove what a stopped worker left unfinished, once its processes are gone.

A worker has two private working folders. Recordings are staged below the job
directory, so that a finished file moves to its place on the same file system.
The tools a job runs keep their temporary files in a folder of the job below
the system's temporary directory, because some of them cannot work in a path
with a space, which a configured job root may contain. A system without a
temporary directory that can be written has that folder in the job directory.

A worker stopped by a signal cannot tidy up. Its supervisor removes both
folders after the process group is gone. If the supervisor died as well,
reconciliation removes them for every finished job without a reservation, which
is the ledger's proof that nothing of that job still runs. Purging a job removes
them before its record goes, because nothing would name them afterwards.
"""

from __future__ import annotations

import logging
from pathlib import Path
import shutil
import tempfile

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_ledger_schema import LIVE_STATUSES
from sc_neurocore.studio.platform.jobs_models import STUDIO_SCRATCH_DIR, STUDIO_TEMPORARY_DIR

_LOGGER = logging.getLogger(__name__)


def worker_temporary_directory(work_dir: Path) -> Path:
    """Name the folder that the tools of one job use for temporary files.

    Parameters
    ----------
    work_dir : Path
        Directory of the job, named after its generated identifier, which nobody
        can guess before admission.

    Returns
    -------
    Path
        Folder below the temporary directory of this process, or below ``work_dir``
        where the system has none that can be written. It is not created.
    """
    try:
        return Path(tempfile.gettempdir()) / f"sc-neurocore-studio-{work_dir.name}"
    except FileNotFoundError:
        return work_dir / STUDIO_TEMPORARY_DIR


def clear_worker_scratch(work_dir: Path) -> None:
    """Remove both working folders of a job whose worker is proved gone.

    A folder that cannot be removed is logged and left. While the job has a
    record, every reconciliation tries again. The outcome of the job never
    changes.

    Parameters
    ----------
    work_dir : Path
        Directory of the job, named after its identifier.
    """
    for folder in (work_dir / STUDIO_SCRATCH_DIR, worker_temporary_directory(work_dir)):
        try:
            shutil.rmtree(folder)
        except FileNotFoundError:
            continue
        except OSError:
            _LOGGER.warning(
                "Studio could not remove the working files of job %s",
                work_dir.name,
                exc_info=True,
            )


def clear_abandoned_scratch(ledger: StudioJobLedger, root: Path) -> None:
    """Remove the working folders of finished jobs whose supervisor did not.

    Call it after reconciliation has settled the jobs and their reservations.
    A job that still holds a reservation may have a live worker and is left.

    Parameters
    ----------
    ledger : StudioJobLedger
        Ledger of the job root.
    root : Path
        Directory that holds the job directories.
    """
    with ledger.transaction(write=False) as connection:
        rows = connection.execute(
            "SELECT job_id FROM jobs WHERE execution_model='process'"
            " AND status NOT IN (?, ?, ?, ?)"
            " AND job_id NOT IN (SELECT job_id FROM admission_reservations)",
            LIVE_STATUSES,
        ).fetchall()
    for row in rows:
        clear_worker_scratch(root / row["job_id"])


__all__ = ["clear_abandoned_scratch", "clear_worker_scratch", "worker_temporary_directory"]
