# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio recording route policies

"""Route policies for Studio recording uploads, jobs, and artifacts."""

from __future__ import annotations

from sc_neurocore.studio.platform.policy_models import RouteVisibility

RECORDING_ROUTES: tuple[tuple[str, str, RouteVisibility, str], ...] = (
    (
        "GET",
        "/api/recordings/catalogue",
        RouteVisibility.AUTHENTICATED,
        "studio.recording.catalogue",
    ),
    (
        "POST",
        "/api/recordings/uploads",
        RouteVisibility.AUTHENTICATED,
        "studio.recording.upload_open",
    ),
    (
        "PUT",
        "/api/recordings/uploads/{upload_id}",
        RouteVisibility.AUTHENTICATED,
        "studio.recording.upload_append",
    ),
    (
        "POST",
        "/api/recordings/uploads/{upload_id}/seal",
        RouteVisibility.AUTHENTICATED,
        "studio.recording.upload_seal",
    ),
    (
        "DELETE",
        "/api/recordings/uploads/{upload_id}",
        RouteVisibility.AUTHENTICATED,
        "studio.recording.upload_discard",
    ),
    ("POST", "/api/recordings/jobs", RouteVisibility.AUTHENTICATED, "studio.recording.job_submit"),
    (
        "GET",
        "/api/recordings/jobs/{job_id}",
        RouteVisibility.AUTHENTICATED,
        "studio.recording.job_status",
    ),
    (
        "POST",
        "/api/recordings/jobs/{job_id}/cancel",
        RouteVisibility.AUTHENTICATED,
        "studio.recording.job_cancel",
    ),
    (
        "GET",
        "/api/recordings/jobs/{job_id}/artifact",
        RouteVisibility.AUTHENTICATED,
        "studio.recording.job_artifact",
    ),
)
