# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — HEAD requests to a Studio that enforces its policies
"""A Studio that enforces its route policies serves HEAD only where a policy names it.

FastAPI 0.170 answers HEAD on every GET route with the code of that route. The policies are
kept by exact method, so such a request has to be refused before the route runs.
"""

from __future__ import annotations

from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings


def _client() -> TestClient:
    """Return a client of a Studio that enforces its route policies."""
    app = create_app(StudioRuntimeSettings(enforce_route_policies=True))
    return TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False)


def test_head_on_a_public_get_route_is_refused() -> None:
    """The route answers GET, and HEAD without a policy is unclassified."""
    client = _client()
    assert client.get("/api/models/query").status_code == 200
    assert client.head("/api/models/query").status_code == 403


def test_head_does_not_reach_a_protected_route() -> None:
    """A caller without an identity gets neither GET nor HEAD of a protected route."""
    client = _client()
    assert client.get("/api/studio/jobs").status_code == 401
    assert client.head("/api/studio/jobs").status_code == 403


def test_head_never_runs_the_get_route() -> None:
    """The code of a GET route does not run for a refused HEAD request."""
    app = create_app(StudioRuntimeSettings(enforce_route_policies=True))
    served: list[str] = []

    @app.get("/api/counted")
    def counted() -> dict[str, int]:
        """Record that the route ran."""
        served.append("ran")
        return {"served": len(served)}

    client = TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False)
    assert client.head("/api/counted").status_code == 403
    assert served == []
