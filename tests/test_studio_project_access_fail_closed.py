# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Project handlers act as the local administrator only in the local profile

"""A project call without a principal is refused wherever route policies are enforced.

The security reading of 2026-12-02 (authenticated upgrade and rollback) asks that the
handler fail closed on its own, independent of the route policy: only the local
single-user profile may act as the local administrator without a principal.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from sc_neurocore.studio.api.design import _project_access


def _request(principal: Any, settings: Any) -> Any:
    """Build the two attributes the helper reads from a request.

    Parameters
    ----------
    principal : object or None
        The authenticated principal, or None.
    settings : object or None
        The runtime settings on the application state, or None when absent.

    Returns
    -------
    object
        A stand-in with ``state.studio_principal`` and ``app.state``.
    """
    app_state = SimpleNamespace()
    if settings is not None:
        app_state.studio_runtime_settings = settings
    return SimpleNamespace(
        state=SimpleNamespace(studio_principal=principal), app=SimpleNamespace(state=app_state)
    )


def test_the_local_profile_acts_as_the_local_administrator() -> None:
    """Without route policies, the single local user administers every workspace."""
    request = _request(None, SimpleNamespace(enforce_route_policies=False))
    assert _project_access(request) == ("local", True)


@pytest.mark.parametrize(
    "settings",
    [
        SimpleNamespace(enforce_route_policies=True),
        SimpleNamespace(enforce_route_policies=False, deployment_profile="production"),
        None,
    ],
    ids=["enforced", "production-without-enforcement", "no-settings"],
)
def test_a_missing_principal_is_refused_where_policies_hold(settings: Any) -> None:
    """Enforced policies, the production profile or absent settings refuse a missing principal.

    Parameters
    ----------
    settings : object or None
        The runtime settings, or None.
    """
    with pytest.raises(HTTPException) as refused:
        _project_access(_request(None, settings))
    assert (refused.value.status_code, refused.value.detail) == (401, "missing_principal")


@pytest.mark.parametrize(
    ("roles", "admin"), [(frozenset(), False), (frozenset({"studio.admin"}), True)]
)
def test_an_authenticated_principal_acts_as_itself(roles: frozenset[str], admin: bool) -> None:
    """A principal is its own actor; only the admin role administers every workspace.

    Parameters
    ----------
    roles : frozenset of str
        The principal's roles.
    admin : bool
        Whether the principal administers every workspace.
    """
    principal = SimpleNamespace(principal_id="operator-a", roles=roles)
    request = _request(principal, SimpleNamespace(enforce_route_policies=True))
    assert _project_access(request) == ("operator-a", admin)
