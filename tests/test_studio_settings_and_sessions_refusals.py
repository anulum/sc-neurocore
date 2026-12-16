# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio settings, browser session and synthesis payload refusals

"""Hold the Studio's fail-closed configuration and request refusals.

Runtime settings refuse an unknown deployment profile and, in production,
any profile that leaves route policies unenforced or accepts a principal from
a request header. Browser sessions refuse a non-positive lifetime and every
authorisation header that is not one bearer token. Synthesis jobs refuse
Verilog larger than 2 MiB before any tool runs.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.studio.platform.policy_models import Principal
from sc_neurocore.studio.platform.sessions import StudioBrowserSessionManager
from sc_neurocore.studio.platform.settings import (
    StudioRuntimeSettings,
    build_default_studio_runtime_settings,
)
from sc_neurocore.studio.platform.synthesis_process import (
    run_multi_target_synthesis_process_task,
    run_synthesis_process_task,
    run_synthesis_terminal_process_task,
)
from tests.test_studio_synthesis_process import _context


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"deployment_profile": "staging"}, "development or production"),
        ({"identity_file_path": "  "}, "identity file path must not be empty"),
        ({"allow_header_principal": "yes"}, "header principal fallback must be boolean"),
        ({"browser_session_ttl_seconds": 0}, "browser session TTL must be positive"),
        ({"browser_session_ttl_seconds": -1.5}, "browser session TTL must be positive"),
    ],
)
def test_runtime_settings_refuse_invalid_values(changes: dict[str, Any], reason: str) -> None:
    """Each invalid value is refused when the settings are built."""
    with pytest.raises(ValueError, match=reason):
        StudioRuntimeSettings(**changes)


def test_production_requires_route_policy_enforcement() -> None:
    """A production profile that leaves route policies unenforced is refused first."""
    with pytest.raises(ValueError, match="requires route policy enforcement"):
        StudioRuntimeSettings(deployment_profile="production", enforce_route_policies=False)


def test_production_refuses_a_principal_taken_from_a_request_header() -> None:
    """A production profile that would trust a principal header is refused."""
    with pytest.raises(ValueError, match="header principal fallback disabled"):
        StudioRuntimeSettings(
            deployment_profile="production",
            enforce_route_policies=True,
            allow_header_principal=True,
        )


@pytest.mark.parametrize("value", ["soon", "1h", "nan-ish"])
def test_environment_refuses_a_non_numeric_session_lifetime(value: str) -> None:
    """A session lifetime that is not a number stops startup with its own reason."""
    with pytest.raises(ValueError, match="browser session TTL must be numeric"):
        build_default_studio_runtime_settings(
            {"SC_NEUROCORE_STUDIO_BROWSER_SESSION_TTL_SECONDS": value}
        )


@pytest.mark.parametrize("ttl", [0, -1.0])
def test_browser_sessions_refuse_a_non_positive_lifetime(ttl: float) -> None:
    """The session manager refuses a lifetime that would expire every session at once."""
    with pytest.raises(ValueError, match="browser session TTL must be positive"):
        StudioBrowserSessionManager(ttl_seconds=ttl)


TOKEN = "issued-session-token"


@pytest.mark.parametrize(
    "authorization",
    [
        None,
        "",
        "   ",
        "Bearer",
        "Bearer   ",
        f"Basic {TOKEN}",
        f"Token {TOKEN}",
        f"Bearer\t{TOKEN}",
        f"{TOKEN}",
    ],
)
def test_only_one_bearer_token_authenticates_a_browser_session(authorization: str | None) -> None:
    """A live session's token authenticates only as ``Bearer <token>``; nothing else does."""
    clock = datetime(2026, 12, 16, tzinfo=UTC)
    manager = StudioBrowserSessionManager(
        ttl_seconds=60.0, clock=lambda: clock, token_factory=lambda: TOKEN
    )
    issued = manager.issue(Principal(principal_id="alice", roles=frozenset({"viewer"})))
    assert manager.authenticate_authorization_header(f"Bearer {issued.bearer_token}").principal
    assert manager.authenticate_authorization_header(authorization).principal is None
    session = manager.public_session(authorization)
    assert session["authenticated"] is False
    assert session["principal_id"] is None


@pytest.mark.parametrize(
    "task",
    [
        run_synthesis_process_task,
        run_multi_target_synthesis_process_task,
        run_synthesis_terminal_process_task,
    ],
)
def test_synthesis_jobs_refuse_verilog_over_two_mebibytes(tmp_path: Path, task: Any) -> None:
    """Verilog one byte over 2 MiB is refused before any tool or artefact."""
    oversized = "x" * (2 * 1024 * 1024 + 1)
    context = _context(tmp_path, "sj_oversized_verilog")
    # The terminal task reads its two evidence objects before the Verilog.
    payload = {
        "verilog": oversized,
        "target": "ice40",
        "compile_traceability": {},
        "cosim_parity": {},
    }
    # The payload parser refuses it; the synthesis module's own later bound would say otherwise.
    with pytest.raises(ValueError, match="payload field 'verilog' exceeds 2 MiB"):
        task(context, payload)
    assert not any(tmp_path.rglob("synthesis/*"))
