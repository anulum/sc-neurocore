# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio setting limit tests

"""A Studio setting is refused at start when it could not be used, and works when accepted."""

from __future__ import annotations

from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.auth_throttle import StudioBrowserLoginThrottle
from sc_neurocore.studio.platform.preflight import run_studio_preflight
from sc_neurocore.studio.platform.sessions import StudioBrowserSessionManager
from sc_neurocore.studio.platform.settings import build_default_studio_runtime_settings
from sc_neurocore.studio.setting_limits import MAX_ADDRESS_SPACE_BYTES, MAX_DURATION_SECONDS
from sc_neurocore.studio.synthesis import EdaProcessLimits, run_synthesis
from tests.test_studio_browser_sessions import _write_identity_file

_PREFIX = "SC_NEUROCORE_STUDIO_"
_DURATIONS = {
    "JOB_TIMEOUT_SECONDS": "Studio job timeout",
    "JOB_END_SECONDS": "Studio job end time",
    "EDA_PROCESS_CPU_SECONDS": "Studio EDA process CPU limit",
    "BROWSER_SESSION_TTL_SECONDS": "Studio browser session TTL",
    "BROWSER_LOGIN_FAILURE_WINDOW_SECONDS": "Studio browser login failure window",
    "BROWSER_LOGIN_COOLDOWN_SECONDS": "Studio browser login cooldown",
}
_LONGEST = str(MAX_DURATION_SECONDS)


@pytest.mark.parametrize("value", ["nan", "inf", "1e400", "-inf", "0", "-1", "3155760001"])
@pytest.mark.parametrize("variable", _DURATIONS)
def test_the_release_check_refuses_a_duration_nothing_can_hold(variable: str, value: str) -> None:
    """The check before a release fails at the setting itself and names it."""
    report = run_studio_preflight({_PREFIX + variable: value})

    assert report.passed is False
    assert [(check.check_id, check.status, check.message) for check in report.checks] == [
        (
            "runtime_settings",
            "fail",
            f"{_DURATIONS[variable]} must be positive and at most 100 years.",
        )
    ]


@pytest.mark.parametrize("value", [0, -1, 2**63, 2**64 - 1, 2**64])
def test_an_address_space_outside_the_signed_range_is_refused(value: int) -> None:
    """The settings and the synthesis limits refuse such a ceiling, also the one that means none."""
    reason = f"EDA process memory limit must be positive and at most {MAX_ADDRESS_SPACE_BYTES}"
    with pytest.raises(ValueError, match=reason):
        build_default_studio_runtime_settings({_PREFIX + "EDA_PROCESS_MEMORY_BYTES": str(value)})
    with pytest.raises(ValueError, match=reason):
        EdaProcessLimits(address_space_bytes=value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), MAX_DURATION_SECONDS * 2])
def test_each_owner_of_a_duration_refuses_an_unusable_one(value: float) -> None:
    """Sessions, the login throttle and the synthesis limits hold the bound without the settings."""
    with pytest.raises(ValueError, match="session TTL must be positive and at most 100 years"):
        StudioBrowserSessionManager(ttl_seconds=value)
    with pytest.raises(ValueError, match="failure window must be positive and at most 100 years"):
        StudioBrowserLoginThrottle(
            max_failed_attempts=2, failure_window_seconds=value, cooldown_seconds=1.0
        )
    with pytest.raises(ValueError, match="cooldown must be positive and at most 100 years"):
        StudioBrowserLoginThrottle(
            max_failed_attempts=2, failure_window_seconds=1.0, cooldown_seconds=value
        )
    with pytest.raises(ValueError, match="CPU limit must be positive and at most 100 years"):
        EdaProcessLimits(cpu_seconds=value)


def test_logins_work_with_the_longest_durations(tmp_path: Path) -> None:
    """A login succeeds and a lockout holds when every duration is the longest one accepted."""
    identity_path = tmp_path / "identities.json"
    _write_identity_file(identity_path)
    settings = build_default_studio_runtime_settings(
        {
            _PREFIX + "ALLOW_HEADER_PRINCIPAL": "false",
            _PREFIX + "ENFORCE_ROUTE_POLICIES": "true",
            _PREFIX + "IDENTITY_FILE": str(identity_path),
            _PREFIX + "BROWSER_LOGIN_MAX_FAILURES": "2",
            **{_PREFIX + variable: _LONGEST for variable in _DURATIONS},
        }
    )
    client = TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    )

    def login(password: str) -> int:
        body = {"username": "operator", "password": password}
        return client.post("/api/studio/auth/login", json=body).status_code

    assert login("browser-password") == 200
    assert [login("wrong"), login("wrong"), login("browser-password")] == [401, 429, 429]


def test_synthesis_runs_under_the_largest_accepted_ceilings() -> None:
    """The largest ceilings the limits accept can be given to the real Yosys process."""
    limits = EdaProcessLimits(
        cpu_seconds=MAX_DURATION_SECONDS, address_space_bytes=MAX_ADDRESS_SPACE_BYTES
    )
    source = "module top(input wire a, output wire y);\n  assign y = ~a;\nendmodule\n"

    assert run_synthesis(source, "ice40", process_limits=limits)["success"] is True
