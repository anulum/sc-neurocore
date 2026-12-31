# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Licence validation over HTTPS

"""Validate a licence key against the public address, answered on this host.

Each key is validated in a process that reaches the address of the licence service through a local
proxy. The client, its certificate check and the refusals are the installed ones.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from sc_neurocore.license import POLAR_LICENSE_VALIDATION_ENDPOINT
from tests.loopback_https import PublicHosts, public_hosts
from tests.studio_linked_installation import REPOSITORY, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

VALIDATE = """
import json
from sc_neurocore.license import validate_license_key
try:
    status = validate_license_key("scn_key", organization_id="org_1")
    answer = {"status": status.status, "enabled": status.commercial_enabled, "id": status.license_id}
except Exception as error:
    answer = {"refused": type(error).__name__, "reason": str(error)}
print(json.dumps(answer))
"""


def _validate(root: Path, status: int, body: bytes) -> tuple[dict[str, object], PublicHosts]:
    """Validate one key against a service that gives the answer, and return what it received."""
    with public_hosts(root, {POLAR_LICENSE_VALIDATION_ENDPOINT: (status, body)}) as hosts:
        answer = run_in_installation(REPOSITORY / "src", VALIDATE, environment=hosts.environment)
    return answer, hosts


def test_a_key_is_sent_once_and_its_licence_is_read(tmp_path: Path) -> None:
    """The service receives the key with the organisation, and its answer enables the licence."""
    reply = {"valid": True, "status": "active", "license_key": {"id": "lk_1"}}
    answer, hosts = _validate(tmp_path, 200, json.dumps(reply).encode("utf-8"))
    assert answer == {"status": "active", "enabled": True, "id": "lk_1"}
    assert hosts.addresses == [POLAR_LICENSE_VALIDATION_ENDPOINT]
    assert [json.loads(body) for body in hosts.bodies] == [
        {"key": "scn_key", "organization_id": "org_1"}
    ]


@pytest.mark.parametrize(
    ("status", "body", "refusal", "reason"),
    [
        (302, b"", "ValueError", "unsupported redirect status 302"),
        (500, b"", "HTTPStatusError", "500 Internal Server Error"),
        (200, b"[1, 2, 3]", "ValueError", "response must be a JSON object"),
        (200, b'"' + b"a" * 70_000 + b'"', "ValueError", "exceeded maximum size limit"),
    ],
)
def test_an_answer_that_is_no_licence_is_refused(
    tmp_path: Path, status: int, body: bytes, refusal: str, reason: str
) -> None:
    """A redirect is not followed, and neither a fault nor a foreign body enables anything."""
    answer, hosts = _validate(tmp_path, status, body)
    assert answer["refused"] == refusal
    assert reason in str(answer["reason"])
    assert hosts.addresses == [POLAR_LICENSE_VALIDATION_ENDPOINT]


def test_without_the_http_package_a_key_names_the_extra(tmp_path: Path) -> None:
    """Only the validation of a key needs the HTTP package, and it says how to install it."""
    python = reduced_interpreter(tmp_path / "plain", withheld=["httpx"])
    with socket.socket() as nobody:
        # Where the package cannot be withheld, its request ends at this port of the host.
        nobody.bind(("127.0.0.1", 0))
        proxy = f"http://127.0.0.1:{nobody.getsockname()[1]}"
        closed = {"HTTPS_PROXY": proxy, "https_proxy": proxy, "NO_PROXY": "", "no_proxy": ""}
        answer = run_in_reduced_interpreter(python, VALIDATE, environment=closed)
    assert answer == {
        "refused": "SCDependencyError",
        "reason": "Install sc-neurocore[license] to validate commercial licence keys",
    }
