# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Signed-boundary behavior of the Studio precision routes

"""Exercise the Studio request validator and generated C at signed word bounds."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings

FORMATS = [(4, 4), (4, 12), (8, 8), (16, 16)]
ROUTES = ["/api/precision", "/api/ir/cosim"]


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    """Serve both public routes through the real Studio application."""
    root: Path = tmp_path_factory.mktemp("studio-signed-minimum")
    app = create_app(
        StudioRuntimeSettings(
            job_root_path=str(root / "jobs"), audit_log_path=str(root / "audit.jsonl")
        )
    )
    with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as api:
        yield api


def _request(integer_bits: int, fraction: int) -> dict[str, object]:
    """Use an exactly representable timestep, four samples and zero drive."""
    return {
        "equations": ["dv/dt = 0.0"],
        "q_format": f"Q{integer_bits}.{fraction}",
        "init": {"v": 0.0},
        "dt": 0.125,
        "duration": 0.5,
        "current": 0.0,
    }


def _event_case(
    use: Literal["derivative", "threshold", "reset"], expression: str, minimum: int, fraction: int
) -> tuple[dict[str, object], list[int], list[int]]:
    """Derive exact output words and zero-based spike steps independently of the kernel."""
    if use == "threshold":
        return (
            {
                "init": {"v": minimum / (1 << fraction)},
                "threshold": f"v <= {expression}",
                "reset": "v = 0.0",
            },
            [0] * 4,
            [0],
        )
    if use == "reset":
        return (
            {"init": {"v": 1.0}, "threshold": "v > 0.0", "reset": f"v = {expression}"},
            [minimum] * 4,
            [0],
        )
    return {"equations": [f"dv/dt = {expression}"]}, [k * (minimum // 8) for k in range(1, 5)], []


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc is required for the native kernel")
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(("integer_bits", "fraction"), FORMATS)
@pytest.mark.parametrize("use", ["derivative", "threshold", "reset"])
@pytest.mark.parametrize("literal", [True, False], ids=["literal", "parameter"])
def test_signed_minimum_has_the_same_words_as_a_bound_parameter(
    client: TestClient,
    route: str,
    integer_bits: int,
    fraction: int,
    use: Literal["derivative", "threshold", "reset"],
    literal: bool,
) -> None:
    """Read native words and events through both public routes at the exact signed minimum."""
    minimum = -(1 << (integer_bits + fraction - 1))
    value = minimum / (1 << fraction)
    expression = f"- (+{-value!r})" if literal else "bound"
    fields, expected_words, expected_spikes = _event_case(use, expression, minimum, fraction)
    request = {**_request(integer_bits, fraction), **fields}
    if not literal:
        request["params"] = {"bound": value}
    response = client.post(route, json=request)
    assert response.status_code == 200, response.text
    observed = response.json()["fixed_result"]
    assert observed["backend"] == "bit-true-kernel"
    assert observed["words"]["state"]["v"] == expected_words
    assert observed["spikes"] == expected_spikes


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(("integer_bits", "fraction"), FORMATS)
@pytest.mark.parametrize(
    "boundary", ["below", "above", "double_negation", "unary_plus", "binary_subtraction"]
)
def test_signed_bound_diagnostic_reports_the_authored_value(
    client: TestClient, route: str, integer_bits: int, fraction: int, boundary: str
) -> None:
    """Refuse truly unrepresentable input and report the evaluated signed literal."""
    positive_bound = 1 << (integer_bits - 1)
    value = -positive_bound - 2.0**-fraction if boundary == "below" else float(positive_bound)
    expression = {
        "double_negation": f"-(-{value!r})",
        "unary_plus": f"+{value!r}",
        "binary_subtraction": f"0 - {value!r}",
    }.get(boundary, repr(value))
    request = {**_request(integer_bits, fraction), "equations": [f"dv/dt = {expression}"]}
    response = client.post(route, json=request)
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["field"] == "equations"
    assert f"literal {value!r} in " in detail["reason"]


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc is required for the native kernel")
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    ("divisor", "drive", "increment"),
    [("-128.0", 2.0, -1), ("-0.00390625", 0.125, -1024), ("1.0 + I", 1.0, 16)],
)
def test_quotient_uses_the_encoded_denominator(
    client: TestClient, route: str, divisor: str, drive: float, increment: int
) -> None:
    """Execute signed and runtime divisors through the encoded quotient path."""
    request = {
        **_request(8, 8),
        "equations": [f"dv/dt = I / ({divisor})"],
        "current": drive,
    }
    response = client.post(route, json=request)
    assert response.status_code == 200, response.text
    fixed = response.json()["fixed_result"]
    assert fixed["words"]["state"]["v"] == [step * increment for step in range(1, 5)]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    ("divisor", "params"),
    [
        ("-0.001", {}),
        ("+0.001", {}),
        ("tau", {"tau": 0.001}),
        ("tau", {"tau": -0.001}),
    ],
    ids=["negative", "positive", "positive_binding", "negative_binding"],
)
def test_precision_refuses_divisors_that_encode_to_zero(
    client: TestClient, route: str, divisor: str, params: dict[str, float]
) -> None:
    """Report an input diagnostic before running the fixed-point experiment."""
    request = {
        **_request(8, 8),
        "equations": [f"dv/dt = I / ({divisor})"],
        "params": params,
    }
    response = client.post(route, json=request)
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["field"] == "equations"
    assert "encodes to zero in Q8.8" in detail["reason"]
