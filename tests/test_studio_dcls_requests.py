# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — requests to the DCLS evaluation of the Studio

"""The DCLS evaluation answers every admitted request and names the fault of the others."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from starlette.testclient import TestClient

from sc_neurocore.scpn.dcls_tent_kernel import dcls_max_forward_q88
from sc_neurocore.studio.app import create_app

ROUTE = "/api/dcls/evaluate"
WORDS = st.integers(-32768, 32767)


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Provide the real Studio application."""
    return TestClient(create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})


@pytest.mark.parametrize(
    ("body", "place", "limit"),
    [
        ({"centre_q88": 32768}, ["centre_q88"], {"le": 32767}),
        ({"sigma_q88": 32768}, ["sigma_q88"], {"le": 32767}),
        ({"weights_q88": [0, 32768]}, ["weights_q88", 1], {"le": 32767}),
        ({"weights_q88": [-32769]}, ["weights_q88", 0], {"ge": -32768}),
    ],
)
def test_a_number_that_is_no_word_is_refused_at_its_place(
    client: TestClient, body: dict[str, Any], place: list[Any], limit: dict[str, int]
) -> None:
    """A centre above 32767 ended in a server fault before."""
    response = client.post(ROUTE, json=body)
    assert response.status_code == 422, response.text
    [fault] = response.json()["detail"]
    assert (fault["loc"], fault["ctx"]) == (["body", *place], limit)


@pytest.mark.parametrize("field", ["spikes", "weights_q88"])
def test_a_vector_holds_one_to_256_taps(client: TestClient, field: str) -> None:
    """The limit of ``n_taps`` holds for the vectors as well."""
    assert client.post(ROUTE, json={field: [1] * 256}).status_code == 200
    for vector, kind in (([], "too_short"), ([1] * 257, "too_long")):
        response = client.post(ROUTE, json={field: vector})
        assert response.status_code == 422, response.text
        [fault] = response.json()["detail"]
        assert (fault["loc"], fault["type"]) == (["body", field], kind)


@pytest.mark.parametrize(
    ("body", "taps"),
    [
        ({"spikes": [1, 0, 1]}, 3),
        ({"weights_q88": [256] * 12}, 12),
        ({"spikes": [1, 1], "weights_q88": [256, 0]}, 2),
        ({"spikes": [1, 1], "n_taps": 2}, 2),
        ({"n_taps": 5}, 5),
        ({}, 8),
    ],
)
def test_the_profile_shows_the_taps_of_the_contraction(
    client: TestClient, body: dict[str, Any], taps: int
) -> None:
    """The gates of the answer belong to the vectors that were contracted."""
    response = client.post(ROUTE, json=body)
    assert response.status_code == 200, response.text
    profile, forward = response.json()["profile"], response.json()["forward"]
    assert (profile["n_taps"], len(profile["gates"])) == (taps, taps)
    assert forward["active_tap_count"] == sum(body.get("spikes", [1] * taps))


@pytest.mark.parametrize("field", ["spikes", "weights_q88"])
def test_a_stated_number_of_taps_has_to_agree(client: TestClient, field: str) -> None:
    """A profile of eight taps beside a contraction of three would mislead the reader."""
    response = client.post(ROUTE, json={field: [1, 1, 1], "n_taps": 8})
    assert response.status_code == 400
    assert response.json() == {"detail": "n_taps is 8, but the vectors hold 3 taps"}


@settings(max_examples=40, deadline=None)
@given(data=st.data())
def test_any_admitted_request_gives_the_contraction_of_the_kernel(
    client: TestClient, data: st.DataObject
) -> None:
    """Every spike number and every word is answered, and all live backends agree."""
    taps = data.draw(st.integers(1, 12))
    spikes = data.draw(st.lists(st.integers(-(2**70), 2**70), min_size=taps, max_size=taps))
    weights = data.draw(st.lists(WORDS, min_size=taps, max_size=taps))
    centre, sigma = data.draw(st.integers(0, 32767)), data.draw(st.integers(1, 32767))
    response = client.post(
        ROUTE,
        json={
            "spikes": spikes,
            "weights_q88": weights,
            "centre_q88": centre,
            "sigma_q88": sigma,
        },
    )
    assert response.status_code == 200, response.text
    forward = response.json()["forward"]
    expected = dcls_max_forward_q88(spikes, weights, centre, sigma)
    assert forward["bit_exact"] is True
    assert (
        forward["reference_output_q88"],
        forward["active_tap_count"],
        forward["max_gate_q88"],
        forward["overflow"],
    ) == (
        expected.output_q88,
        expected.active_tap_count,
        expected.max_gate_q88,
        expected.overflow,
    )
