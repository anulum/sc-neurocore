# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio overlay admission and timestamp preservation

"""Exercise trace import through the production Studio HTTP route."""

import pytest

from tests.studio_endpoints_support import TestClient
from tests.studio_endpoints_support import client as client


def test_preserves_explicit_irregular_time_and_voltage(client: TestClient) -> None:
    """Return exact finite times and voltages through the declared API."""
    time = [-0.4, -0.3, 2e-25, 3.5e-11, 0.19, 1.7, 2.33, 3.9, 4.01, 55.54]
    voltage = [-1e-19, -3.4e-22, 2.5e-21, 1.25e-12, 0.19, 1.7, 2.33, 3.9, 4.01, 55.54]
    response = client.post("/api/import-trace", json={"time": time, "voltage": voltage, "dt": 0.7})
    assert response.status_code == 200, response.text
    assert response.json()["time"] == time
    assert response.json()["voltage"] == voltage
    assert response.json()["spikes"] == [8]


def test_a_voltage_only_trace_uses_the_legacy_fallback_clock(client: TestClient) -> None:
    """Keep a zero-origin clock when the caller only supplies voltages."""
    response = client.post("/api/import-trace", json={"voltage": [0, 0, 0]})
    assert response.status_code == 200, response.text
    assert response.json()["time"] == [0.0, 0.1, 0.2]
    assert response.json()["stats"] == dict(mean=0, std=0, min=0, max=0, threshold_estimate=0)


@pytest.mark.parametrize(
    ("payload", "diagnostic"),
    [
        ('{"voltage":[1,2],"time":[1]}', "one time value"),
        ('{"voltage":[1,2],"time":"0,1"}', "one time value"),
        ('{"voltage":[1,2],"time":[1,0]}', "increase strictly"),
        ('{"voltage":[1,2],"time":[0,0]}', "increase strictly"),
        ('{"voltage":[1,2],"time":[0,1e309]}', "finite numbers"),
        ('{"voltage":[1,1e309]}', "finite numbers"),
        ('{"voltage":[true]}', "finite numbers"),
        ('{"voltage":[2],"dt":0}', "positive"),
        ('{"voltage":[2],"dt":"0.1"}', "finite numbers"),
        ('{"voltage":[2,2,2],"dt":1e308}', "non-finite timestamp"),
        ('{"voltage":[0,1.79e308]}', "threshold exceeds"),
        ('{"voltage":[' + str(10**309) + "]}", "finite numbers"),
    ],
)
def test_rejects_invalid_clock_or_signal(client: TestClient, payload: str, diagnostic: str) -> None:
    """Reject malformed observations before they can be displayed or serialised."""
    response = client.post(
        "/api/import-trace", content=payload, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422, response.text
    assert diagnostic in response.json()["detail"]
