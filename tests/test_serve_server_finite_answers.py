# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Answers of the inference server that JSON can hold

"""Ask a served network for steps with and without a finite result.

The network is a real graph with one weight of ten billion, so finite inputs reach beyond the
largest number. JSON has no infinity and no NaN; the server says what happened instead of
sending a text that a JSON reader refuses.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Iterator
from http.client import HTTPConnection

import nir
import numpy as np
import pytest

from sc_neurocore.nir_bridge import from_nir
from sc_neurocore.serve import SpikeServer
from tools.host_limits import time_limit


@pytest.fixture
def port() -> Iterator[int]:
    """Serve the graph on a free port of this host and give the port."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free: int = probe.getsockname()[1]
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "scale": nir.Linear(weight=np.diag([1e10, 1.0])),
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[("input", "scale"), ("scale", "output")],
    )
    server = SpikeServer(from_nir(graph), port=free)
    server.start(blocking=False)
    yield free
    server.stop()


def _step(port: int, values: list[float]) -> tuple[int, object]:
    """Send one step and return the status and the answer, read as strict JSON."""

    def refuse(name: str) -> None:
        """Refuse the names that Python reads and JSON does not know."""
        raise AssertionError(f"{name} is not JSON")

    connection = HTTPConnection("127.0.0.1", port, timeout=time_limit(60))
    connection.request("POST", "/step", json.dumps({"inputs": {"input": values}}))
    response = connection.getresponse()
    answer: object = json.loads(response.read(), parse_constant=refuse)
    connection.close()
    return response.status, answer


# NumPy says that the weight of ten billion overflows. The server looks at the result itself.
@pytest.mark.filterwarnings("ignore:overflow encountered in matmul:RuntimeWarning")
def test_a_step_without_a_finite_result_is_answered_as_a_fault(port: int) -> None:
    """An overflow is reported, and the next step with a finite result is answered as before."""
    fault = {"error": "The network step gave a value that is not a finite number."}
    assert _step(port, [2.0, 3.0]) == (200, {"outputs": {"output": [2e10, 3.0]}, "timestep": 1})
    assert _step(port, [1e300, 3.0]) == (500, fault)
    assert _step(port, [-1e300, 3.0]) == (500, fault)
    assert _step(port, [1.0, 1e300]) == (200, {"outputs": {"output": [1e10, 1e300]}, "timestep": 4})
