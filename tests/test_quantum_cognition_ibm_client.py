# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — quantum bridge with the client of IBM Quantum
"""Run the bridge through the real client of IBM Quantum, in its testing mode.

The channel ``local`` of ``qiskit-ibm-runtime`` needs no account: the client
chooses a model of a real device and simulates it with its noise. The path of a
circuit through the client is the one a paid run takes. The environment decides
the channel, so each case runs in an interpreter of its own.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tools.host_limits import time_limit

_SOURCE = Path(__file__).resolve().parents[1] / "src"

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("qiskit_ibm_runtime") is None,
    reason="qiskit-ibm-runtime is not installed",
)


def _run(script: str, **settings: str) -> dict[str, Any]:
    """Run a script without IBM settings but the given ones; return its last JSON line."""
    ended = subprocess.run(
        [sys.executable, "-c", script],
        env={
            **{name: value for name, value in os.environ.items() if "IBM" not in name},
            "PYTHONPATH": str(_SOURCE),
            **settings,
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(300),
    )
    assert ended.returncode == 0, ended.stderr
    answer: dict[str, Any] = json.loads(ended.stdout.strip().splitlines()[-1])
    return answer


_CIRCUITS = """
import json
from sc_neurocore.quantum_cognition import FisherPosnerQuantumBridge

bridge = FisherPosnerQuantumBridge(3, backend="ibm_qiskit")
means = bridge.execute_non_local_sync([(0, 1)])
tensors = [{"Axx": 0.1 * k, "Ayy": 0.2 * k, "Azz": 0.3 * k} for k in (1, 2, 3)]
counts = bridge.execute_posner_circuit(shots=50, hf1=tensors, hf2=tensors, n_trotter=1)
print(json.dumps({"means": means.tolist(), "shots": sum(counts.values()),
                  "bits": sorted({len(bits) for bits in counts}),
                  "metadata": bridge.to_qpu_artifact_metadata()}))
"""


def test_circuits_pass_through_the_client_without_an_account() -> None:
    """Both circuits come back from the sampler, and the metadata speak of no hardware."""
    seen = _run(_CIRCUITS, SC_NEUROCORE_IBM_CHANNEL="local")
    pair, alone = seen["means"][:2], seen["means"][2]
    # 4096 shots of a noisy device model: a Bell pair has the mean 0, an idle qubit nearly 1
    assert all(abs(mean) < 0.15 for mean in pair)
    assert 0.85 < alone <= 1
    assert (seen["shots"], seen["bits"]) == (50, [8])
    assert seen["metadata"]["backend"] == "ibm_qiskit"
    assert seen["metadata"]["hardware"] is False


_REFUSED = """
import json
from sc_neurocore.quantum_cognition import FisherPosnerQuantumBridge

try:
    FisherPosnerQuantumBridge({qubits}, backend="ibm_qiskit").execute_non_local_sync([(0, 1)])
except RuntimeError as refusal:
    print(json.dumps({{"answer": str(refusal), "cause": str(refusal.__cause__)}}))
"""


def test_a_run_that_no_device_can_take_fails_with_one_sentence() -> None:
    """The client's own error stays the cause."""
    seen = _run(_REFUSED.format(qubits=5000), SC_NEUROCORE_IBM_CHANNEL="local")
    assert seen["answer"] == "The run on IBM Quantum failed."
    assert "No backend matches the criteria" in seen["cause"]


@pytest.mark.parametrize("instance", [{}, {"SC_NEUROCORE_IBM_CRN": "an-instance"}])
def test_a_refused_connection_names_what_to_check(instance: dict[str, str]) -> None:
    """The answer holds no token, and no request leaves the host for an unknown channel."""
    seen = _run(
        _REFUSED.format(qubits=2),
        SC_NEUROCORE_IBM_CHANNEL="no-such-channel",
        QISKIT_IBM_TOKEN="not-a-token",
        **instance,
    )
    assert seen["answer"] == (
        "Failed to connect to IBM Quantum. Check the token, the channel and the instance."
    )
    assert "'channel' can only be" in seen["cause"]
