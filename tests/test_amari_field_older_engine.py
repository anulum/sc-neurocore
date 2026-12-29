# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The neural field beside an engine of an earlier release

"""An engine is a lane of the field only if its field takes the parameters.

The engine package before 4.0 has a field too, but its constructor takes the number of sites only. The
test asks the installed engine. Where ``SC_NEUROCORE_AMARI_ENGINE_ROOT`` names a folder with the
engine 3.16.0 of the package index, it asks that one instead.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tools.host_limits import time_limit

_FOLDER = "SC_NEUROCORE_AMARI_ENGINE_ROOT"
_ASK = """
import json
import sc_neurocore_engine as engine
from sc_neurocore.accel import amari_field as lanes

batch = {"u_init": [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0], "currents": [1.0, 0.5]}
refusal = ""
try:
    lanes.simulate_amari_field(**batch, backend="rust")
except RuntimeError as error:
    refusal = str(error)
chosen = lanes.auto_backend()
traces = {name: lanes.simulate_amari_field(**batch, backend=name) for name in ("auto", chosen)}
answer = {
    "engine": engine.__file__,
    "field": engine.AmariNeuralField.__text_signature__,
    "available": lanes.backend_available("rust"),
    "refusal": refusal,
    "chosen": chosen,
    "traces": {name: trace["states"].tolist() for name, trace in traces.items()},
}
print(json.dumps(answer))
"""


def test_an_engine_is_a_lane_only_if_its_field_takes_the_parameters() -> None:
    """An engine of fixed parameters is passed over by the choice and refused when asked by name."""
    root = os.environ.get(_FOLDER)
    paths = [*filter(None, [root, os.environ.get("PYTHONPATH")])]
    child = subprocess.run(
        [sys.executable, "-B", "-c", _ASK],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)},
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )
    assert child.returncode == 0, child.stderr
    answer = json.loads(child.stdout.splitlines()[-1])
    if root is not None:
        assert Path(answer["engine"]).is_relative_to(Path(root).resolve())
        assert answer["field"] == "(n=64)"
    configurable = "tau" in answer["field"]
    assert answer["available"] is configurable
    assert answer["refusal"] == ("" if configurable else "rust Amari field backend is unavailable")
    assert configurable or answer["chosen"] != "rust"
    assert answer["traces"]["auto"] == answer["traces"][answer["chosen"]]
