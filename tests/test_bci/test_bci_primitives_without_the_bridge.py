# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The closed BCI loop in an installation without the learning bridge

"""Run the closed loop where the package has no bridge to the native learning rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.studio_linked_installation import linked_installation, run_in_installation


def test_the_loop_adapts_in_python_without_the_bridge(tmp_path: Path) -> None:
    """Channels that spiked gain a hundredth, less the decay that all channels have.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an installation without the bridge.
    """
    source = linked_installation(tmp_path, real_files=[], withheld=["_native/learning_bridge.py"])
    answer = run_in_installation(
        source,
        "import json\n"
        "import numpy as np\n"
        "from sc_neurocore.bci_studio.bci_primitives import (\n"
        "    BCIClosedLoopPrimitive, BCIFrame, BCIPrimitiveConfig\n"
        ")\n"
        "loop = BCIClosedLoopPrimitive(BCIPrimitiveConfig(channels=4))\n"
        "samples = np.array([0.0, 3.0, -4.0, 0.5], dtype=np.float32)\n"
        "result = loop.process_frame(BCIFrame(samples=samples, reward=1.0))\n"
        "print(json.dumps({'layer': loop.layer, 'spikes': result.spikes.tolist(),\n"
        "    'weights': loop.weights.tolist()}))",
    )
    assert answer["layer"] is None
    assert answer["spikes"] == [[0, 1, 1, 1]]
    assert answer["weights"] == pytest.approx([0.998, 1.009, 1.009, 1.009])
