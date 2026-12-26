# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Quantisation in an installation without PyTorch

"""Quantise weights where PyTorch is not installed."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sc_neurocore import qat
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter


def test_the_package_offers_what_works_without_pytorch(tmp_path: Path) -> None:
    """Three names remain, and the ternary weights are those of a complete installation.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an interpreter in which PyTorch is not installed.
    """
    python = reduced_interpreter(tmp_path / "plain", withheld=["torch"])
    answer = run_in_reduced_interpreter(
        python,
        "import json\n"
        "import numpy as np\n"
        "from sc_neurocore import qat\n"
        "weights = np.array([[0.9, -0.05], [-0.7, 0.4]])\n"
        "print(json.dumps({'names': qat.__all__, 'present': [hasattr(qat, n) for n in qat.__all__],\n"
        "    'linear': hasattr(qat, 'LSQLinear'),\n"
        "    'ternary': qat.TernaryWeights().quantize(weights).tolist()}))",
    )
    assert answer["names"] == ["QuantizedSNNLayer", "quantize_aware_train_step", "TernaryWeights"]
    assert answer["present"] == [True, True, True]
    assert answer["linear"] is False
    weights = np.array([[0.9, -0.05], [-0.7, 0.4]])
    assert answer["ternary"] == qat.TernaryWeights().quantize(weights).tolist()
