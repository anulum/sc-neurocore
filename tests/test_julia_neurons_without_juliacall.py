# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia neurons in an installation without JuliaCall

"""Ask for a Julia simulation where JuliaCall is not installed."""

from __future__ import annotations

from pathlib import Path

from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter


def test_the_simulation_names_the_missing_extra(tmp_path: Path) -> None:
    """The package loads, says that Julia is absent, and refuses a simulation with the reason.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an interpreter in which JuliaCall is not installed.
    """
    python = reduced_interpreter(tmp_path / "plain", withheld=["juliacall"])
    answer = run_in_reduced_interpreter(
        python,
        "import json\n"
        "import numpy as np\n"
        "from sc_neurocore.accel.julia import neurons\n"
        "from sc_neurocore.accel.julia.neurons import _runtime\n"
        "refusals = []\n"
        "for simulate in (neurons.simulate_mat, neurons.simulate_mckean):\n"
        "    try:\n"
        "        simulate(np.ones(3))\n"
        "    except ImportError as error:\n"
        "        refusals.append(str(error))\n"
        "print(json.dumps({'julia': _runtime.HAS_JULIA_NEURONS, 'refusals': refusals,\n"
        "    'own': neurons.is_julia_error(ValueError('of Python'))}))",
    )
    assert answer["julia"] is answer["own"] is False
    assert answer["refusals"] == ["juliacall not available; install the `julia` extra"] * 2
