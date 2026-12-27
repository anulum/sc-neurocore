# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Waveguide crosstalk from a host without the engine

"""Ask an interpreter in which the engine is not installed for the crosstalk of waveguides."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

#: Call the methods of a new model that are named with their arguments; report what each returned.
_ANSWER = """
import json
import sys

from sc_neurocore.optics.photonic_emitter import CrosstalkModel

print(json.dumps({"answers": [
    getattr(CrosstalkModel(), name)(*arguments) for name, arguments in json.loads(sys.argv[1])
]}))
"""


def answers_without_the_engine(root: Path, *calls: tuple[str, list[Any]]) -> list[dict[str, Any]]:
    """Return what the crosstalk model answers where the engine is not installed.

    Parameters
    ----------
    root : Path
        An absent folder for the interpreter.
    *calls : tuple[str, list[Any]]
        Name of a method of ``CrosstalkModel`` and its positional arguments.

    Returns
    -------
    list[dict[str, Any]]
        One answer for each call.
    """
    python = reduced_interpreter(root, withheld=["sc-neurocore-engine"])
    answers: list[dict[str, Any]] = run_in_reduced_interpreter(python, _ANSWER, json.dumps(calls))[
        "answers"
    ]
    return answers


def coupling(gap_nm: float, length_um: float) -> tuple[float, float, float]:
    """Work out one pair of silicon waveguides in silica at 1550 nm by the coupled-mode formula.

    Parameters
    ----------
    gap_nm : float
        Distance between the waveguides.
    length_um : float
        Length on which they run side by side.

    Returns
    -------
    tuple[float, float, float]
        Coupling per micrometre, share of the power that changes over, and isolation in decibels.
    """
    decay = 2.0 * math.pi * math.sqrt(3.48**2 - 1.45**2) / 1550.0
    kappa = math.pi * 0.1 * math.exp(-gap_nm * decay) / 1.55
    share = math.sin(kappa * length_um) ** 2
    return kappa, share, -10.0 * math.log10(share)
