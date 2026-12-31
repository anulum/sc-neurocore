# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the notebook that compares bit flips in two encodings

"""Notebook 42 measures its error rates with the fault injector and claims no more than that."""

from __future__ import annotations

from tests.notebook_support import notebook_cells, run_notebook

NAME = "42_fault_tolerance_theatre.ipynb"

BEFORE = """
import cProfile
profile = cProfile.Profile()
profile.enable()
"""
REPORT = """
profile.disable()
import json, pstats
from sc_neurocore.utils.fault_injection import FaultInjector
code = FaultInjector.inject_bit_flips.__code__
entry = (code.co_filename, code.co_firstlineno, code.co_name)
print(json.dumps({
    "calls": pstats.Stats(profile).stats[entry][1],
    "rates": len(bers),
    "trials": int(trials),
    "errors": [float(sc_errs[0]), float(sc_errs[-1])],
    "spikes": int(spikes),
}))
"""


def test_fault_tolerance_theatre_refuses_fixed_point_overclaim() -> None:
    """The text names the injector and says what the comparison does not prove."""
    cells = notebook_cells(NAME)
    text = "\n".join(cell["source"] for cell in cells)

    assert "production `FaultInjector.inject_bit_flips`" in text
    assert "Does not prove" in text
    assert "Superiority over fixed-point arithmetic" in text
    assert "float + relative noise" not in text
    assert all("id" in cell for cell in cells)


def test_fault_tolerance_theatre_calls_real_fault_injector() -> None:
    """A profile of the run counts one injection for each rate, trial and encoding."""
    outcome = run_notebook(NAME, REPORT, before=BEFORE)
    assert outcome["calls"] == outcome["rates"] * outcome["trials"] * 2
    lowest, highest = outcome["errors"]
    assert highest > lowest
    assert outcome["spikes"] > 0
