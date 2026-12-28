# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of arrays with gaps at the native correlation core

"""An array with gaps between its values, with the native correlation core and without it."""

from __future__ import annotations

import sysconfig
from pathlib import Path

from tests.engine_requirement import require_engine
from tests.studio_linked_installation import linked_installation, run_in_installation

SOURCE = Path(__file__).resolve().parents[2] / "src"

PROGRAM = """
import json
import numpy as np
from sc_neurocore.debug import sc_scope
from sc_neurocore.stochastic_doctor import diagnostics
doctor = diagnostics.StochasticDoctor()
rng = np.random.default_rng(3)
bits, words = rng.integers(0, 2, 512, dtype=np.uint8)[::2], rng.integers(0, 2**32, 64, dtype=np.uint32)[::2]
calls = {
    "correlation": lambda one: diagnostics.compute_scc(one(bits), np.ascontiguousarray(bits)),
    "precision": lambda one: list(doctor.estimate_precision(one(bits))),
    "histogram": lambda one: doctor.compute_histogram(one(bits)).tolist(),
    "scope": lambda one: sc_scope.compute_scc(one(words), np.ascontiguousarray(words)),
}
def answer(call, one):
    try:
        return call(one)
    except ValueError as error:
        return f"refused: {error}"
print(json.dumps({
    kind: {name: answer(call, one) for name, call in calls.items()}
    for kind, one in (("gaps", lambda a: a), ("copy", np.ascontiguousarray))
}))
"""


def test_the_native_core_refuses_an_array_with_gaps_and_python_reads_it(tmp_path: Path) -> None:
    """A compiled core would read the values between; the refusal names the way out.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an installation without the native core.
    """
    extension = f"stochastic_doctor/stochastic_doctor_core{sysconfig.get_config_var('EXT_SUFFIX')}"
    plain = run_in_installation(
        linked_installation(tmp_path, real_files=[], withheld=[extension]), PROGRAM
    )
    assert plain["gaps"] == plain["copy"]
    assert (plain["gaps"]["correlation"], plain["gaps"]["scope"]) == (1.0, 1.0)
    assert sum(plain["gaps"]["histogram"]) == 4
    require_engine("sc_neurocore.stochastic_doctor.stochastic_doctor_core")
    native = run_in_installation(SOURCE, PROGRAM)
    assert native["copy"] == plain["copy"]
    assert set(native["gaps"]) == {"correlation", "precision", "histogram", "scope"}
    for refusal in native["gaps"].values():
        assert refusal.startswith("refused: ")
        assert refusal.endswith("must be C-contiguous; pass np.ascontiguousarray(x)")
