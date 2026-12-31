# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bitstream diagnostics in an installation without the native core

"""Diagnose bitstreams where the package was installed without its native core."""

from __future__ import annotations

import sysconfig
from pathlib import Path

import pytest

from tests.engine_requirement import require_engine
from tests.studio_linked_installation import linked_installation, run_in_installation

SOURCE = Path(__file__).resolve().parents[2] / "src"

PROGRAM = """
import json
from importlib.util import find_spec
import numpy as np
from sc_neurocore.stochastic_doctor import diagnostics
doctor = diagnostics.StochasticDoctor()
layer = np.random.default_rng(5).integers(0, 2, size=(4, 256), dtype=np.uint8)
layer[1] = layer[0]
rare = np.zeros((2, 1_280_000), dtype=np.uint8)
rare[0, 0] = rare[1, 1] = 1
report = doctor.audit_layer("first", layer)
print(json.dumps({
    "core": find_spec("sc_neurocore.stochastic_doctor.stochastic_doctor_core") is not None,
    "answers": {
        "same": diagnostics.compute_scc(layer[0], layer[1]),
        "other": diagnostics.compute_scc(layer[2], layer[3]),
        "rare": diagnostics.compute_scc(*rare),
        "opposite": diagnostics.compute_scc(layer[2], 1 - layer[2]),
        "independent": diagnostics.compute_scc(*np.array([[1, 0, 1, 0], [1, 1, 0, 0]])),
        "precision": doctor.estimate_precision(np.array([1, 1, 1, 0], dtype=np.uint8)),
        "nothing": doctor.estimate_precision(np.array([], dtype=np.uint8)),
        "histogram": doctor.compute_histogram(layer[2], word_size=32).tolist(),
        "report": json.loads(report.to_json()),
    },
}))
"""


@pytest.mark.parametrize("also_missing", [[], ["stochastic_doctor/__init__.py"]])
def test_the_diagnostics_are_the_same_without_the_native_core(
    tmp_path: Path, also_missing: list[str]
) -> None:
    """The package loads without its extension and Python gives the answers of the native core.

    The second installation has lost the file that looks for the extension as well.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an installation without the extension.
    also_missing : list[str]
        Further files that the installation does not have.
    """
    extension = f"stochastic_doctor/stochastic_doctor_core{sysconfig.get_config_var('EXT_SUFFIX')}"
    source = linked_installation(tmp_path, real_files=[], withheld=[extension, *also_missing])
    plain = run_in_installation(source, PROGRAM)
    assert plain["core"] is False
    answers = plain["answers"]
    assert (answers["same"], answers["rare"]) == (1.0, -1.0)
    assert (answers["opposite"], answers["independent"]) == (-1.0, 0.0)
    assert -1.0 < answers["other"] < 1.0
    assert answers["nothing"] == [0.0, 0.0]
    assert answers["precision"] == pytest.approx([0.75, 0.75 * 0.25 / 4])
    assert (len(answers["histogram"]), sum(answers["histogram"])) == (33, 8)
    require_engine("sc_neurocore.stochastic_doctor.stochastic_doctor_core")
    native = run_in_installation(SOURCE, PROGRAM)
    assert native["core"] is True
    assert native["answers"] == answers
