# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the lanes of the SC triangular recurrence where they are missing or count wrongly
"""Ask for the SC triangular recurrence on a host without accelerators and on one with a wrong Julia source."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.accel.sc_triangular_mckean import simulate_sc_triangular_mckean
from tests.julia_requirement import require_julia
from tests.studio_linked_installation import (
    SOURCE_PACKAGE,
    linked_installation,
    run_in_installation,
)
from tests.studio_reduced_interpreter import reduced_interpreter

_MODEL = "neurons/models/sc_triangular_mckean.py"
_SOURCE = "accel/julia/neurons/sc_triangular_mckean.jl"
_LIBRARIES = (
    "accel/go/neurons/mckean/libsc_triangular_mckean.so",
    "accel/mojo/neurons/libsc_triangular_mckean.so",
)
_REPORT = """
import json
from sc_neurocore.accel import sc_triangular_mckean as dispatcher
report = {"chosen": dispatcher.auto_backend(), "results": {}, "refusals": {}}
for lane in ("python", "rust", "julia", "go", "mojo"):
    try:
        result = dispatcher.simulate_sc_triangular_mckean([0.9, 0.9], v=0.75, backend=lane)
    except (RuntimeError, FloatingPointError) as error:
        report["refusals"][lane] = f"{type(error).__name__}: {error}"
    else:
        report["results"][lane] = result["events"].tolist()
print(json.dumps(report))
"""


def test_a_bare_host_computes_in_python_and_refuses_the_named_lanes(tmp_path: Path) -> None:
    """The automatic choice goes on in Python; a lane asked for by name is never replaced."""
    source = linked_installation(
        tmp_path / "installed", real_files=[_MODEL], withheld=[_SOURCE, *_LIBRARIES]
    )
    python = reduced_interpreter(tmp_path / "plain", withheld=["sc-neurocore-engine", "juliacall"])
    report = run_in_installation(source, _REPORT, interpreter=python)
    assert report == {
        "chosen": "python",
        "results": {"python": [1, 0]},
        "refusals": {
            lane: f"RuntimeError: {lane} SC triangular McKean backend is unavailable"
            for lane in ("rust", "julia", "go", "mojo")
        },
    }


def test_a_julia_source_that_counts_twice_is_refused(tmp_path: Path) -> None:
    """A step has one event or none, whatever source is installed."""
    require_julia()
    source = linked_installation(
        tmp_path / "installed", real_files=[_MODEL], withheld=[_SOURCE, *_LIBRARIES]
    )
    original = (SOURCE_PACKAGE / _SOURCE).read_text(encoding="utf-8")
    assert original.count("spikes += 1\n") == 1
    changed = original.replace("spikes += 1\n", "spikes += 2\n")
    (source / "sc_neurocore" / _SOURCE).write_text(changed, encoding="utf-8")
    report = run_in_installation(source, _REPORT)
    assert report["results"]["python"] == [1, 0]
    assert report["refusals"]["julia"] == (
        "FloatingPointError: SC triangular McKean backend returned malformed events"
    )


def test_the_choice_of_a_backend_refuses_what_none_could_run() -> None:
    """A table, a value that is not finite and an unknown name end before a backend is asked."""
    for faulty in ([[0.0, 0.0]], [0.0, float("nan")]):
        with pytest.raises(ValueError, match=" must be finite and one-dimensional$"):
            simulate_sc_triangular_mckean(faulty, backend="python")
    with pytest.raises(ValueError, match="^unknown SC triangular McKean backend: cuda$"):
        simulate_sc_triangular_mckean([0.0], backend="cuda")
