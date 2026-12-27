# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the NIR bridge package entry points reach every path

"""The NIR bridge package entry points with and without the optional NIR library.

``nir_bridge/__init__.py`` is measured by the main coverage union. Its NIR import is
guarded: the package itself imports everywhere, and only the conversions need the
library. The snnTorch directions of a host that has the framework are exercised by
``tests/test_nir_bridge/test_snntorch_bridge.py`` through these same entry points.
"""

from __future__ import annotations

from pathlib import Path

import nir
import numpy as np
import pytest

import sc_neurocore.nir_bridge as nir_bridge
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

WITHOUT_NIR = """
import json

import sc_neurocore.nir_bridge as bridge


def refusal(convert, *arguments):
    try:
        convert(*arguments)
    except ImportError as error:
        return str(error)


print(
    json.dumps(
        {
            "classes": [bridge.SCNetwork, bridge.SCNNetwork],
            "from_nir": refusal(bridge.from_nir, "model.nir"),
            "to_nir": refusal(bridge.to_nir, object()),
            "from_snntorch": refusal(bridge.from_snntorch, object(), object()),
            "to_snntorch": refusal(bridge.to_snntorch, object()),
            "profiles": len(bridge.available_hardware_profiles()),
        }
    )
)
"""


def _graph() -> nir.NIRGraph:
    """Return one integrator behind a single weight, a graph of another tool."""
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([1])}),
            "linear": nir.Linear(weight=np.array([[1.0]])),
            "if": nir.IF(r=np.ones(1), v_threshold=np.ones(1)),
            "output": nir.Output(output_type={"output": np.array([1])}),
        },
        edges=[("input", "linear"), ("linear", "if"), ("if", "output")],
    )


def test_without_the_nir_library_every_conversion_names_it(tmp_path: Path) -> None:
    """The package imports, offers what needs no library and refuses the rest."""
    python = reduced_interpreter(tmp_path / "plain", withheld=["nir"])
    answer = run_in_reduced_interpreter(python, WITHOUT_NIR)
    from_nir, to_nir = answer.pop("from_nir"), answer.pop("to_nir")
    assert from_nir == to_nir
    assert "pip install nir" in from_nir
    assert answer == {
        "classes": [None, None],
        "from_snntorch": "No module named 'nir'",
        "to_snntorch": "No module named 'nir'",
        "profiles": len(nir_bridge.available_hardware_profiles()),
    }


def test_both_directions_keep_the_options_they_are_given(tmp_path: Path) -> None:
    """The timestep and the reset reach the network, and the file holds its graph."""
    source, target = tmp_path / "source.nir", tmp_path / "target.nir"
    nir.write(source, _graph())
    drive = {"input": np.array([1.4])}

    runs = {}
    for reset_mode in ("subtract", "reset"):
        network = nir_bridge.from_nir(source, dt=0.5, reset_mode=reset_mode)
        assert type(network) is nir_bridge.SCNetwork is nir_bridge.SCNNetwork
        runs[reset_mode] = np.ravel(network.run(drive, steps=6)["output"]).tolist()
    # 0.7 a step against a threshold of 1: the remainder is kept or lost.
    assert runs == {"subtract": [0, 1, 1, 0, 1, 1], "reset": [0, 1, 0, 1, 0, 1]}

    network = nir_bridge.from_nir(source, dt=0.5, reset_mode="reset")
    returned = nir_bridge.to_nir(network, path=target)
    assert set(nir.read(target).nodes) == set(returned.nodes) == set(_graph().nodes)
    # The written file records the options, so reading it needs none.
    again = nir_bridge.from_nir(target)
    assert np.ravel(again.run(drive, steps=6)["output"]).tolist() == runs["reset"]


def test_a_missing_implementation_without_a_recorded_error_is_still_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An import of the package always records why an implementation is missing.

    No import leaves the state that is set up here, so only this test reaches the two guards.
    """
    monkeypatch.setattr(nir_bridge, "_NIR_IMPORT_ERROR", None)
    monkeypatch.setattr(nir_bridge, "_from_nir_impl", None)
    monkeypatch.setattr(nir_bridge, "_to_nir_impl", None)

    with pytest.raises(ImportError, match="NIR import failed"):
        nir_bridge.from_nir("graph.nir")
    with pytest.raises(ImportError, match="NIR import failed"):
        nir_bridge.to_nir(object())
