# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Waveguide crosstalk in an installation without the engine

"""Work out the crosstalk where the engine is not installed and compare it with the engine."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from sc_neurocore.optics import CrosstalkModel
from tests.engine_requirement import require_engine
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

BANK = (4, 200.0, 10.0)
PAIRS = ([(0, 1), (1, 3)], [200.0, 400.0], [10.0, 25.0])
ANALYSE = f"""
import json
from importlib.util import find_spec
from sc_neurocore.optics import CrosstalkModel, WaveguidePair, _photonic_crosstalk as crosstalk
refusals = []
for name in ("get_crosstalk_analyzer", "get_crosstalk_bank_analyzer", "get_crosstalk_pair_analyzer"):
    try:
        getattr(crosstalk, name)()
    except ImportError as error:
        refusals.append(str(error))
model = CrosstalkModel()
pair = WaveguidePair(gap_nm=220.0, coupling_length_um=15.0)
model.add_pair(pair)
print(json.dumps({{
    "engine": find_spec("sc_neurocore_engine") is not None,
    "complete": crosstalk.has_full_photonic_crosstalk_backend(),
    "refusals": refusals,
    "bank": model.analyze_bank(*{BANK!r}),
    "pairs": model.analyze_pairs(*{PAIRS!r}),
    "released": {{
        "props": [
            pair.effective_index_diff,
            pair.coupling_coefficient,
            pair.coupling_ratio,
            pair.isolation_db,
        ],
        "bank": model.analyze_bank(5, 220.0, 15.0),
        "pairs": model.analyze_pairs([(0, 1), (1, 3)], [220.0, 440.0], [15.0, 20.0]),
    }},
}}))
"""


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Return the answers of an interpreter in which the engine is not installed."""
    folder = tmp_path_factory.mktemp("crosstalk") / "plain"
    python = reduced_interpreter(folder, withheld=["sc-neurocore-engine"])
    answers: dict[str, Any] = run_in_reduced_interpreter(python, ANALYSE)
    return answers


def test_python_works_out_the_crosstalk_without_the_engine(plain: dict[str, Any]) -> None:
    """The bank and the pairs come from Python, and each native analyser is refused by name.

    Parameters
    ----------
    plain : dict[str, Any]
        Answers of an interpreter without the engine.
    """
    assert plain["engine"] is plain["complete"] is False
    assert plain["refusals"] == [
        f"Rust photonic crosstalk {part}backend unavailable" for part in ("", "bank ", "pair ")
    ]
    bank, pairs = plain["bank"], plain["pairs"]
    assert bank["backend"] == pairs["backend"] == "python"
    assert (bank["num_near_pairs"], bank["num_far_pairs"]) == (3, 2)
    assert 0.0 < pairs["coupling_ratio"][1] < pairs["coupling_ratio"][0] < 1.0


def test_the_numbers_of_python_are_the_released_ones(plain: dict[str, Any]) -> None:
    """The crosstalk of Python keeps the bytes that it had before the module was divided.

    Parameters
    ----------
    plain : dict[str, Any]
        Answers of an interpreter without the engine.
    """
    payload = json.dumps(plain["released"], sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(payload.encode("utf-8")).hexdigest() == (
        "b7fa4265c39d04ee7e54ab2f3972f3c519c6761ca5348e66a9736dc5968e9180"
    )


def test_python_and_the_engine_give_the_same_crosstalk(plain: dict[str, Any]) -> None:
    """Every number of the bank and of the pairs agrees with the one of the Rust kernels.

    Parameters
    ----------
    plain : dict[str, Any]
        Answers of an interpreter without the engine.
    """
    require_engine()
    model = CrosstalkModel()
    for name, native in (
        ("bank", model.analyze_bank(*BANK)),
        ("pairs", model.analyze_pairs(*PAIRS)),
    ):
        assert native.pop("backend") == "rust"
        numbers = {key: value for key, value in plain[name].items() if key != "backend"}
        assert numbers.keys() == native.keys()
        for key, value in native.items():
            expected = list(value) if hasattr(value, "__len__") else value
            assert numbers[key] == pytest.approx(expected, rel=1e-9), key
