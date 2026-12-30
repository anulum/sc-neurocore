# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSCC from former test_sc_scope.py

"""Hold the correlation of two packed streams to one value in both installations.

One program runs in this source tree, which uses the native core where that is built, and in an
installation that has no native core. The second answer is compared with values worked out from
the counted ones, and the first must be the same to the last bit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.studio_linked_installation import linked_installation, run_in_installation

SOURCE = Path(__file__).resolve().parents[2] / "src"

PROGRAM = """
import json
from importlib.util import find_spec
import numpy as np
from sc_neurocore.debug.sc_scope import compute_scc

def correlation(a, b):
    return compute_scc(np.array(a, dtype=np.uint32), np.array(b, dtype=np.uint32))

rare = np.zeros((2, 40_000), dtype=np.uint32)
rare[0, 0] = rare[1, -1] = 1
random = np.random.default_rng(42).integers(0, 2**32, size=(2, 40, 7), dtype=np.uint32)
print(json.dumps({
    "package": find_spec("sc_neurocore.stochastic_doctor") is not None,
    "answers": {
        "empty": correlation([], []),
        "unequal": correlation([1], [1, 2]),
        "silent": correlation([0, 0], [0, 0]),
        "same": correlation([0x0000FFFF, 0xFFFF0000], [0x0000FFFF, 0xFFFF0000]),
        "same word": correlation([0x0000FFFF], [0x0000FFFF]),
        "disjoint": correlation([0x0000FFFF, 0], [0xFFFF0000, 0]),
        "independent": correlation([0x0000FFFF], [0x00FF00FF]),
        "third": correlation([0x0000FFFF], [0x000FFF00]),
        "less a third": correlation([0x0000FFFF], [0x00FFF000]),
        "dense": correlation([0x00FFFFFF], [0xFFFFFF00]),
        "three words": correlation([0x0000FFFF] * 3, [0x000FFF00] * 3),
        "rare": correlation(*rare),
        "rarely silent": correlation(*~rare),
        "random": [correlation(a, b) for a, b in zip(*random)],
    },
}))
"""


@pytest.fixture(scope="module")
def answers(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Return the correlations where the native core is not installed.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Source of a folder for the installation.

    Returns
    -------
    dict[str, Any]
        One entry for each pair of streams.
    """
    source = linked_installation(
        tmp_path_factory.mktemp("scope"), real_files=[], withheld=["stochastic_doctor"]
    )
    answer = run_in_installation(source, PROGRAM)
    assert answer["package"] is False
    found: dict[str, Any] = answer["answers"]
    return found


@pytest.mark.parametrize(
    ("pair", "value"),
    [
        ("empty", 0.0),
        ("unequal", 0.0),
        ("silent", 0.0),
        ("same", 1.0),
        ("same word", 1.0),
        ("disjoint", -1.0),
        # Half of the bits and half of the bits share a quarter, as independent streams do.
        ("independent", 0.0),
        # Shares 16/32 and 12/32: 8/32 in common is 1/16 above their product, of 3/16 at most.
        ("third", 1 / 3),
        # The same shares with 4/32 in common are 1/16 below it.
        ("less a third", -1 / 3),
        # Two shares of 24/32 cannot have less than the 16/32 in common that they have.
        ("dense", -1.0),
        ("three words", 1 / 3),
        # One event in each of two streams of 1,280,000 bits, at different places.
        ("rare", -1.0),
        ("rarely silent", -1.0),
    ],
)
def test_the_correlation_follows_from_the_counted_ones(
    answers: dict[str, Any], pair: str, value: float
) -> None:
    """Each pair gives the value worked out from its shares.

    Parameters
    ----------
    answers : dict[str, Any]
        Correlations without the native core.
    pair : str
        Name of the pair.
    value : float
        Its correlation.
    """
    assert answers[pair] == pytest.approx(value, abs=1e-15)


def test_this_source_tree_gives_the_same_correlations(answers: dict[str, Any]) -> None:
    """Forty random pairs of seven words, an odd number, agree with the native core where it is built.

    Parameters
    ----------
    answers : dict[str, Any]
        Correlations without the native core.
    """
    assert all(-1.0 < value < 1.0 for value in answers["random"])
    assert run_in_installation(SOURCE, PROGRAM)["answers"] == answers
