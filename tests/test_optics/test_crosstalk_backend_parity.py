# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The engine and Python agree on waveguide crosstalk

"""The installed engine gives the crosstalk that Python works out on a host without the engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.optics.photonic_emitter import CrosstalkModel
from tests.crosstalk_without_the_engine import answers_without_the_engine
from tests.engine_requirement import require_engine

#: Banks by waveguides, gap, length, wavelength, core index and cladding index: the usual one, one
#: whose gap leaves nothing measurable of the light, touching waveguides, a single pair, no pair,
#: and a low-contrast guide at another wavelength.
BANKS: list[list[Any]] = [
    [6, 250.0, 12.0, 1550.0, 3.48, 1.45],
    [4, 3000.0, 10.0, 1550.0, 3.48, 1.45],
    [5, 0.0, 7.0, 1550.0, 3.48, 1.45],
    [2, 200.0, 0.0, 1550.0, 3.48, 1.45],
    [1, 200.0, 10.0, 1550.0, 3.48, 1.45],
    [7, 400.0, 30.0, 1310.0, 1.9, 1.45],
]
#: Four pairs with a gap and a length each, at the default and at another wavelength and guide.
PAIRS: list[list[Any]] = [
    [
        [[0, 1], [1, 2], [0, 2], [3, 4]],
        [200.0, 300.0, 500.0, 150.0],
        [10.0, 15.0, 20.0, 5.0],
        *guide,
    ]
    for guide in ((1550.0, 3.48, 1.45), (1310.0, 1.9, 1.45))
]


def _assert_agree(native: dict[str, Any], python: dict[str, Any]) -> None:
    """Require the same answer from both sides, apart from the name of the backend.

    Parameters
    ----------
    native : dict[str, Any]
        Answer of the engine.
    python : dict[str, Any]
        Answer of the host without the engine.
    """
    assert (native.pop("backend"), python.pop("backend")) == ("rust", "python")
    assert native.keys() == python.keys()
    for name, value in python.items():
        # The two mathematical libraries may round a sine or a logarithm differently.
        assert native[name] == pytest.approx(value, rel=1e-9, abs=1e-12), name


class TestBackendParity:
    """Both sides solve the same coupled-mode equations, so their answers agree."""

    def test_analyze_bank_rust_matches_python(self, tmp_path: Path) -> None:
        """Every number of a bank is the same from the engine and from Python.

        Parameters
        ----------
        tmp_path : Path
            Folder of the test, for an interpreter in which the engine is not installed.
        """
        require_engine()
        calls = [("analyze_bank", bank) for bank in BANKS]
        for bank, python in zip(
            BANKS, answers_without_the_engine(tmp_path / "plain", *calls), strict=True
        ):
            _assert_agree(CrosstalkModel().analyze_bank(*bank), python)

    def test_analyze_pairs_rust_matches_python(self, tmp_path: Path) -> None:
        """Every number of a list of pairs is the same from the engine and from Python.

        Parameters
        ----------
        tmp_path : Path
            Folder of the test, for an interpreter in which the engine is not installed.
        """
        require_engine()
        calls = [("analyze_pairs", pairs) for pairs in PAIRS]
        for pairs, python in zip(
            PAIRS, answers_without_the_engine(tmp_path / "plain", *calls), strict=True
        ):
            _assert_agree(CrosstalkModel().analyze_pairs(*pairs), python)
