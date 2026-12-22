# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — HDF5 and Julia in one test process

"""Check that a test run can read HDF5 files although Julia runs in the same process.

An ``h5py`` built from source uses the HDF5 library of the distribution. Debian's and
Ubuntu's needs their ``libcurl``. Julia brings another build of ``libcurl`` with the same
name, and the first one loaded serves the whole process.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.julia_requirement import require_julia


def test_hdf5_and_julia_work_in_one_process(tmp_path: Path) -> None:
    """HDF5 is loaded before Julia, and both compute afterwards."""
    julia = require_julia()
    h5py = pytest.importorskip("h5py")
    loaded = list(sys.modules)
    assert loaded.index("h5py") < loaded.index(julia.__name__)
    with h5py.File(tmp_path / "counts.h5", "w") as counts:
        counts["spikes"] = [3, 0, 2]
    with h5py.File(tmp_path / "counts.h5", "r") as counts:
        assert counts["spikes"][()].tolist() == [3, 0, 2]
    assert julia.Main.seval("sum([3, 0, 2])") == 5
