# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (smoke) from former test_catalogue_formal.py

"""Smoke tests of the formal catalogue."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess

import pytest

from tests.catalogue_formal_support import CATALOGUE
from tools.host_limits import time_limit


@pytest.mark.parametrize(
    "sby_name",
    [
        "sc_lapicque.sby",
        "sc_perfect_integrator.sby",
        "sc_perfect_integrator_naud_gerstner_2012.sby",
        "sc_quadratic_if.sby",
        "sc_quadratic_if_latham_2000.sby",
        "sc_dpineuron.sby",
        "sc_integerqifneuron.sby",
        "sc_mccullochpittsneuron.sby",
        "sc_poissonneuron.sby",
        "sc_glif.sby",
        "sc_medvedev_map.sby",
        "sc_wongwangunit.sby",
    ],
)
def test_catalogue_formal_smoke_pass(sby_name: str, tmp_path: Path) -> None:
    """Run a compact subset of catalogue SymbiYosys jobs end-to-end, beside the catalogue.

    Other tests read the folder of the catalogue, so no job writes there.
    """
    if shutil.which("sby") is None:
        pytest.skip("sby not on PATH")
    sby_path = CATALOGUE / sby_name
    assert sby_path.is_file()
    sby_text = sby_path.read_text(encoding="utf-8")
    engine = re.search(r"^smtbmc (z3|yices|cvc5)$", sby_text, re.MULTILINE)
    assert engine is not None, "the job names no solver"
    solver = "yices-smt2" if engine[1] == "yices" else engine[1]
    if shutil.which(solver) is None:
        pytest.skip(f"{solver} not on PATH")
    # The DPI job's wider saturating datapath needs about 8 minutes of cvc5
    # time and 5 GB (933 s wall measured on a loaded workstation), so it gets
    # twice that; the other jobs finish in seconds.
    limit = time_limit(1800 if sby_name == "sc_dpineuron.sby" else 120)
    work = tmp_path / "job"
    proc = subprocess.run(
        ["sby", "-d", str(work), sby_name],
        cwd=CATALOGUE,
        capture_output=True,
        text=True,
        timeout=limit,
        check=False,
    )
    combined = (proc.stdout or "") + (proc.stderr or "")
    assert "DONE (PASS" in combined, combined[-2000:]
    assert (work / "PASS").is_file()
