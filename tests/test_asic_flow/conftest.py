# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One routed layout for all tests of the ASIC flow

"""Lay the small design out once in each open process and share the result."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.test_asic_flow.layout_support import (
    BANK,
    OPEN_PROCESSES,
    Layout,
    bank_design,
    process_files,
)
from tools.asic_flow_record import Case, run


@pytest.fixture(scope="session", params=OPEN_PROCESSES, ids=lambda process: process.value)
def layout(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Layout:
    """Synthesise, place, route, judge and compare ``bank`` as a recorded run does."""
    pdk = process_files(request.param)
    source = tmp_path_factory.mktemp("source") / "bank.sv"
    source.write_text(BANK, encoding="utf-8")
    folder = tmp_path_factory.mktemp(request.param.value)
    case = Case(request.param, Path(source.name), bank_design())
    record = run(case, source, folder, threads=4, pdk_root=Path(os.environ["PDK_ROOT"]))
    return Layout(folder, pdk, case, source, record)
