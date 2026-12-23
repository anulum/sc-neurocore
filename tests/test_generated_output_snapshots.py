# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that hold the full text of generated files and reports

"""The text that a user receives is compared with an approved copy, line by line.

The approved copies are in ``tests/__snapshots__/test_generated_output_snapshots.ambr``. When a
change of the text is intended, write them again with ``--snapshot-update`` and read the
difference before the commit: these tests see that the text changed, not whether it is right.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from syrupy.assertion import SnapshotAssertion

from sc_neurocore.compiler.intelligence.compliance_matrix import (
    format_compliance_report,
    generate_compliance_matrix,
)
from sc_neurocore.compiler.verilog_compiler_config import Q88
from sc_neurocore.hdl_gen.bus_interface import generate_register_map
from sc_neurocore.model_zoo.model_zoo import (
    AdExPlugin,
    DocGenerator,
    LIFPlugin,
    PluginRegistry,
)
from tests.cli_test_support import run_cli


def test_the_compile_command_writes_the_approved_files(
    tmp_path: Path, snapshot: SnapshotAssertion
) -> None:
    """Two coupled equations give the same RTL, testbench and HLS source, and no other file."""
    status = run_cli(
        "compile",
        "dv/dt = v - v*v*v/3 - w + I; dw/dt = 0.08 * (v + 0.7 - 0.8*w)",
        *("--threshold", "v > 1.0", "--reset", "v = -1.0", "--module-name", "fitzhugh_nagumo"),
        *("--target", "ice40", "--testbench", "--emit-hls", "--output", str(tmp_path)),
    )
    assert status == 0
    written = {
        file.relative_to(tmp_path).as_posix(): file.read_text(encoding="utf-8")
        for file in tmp_path.rglob("*")
        if file.is_file()
    }
    assert sorted(written) == [
        "fitzhugh_nagumo.hls.cpp",
        "fitzhugh_nagumo.v",
        "tb_fitzhugh_nagumo.v",
    ]
    for name, text in sorted(written.items()):
        assert text == snapshot(name=name)


@pytest.mark.parametrize(
    "report",
    [
        pytest.param(
            lambda: generate_register_map({"P_TAU": 16, "P_GAIN": 24}),
            id="register-map",
        ),
        pytest.param(
            lambda: format_compliance_report(
                generate_compliance_matrix("sc_lif", has_tmr=True, has_sva=True)
            ),
            id="compliance-matrix",
        ),
        pytest.param(
            lambda: Q88().precision_report(0.1, {"tau": 20.0, "gain": 300.0, "leak": 0.001}),
            id="precision-report",
        ),
        pytest.param(
            lambda: DocGenerator().generate_index(PluginRegistry.with_builtins()),
            id="plugin-index",
        ),
        pytest.param(lambda: DocGenerator().generate(LIFPlugin()), id="plugin-page-lif"),
        pytest.param(lambda: DocGenerator().generate(AdExPlugin()), id="plugin-page-adex"),
    ],
)
def test_a_generated_text_is_the_approved_one(
    report: Callable[[], object], snapshot: SnapshotAssertion
) -> None:
    """Register map, reports and model pages keep their exact text."""
    assert report() == snapshot
