# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio native and direct SystemVerilog emission HTTP contracts

"""Native IR emission and direct Python equation emission retain distinct contracts."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from starlette.testclient import TestClient

from sc_neurocore.neurons.equation_builder import from_equations
from tests.bit_true_cosim_support import _rows, _testbench
from tests.studio_compiler_support import LIF_EQ, LIF_IR_REQUEST, client as client
from tools.host_limits import time_limit


class TestSVEmit:
    """Exercise both maintained SystemVerilog delivery paths through HTTP."""

    def test_emit_sv_from_ir(self, client: TestClient) -> None:
        """Replay bound source before emitting its native SystemVerilog."""
        build = client.post("/api/ir/build", json=LIF_IR_REQUEST).json()
        r = client.post("/api/ir/emit-sv", json={"ir_text": build["ir_text"]})
        assert r.status_code == 200
        data = r.json()
        assert "systemverilog" in data
        assert "module" in data["systemverilog"]
        assert len(data["systemverilog"]) > 50
        assert data["source_replay"] == "passed"

    def test_emit_sv_direct(self, client: TestClient) -> None:
        """Preserve the separate direct Python equation-to-Verilog contract."""
        request = {k: v for k, v in LIF_EQ.items() if k not in {"dt", "duration", "current"}}
        r = client.post("/api/ir/emit-sv-direct", json=request)
        assert r.status_code == 200
        data = r.json()
        assert "verilog" in data
        assert "module" in data["verilog"]
        assert data["module_name"] == "sc_ode_neuron"


@pytest.mark.skipif(
    shutil.which("iverilog") is None or shutil.which("vvp") is None,
    reason="Icarus Verilog is required to execute the public exports",
)
@pytest.mark.parametrize("native", [False, True], ids=["direct", "native-ir"])
def test_studio_rtl_exports_execute_signed_minimum(
    client: TestClient, tmp_path: Path, native: bool
) -> None:
    """Both public exports must integrate the emitted negative word with the correct sign."""
    if native:
        built = client.post(
            "/api/ir/build",
            json={
                "schema_version": "studio.equation-ir-request.v1",
                "model": {
                    "equations": [{"name": "v", "expression": "-(128.0)"}],
                    "initial_state": [{"name": "v", "value": 0.0}],
                    "dt": {"value": 0.1},
                },
                "profile": {"module_name": "signed_minimum"},
            },
        )
        assert built.status_code == 200, built.text
        emitted = client.post("/api/ir/emit-sv", json={"ir_text": built.json()["ir_text"]})
        assert emitted.status_code == 200, emitted.text
        assert emitted.json()["source_replay"] == "passed"
        source = emitted.json()["systemverilog"]
    else:
        emitted = client.post(
            "/api/ir/emit-sv-direct",
            json={
                "equations": ["dv/dt = -(128.0)"],
                "init": {"v": 0.0},
                "module_name": "signed_minimum",
            },
        )
        assert emitted.status_code == 200, emitted.text
        source = emitted.json()["verilog"]
    model = from_equations("dv/dt = -(128.0)", init={"v": 0.0}, dt=0.1)
    (tmp_path / "dut.sv").write_text(source, encoding="utf-8")
    bench = _testbench(model, "signed_minimum", 0.0, 4, 16, 8)
    (tmp_path / "tb.sv").write_text(bench, encoding="utf-8")
    subprocess.run(
        ["iverilog", "-g2012", "-o", "run.vvp", "dut.sv", "tb.sv"],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        timeout=time_limit(120),
    )
    run = subprocess.run(
        ["vvp", "run.vvp"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(120),
    )
    step = (-32768 * 26) >> 8
    assert _rows(run.stdout) == [["0", str(step * index)] for index in range(1, 5)]
