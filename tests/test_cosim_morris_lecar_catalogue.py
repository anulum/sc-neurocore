# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — committed Morris-Lecar RTL evidence

"""Check Morris-Lecar generation, proof inputs, bounded firing and synthesis."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import pytest

from sc_neurocore.compiler.testbench_gen import generate_testbench
from sc_neurocore.neurons.models import MorrisLecarNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]
RTL = ROOT / "hdl/formal/catalogue/sc_morris_lecar.v"
FORMAL = ROOT / "hdl/formal/catalogue/sc_morris_lecar_formal.v"
MODULE = "sc_morris_lecar"


def _compiler_rtl() -> str:
    """Generate the Morris-Lecar channel model at catalogue precision."""
    rtl = UniversalNeuron.from_schema("morris_lecar").to_verilog(
        module_name=MODULE,
        data_width=32,
        fraction=16,
        function_lowering="lut-v1",
    )
    return rtl if rtl.endswith("\n") else rtl + "\n"


def test_committed_rtl_is_the_current_q1616_compiler_lowering() -> None:
    """Require a new compiler run to reproduce the committed Morris-Lecar RTL."""
    assert RTL.read_text(encoding="utf-8") == _compiler_rtl()


def test_formal_harness_pins_the_receipt_protocol() -> None:
    """Check the protocol assumptions bound into the formal harness."""
    harness = FORMAL.read_text(encoding="utf-8")
    assert "assume (!rst_n);" in harness
    assert "assume (rst_n);" in harness
    assert "assume ($signed(I_t) == 32'sd6553600);" in harness


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog is required")
def test_committed_rtl_matches_the_bounded_source_event_count() -> None:
    """Measure the event count over the same source and RTL stimulus window."""
    steps = 3000
    source = MorrisLecarNeuron()
    source_spikes = sum(source.step(100.0) for _ in range(steps))
    universal = UniversalNeuron.from_schema("morris_lecar")
    testbench = generate_testbench(
        universal.to_equation_neuron(),
        module_name=MODULE,
        n_steps=steps,
        input_current=100.0,
        data_width=32,
        fraction=16,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        work = Path(tmpdir)
        testbench_path = work / "tb.v"
        output_path = work / "tb"
        testbench_path.write_text(testbench, encoding="utf-8")
        subprocess.run(
            ["iverilog", "-g2012", "-o", str(output_path), str(RTL), str(testbench_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=time_limit(60),
        )
        completed = subprocess.run(
            ["vvp", str(output_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=time_limit(60),
        )
    match = re.search(r"(\d+) spikes", completed.stdout)
    assert match is not None, completed.stdout
    assert source_spikes == 7
    assert int(match.group(1)) == source_spikes


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is required")
def test_yosys_synthesises_committed_rtl() -> None:
    """Synthesize the Morris-Lecar circuit and check the resulting netlist."""
    completed = subprocess.run(
        [
            "yosys",
            "-q",
            "-p",
            f"read_verilog {RTL}; synth -top {MODULE} -run begin:coarse; check; stat",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=time_limit(180),
    )
    assert completed.returncode == 0, completed.stderr
