# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — committed FitzHugh-Nagumo RTL evidence

"""Check the FitzHugh-Nagumo catalogue lowering and the resulting spike count."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import pytest

from sc_neurocore.compiler.testbench_gen import generate_testbench
from sc_neurocore.neurons.models import FitzHughNagumoNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]
RTL = ROOT / "hdl/formal/catalogue/sc_fitzhugh_nagumo.v"
MODULE = "sc_fitzhugh_nagumo"


def _compiler_rtl() -> str:
    """Emit the FitzHugh-Nagumo schema at the stored word format."""
    rtl = UniversalNeuron.from_schema("fitzhugh_nagumo").to_verilog(
        module_name=MODULE,
        data_width=32,
        fraction=16,
        function_lowering="lut-v1",
    )
    return rtl if rtl.endswith("\n") else rtl + "\n"


def test_committed_rtl_is_the_current_q1616_compiler_lowering() -> None:
    """Require the committed oscillator to match the current compiler output."""
    assert RTL.read_text(encoding="utf-8") == _compiler_rtl()


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog is required")
def test_committed_rtl_matches_the_bounded_source_event_count() -> None:
    """Compare simulated events with the source over the bounded input window."""
    steps = 3000
    source = FitzHughNagumoNeuron()
    source_spikes = sum(source.step(0.5) for _ in range(steps))
    universal = UniversalNeuron.from_schema("fitzhugh_nagumo")
    testbench = generate_testbench(
        universal.to_equation_neuron(),
        module_name=MODULE,
        n_steps=steps,
        input_current=0.5,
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
    assert source_spikes == 8
    assert int(match.group(1)) == source_spikes


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is required")
def test_yosys_synthesises_committed_rtl() -> None:
    """Synthesize the FitzHugh-Nagumo module and check its generated datapath."""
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
