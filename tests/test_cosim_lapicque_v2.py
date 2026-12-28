# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Wide compiler co-simulation of the Lapicque source model

"""Exercise the opt-in compiler on the original wide Lapicque operating points."""

from pathlib import Path
import subprocess

from sc_neurocore.neurons.equation_builder import EquationNeuron

import pytest

from sc_neurocore.neurons.models.lapicque import LapicqueNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.bit_true_cosim_support import _rows, _testbench
from tools.host_limits import time_limit


def _lapicque_trace(
    neuron: EquationNeuron,
    module: str,
    hdl: str,
    voltage: float,
    cycles: int,
    tmp_path: Path,
    *,
    clocks_per_step: int = 1,
    simulation_timeout: int = 60,
) -> list[list[int]]:
    """Simulate one emitted implementation with the same source-voltage stimulus."""
    source, bench, binary = tmp_path / "top.sv", tmp_path / "tb.sv", tmp_path / "run"
    source.write_text(hdl)
    bench.write_text(
        _testbench(neuron, module, voltage, cycles, 64, 32, clocks_per_step=clocks_per_step)
    )
    subprocess.run(
        ["iverilog", "-g2012", "-s", f"tb_{module}", "-o", str(binary), str(source), str(bench)],
        check=True,
        capture_output=True,
        timeout=time_limit(90),
    )
    simulated = subprocess.run(
        ["vvp", str(binary)],
        check=True,
        text=True,
        capture_output=True,
        timeout=time_limit(simulation_timeout),
    )
    return [[int(value) for value in row] for row in _rows(simulated.stdout)]


@pytest.mark.parametrize(
    ("voltage", "first_event"), ((5.5, None), (11.0, None), (12.0, 248), (22.0, 69))
)
def test_wide_lapicque_v2_preserves_the_source_trajectory(
    voltage: float, first_event: int | None, tmp_path: Path
) -> None:
    """Compare the generated Q32.32 states and event latch with the source model."""
    cycles = 1000
    module = "lapicque_wide"
    model = UniversalNeuron.from_schema("lapicque")
    hdl = model.to_verilog(module, data_width=64, fraction=32, function_lowering="v2")
    assert "v2 function unit: exp" in hdl
    rows = _lapicque_trace(model.to_equation_neuron(), module, hdl, voltage, cycles, tmp_path)
    analytic, events = LapicqueNeuron.lapicque_1907().simulate_complete(
        cycles, voltage, backend="python"
    )
    actual_events = [index for index, row in enumerate(rows) if row[0]]
    assert actual_events == [index for index, event in enumerate(events) if event]
    assert actual_events == ([] if first_event is None else [first_event])
    assert [bool(row[2]) for row in rows] == [
        first_event is not None and index >= first_event for index in range(cycles)
    ]
    assert (
        max(abs(row[1] / 2**32 - expected) for row, expected in zip(rows, analytic, strict=True))
        < 7.0e-8
    )
