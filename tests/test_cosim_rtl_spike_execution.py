# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — generated-RTL spike execution failure contracts

"""Exercise generated-neuron RTL failure handling through real OS processes."""

from __future__ import annotations

from dataclasses import replace

import pytest

from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.cosim_rtl_spike_execution import SpikeSimulation


@pytest.fixture(
    scope="module",
    params=[
        ("perfect_integrator", 16, 12),
        ("lif", 32, 16),
        ("fitzhugh_nagumo", 32, 16),
        ("lif", 16, 8),
    ],
    ids=["q412-schema", "q1616-schema", "q1616-equation-neuron", "generic-precision"],
)
def runner(request: pytest.FixtureRequest) -> SpikeSimulation:
    """Check the original circuit and stimulus before damaging either input."""
    name, width, fraction = request.param
    neuron = UniversalNeuron.from_schema(name)
    simulation = SpikeSimulation.build(
        neuron.to_equation_neuron() if name == "fitzhugh_nagumo" else neuron,
        module_name=f"sc_{name}_failure_contract",
        n_steps=1,
        current=0.0,
        data_width=width,
        fraction=fraction,
    )
    assert simulation.run() == 0
    return simulation


def test_compile_failure_reports_real_iverilog_diagnostics(runner: SpikeSimulation) -> None:
    """Require the compiler error from a truncated neuron definition."""
    truncated, delimiter, _ = runner.rtl.rpartition("endmodule")
    assert delimiter
    with pytest.raises(RuntimeError, match="iverilog compile failed") as error:
        replace(runner, rtl=truncated).run()
    assert "syntax error" in str(error.value)


def test_simulation_failure_reports_real_vvp_diagnostics(runner: SpikeSimulation) -> None:
    """Keep the VVP fatal diagnostic even when the count appeared before the failure."""
    bench = runner.testbench.replace("$finish;", '$fatal(1, "failure at the final clock");')
    assert bench != runner.testbench
    with pytest.raises(RuntimeError, match="vvp simulation failed") as error:
        replace(runner, testbench=bench).run()
    report = str(error.value)
    assert "FATAL:" in report and "failure at the final clock" in report
    assert "0 spikes in " in report


def test_malformed_real_simulation_output_is_rejected(runner: SpikeSimulation) -> None:
    """Reject the simulator's own output when the summary has changed its unit."""
    bench = runner.testbench.replace("%0d spikes in ", "%0d events in ")
    assert bench != runner.testbench
    with pytest.raises(RuntimeError, match="Could not parse spike count") as error:
        replace(runner, testbench=bench).run()
    assert "Simulation complete: 0 events in " in str(error.value)
