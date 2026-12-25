# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — co-simulation of models whose step takes several clocks

"""RTL that takes several clocks for a model step is compared once per step."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.compiler.hardware_numeric_contract import hardware_numeric_contract
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.models.coba_lif import COBALIFNeuron
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.model_compile_configuration import resolve_model_compile_configuration
from sc_neurocore.studio.model_cosim import (
    StimulusPhase,
    run_equation_cosim,
    run_model_cosim,
    simulate_phases,
)
from sc_neurocore.studio.platform import StudioRuntimeSettings

pytestmark = pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("gcc", "iverilog", "vvp")),
    reason="GCC and Icarus Verilog are required",
)

BETWEEN_CLOCKS = "the RTL's state words between the clocks of one model step"


@pytest.fixture
def studio(tmp_path: Path) -> Iterator[TestClient]:
    """Provide a Studio whose job history starts empty."""
    settings = StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as client:
        yield client


def _oscillator() -> EquationNeuron:
    """Return a driven oscillator whose step takes three inner Euler steps."""
    return EquationNeuron(
        {"v": "w", "w": "-v + I"},
        threshold="v > 0.5",
        method="euler",
        dt=0.125,
        substeps=3,
        detection="crossing",
    )


@pytest.mark.parametrize(
    ("model", "q_format", "cycles", "between"),
    [("COBALIFNeuron", "Q16.16", 4, True), ("AdaptiveThresholdIFNeuron", "Q8.8", 1, False)],
)
def test_the_route_compares_whole_model_steps(
    studio: TestClient, model: str, q_format: str, cycles: int, between: bool
) -> None:
    """The report counts model steps and names the clock cycles of one."""
    request = {"model_name": model, "integrator": "map", "q_format": q_format}
    answer = studio.post("/api/models/cosim", json={**request, "current": 10.0, "n_steps": 128})
    assert answer.status_code == 200, answer.text
    report = answer.json()
    assert (report["bit_exact"], report["first_mismatch"]) == (True, None)
    assert report["stress"]["bit_exact"] is True
    assert (report["cycles_per_step"], report["sample_count"]) == (cycles, 128)
    assert (BETWEEN_CLOCKS in report["boundary"]["not_covered"]) is between


@pytest.mark.parametrize("model", ["WangBuzsakiNeuron", "SCWBNMDAMagnesiumBlockNeuron"])
def test_a_model_without_a_kernel_is_refused_before_a_job(studio: TestClient, model: str) -> None:
    """Fifty inner steps do not matter where no kernel mirrors the integrator."""
    answer = studio.post("/api/models/cosim", json={"model_name": model, "current": 1.0})
    assert answer.status_code == 422, answer.text
    assert studio.get("/api/studio/jobs").json()["jobs"] == []


def test_both_traces_spike_in_the_steps_of_the_model() -> None:
    """The unit of a row is checked against the floating-point model itself."""
    configuration = resolve_model_compile_configuration(
        {"model_name": "COBALIFNeuron", "integrator": "map", "q_format": "Q16.16"}
    )
    execution = run_model_cosim(configuration, current=500.0, n_steps=128)
    model = COBALIFNeuron()
    expected = [step for step in range(128) if model.step(500.0)]
    assert expected
    for trace in (execution.rtl_trace, execution.reference_trace):
        assert [step for step, row in enumerate(trace) if row[0]] == expected


def test_an_authored_equation_with_inner_steps_agrees() -> None:
    """The path of authored equations uses the same bench."""
    neuron = _oscillator()
    execution = run_equation_cosim(
        neuron,
        lambda: compile_to_verilog(neuron, "oscillator", 32, 16),
        q_format=QFormat(16, 16),
        module_name="oscillator",
        configuration={},
        current=1.0,
        n_steps=64,
    )
    assert (execution.report["bit_exact"], execution.report["cycles_per_step"]) == (True, 3)
    model = _oscillator()
    expected = [step for step in range(64) if model.step(I=1.0)]
    assert len(expected) > 1
    assert [step for step, row in enumerate(execution.rtl_trace) if row[0]] == expected


@pytest.mark.parametrize(
    ("held", "spikes"),
    [("spike_out <= spike_out;", [1, 4, 0]), ("spike_out <= (_ss_cnt == 2'd1);", [3, 2, 2])],
    ids=["held for the next step", "one clock too early"],
)
def test_a_spike_between_the_ends_of_two_steps_is_a_difference(
    held: str, spikes: list[int]
) -> None:
    """RTL that keeps or raises its spike on an inner clock agrees at the end of every step."""
    neuron = _oscillator()
    rtl = compile_to_verilog(neuron, "oscillator", 32, 16)
    between = "end else begin\n            spike_out <= 1'b0;"
    assert rtl.count(between) == 1
    phases = (StimulusPhase(word=1 << 16, steps=64, reset_before=False),)

    def printed(source: str) -> tuple[list[int], list[int]]:
        """Return the spike column of the RTL and of the kernel."""
        run = simulate_phases(neuron, source, "oscillator", phases, data_width=32, fraction=16)
        rtl, kernel = (
            [line.split() for line in output.splitlines()]
            for output in (run.rtl_output, run.reference_output)
        )
        # Icarus ends with a line about $finish, which has other fields than a row.
        return [int(row[0]) for row in rtl[:64]], [int(row[0]) for row in kernel]

    right, kernel = printed(rtl)
    wrong, same_kernel = printed(rtl.replace(between, between.replace("spike_out <= 1'b0;", held)))

    first = kernel.index(1)
    assert right == kernel == same_kernel
    assert [value % 2 for value in wrong] == kernel
    assert wrong[first : first + 3] == spikes


def test_the_numeric_contract_states_the_clocks_of_a_step() -> None:
    """The timing of the contract is that of the RTL, not one clock for every model."""
    timing: Any = hardware_numeric_contract(_oscillator(), QFormat(16, 16)).to_public_dict()[
        "timing"
    ]
    assert timing == {
        "cycles_per_step": 3,
        "pipeline_latency_cycles": 0,
        "basis": (
            "compiled without pipeline stages: every state register takes one of the 3 inner "
            "steps of a model step on each rising clock edge, and the spike output is decided "
            "on the last of them"
        ),
    }
