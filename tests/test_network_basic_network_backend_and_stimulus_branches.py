# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the parts of a network and of a missing engine

"""Test what a network does with inputs, with parts of another network and without the engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.network import (
    Network,
    PoissonInput,
    Population,
    Projection,
    SpikeMonitor,
    StepCurrent,
    TimedArray,
)
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

_WITHOUT_ENGINE = """
import json

from sc_neurocore.network import Network, Population

network = Network(Population("SCLapicqueLIFNeuron", 2))
try:
    network.run(0.005, backend="rust")
    refusal = ""
except RuntimeError as reason:
    refusal = str(reason)
network.run(0.005, backend="auto")
print(json.dumps({"refusal": refusal, "steps": network.elapsed_steps}))
"""


def cells(n: int = 2, label: str | None = None) -> Population:
    """Give leaky neurons that fire in the step of a strong current."""
    return Population("SCLapicqueLIFNeuron", n, label=label)


def test_without_the_engine_auto_runs_in_python_and_rust_is_refused(tmp_path: Path) -> None:
    """In an interpreter without the Rust engine the network still runs and names what is missing."""
    python = reduced_interpreter(tmp_path / "environment", withheld=["sc-neurocore-engine"])
    said = run_in_reduced_interpreter(python, _WITHOUT_ENGINE)
    assert said == {"refusal": "Rust engine not available", "steps": 5}


def test_a_run_reports_its_progress(capsys: pytest.CaptureFixture[str]) -> None:
    """With `progress` the run writes a percentage and the number of steps."""
    Network(cells()).run(0.02, dt=0.001, backend="python", progress=True)
    printed = capsys.readouterr().out
    assert "[ 50%] step 10/20" in printed
    assert printed.endswith("[100%] step 20/20\n")


def test_an_input_drives_its_target_only() -> None:
    """The current reaches the named population and no other one."""
    quiet, driven = cells(), cells()
    drive = TimedArray([30.0, 0.0, 30.0])
    drive.target = driven
    monitors = SpikeMonitor(quiet), SpikeMonitor(driven)
    Network(quiet, driven, drive, *monitors).run(0.003)
    assert monitors[0].count == 0
    assert [times.tolist() for times in monitors[1].spike_trains.values()] == [[0, 2], [0, 2]]


def test_an_input_without_a_target_drives_the_first_population() -> None:
    """An input that names no population goes to the one that was added first."""
    first, second = cells(), cells()
    monitors = SpikeMonitor(first), SpikeMonitor(second)
    Network(first, second, StepCurrent(0, 1, 30.0), *monitors).run(0.003)
    assert [monitor.count for monitor in monitors] == [2, 0]


def test_a_smaller_random_input_drives_the_first_neurons() -> None:
    """An input with fewer channels than the target has neurons leaves the others alone."""
    population = cells(4)
    drive = PoissonInput(n=2, rate_hz=1000.0, weight=30.0)
    drive.target = population
    monitor = SpikeMonitor(population)
    Network(population, drive, monitor).run(0.003)
    assert sorted(monitor.spike_trains) == [0, 1]


@pytest.mark.parametrize("backend", ["python", "auto", "rust"])
def test_an_input_for_another_network_is_refused(backend: str) -> None:
    """An input whose target is not in the network would act on nothing."""
    drive = StepCurrent(0, 3, 1.0)
    drive.target = cells(label="elsewhere")
    network = Network(cells(), drive)
    message = "StepCurrent acts on population 'elsewhere', which is not in this network"
    with pytest.raises(ValueError, match=message):
        network.run(0.003, backend=backend)
    assert network.elapsed_steps == 0


def test_an_input_in_an_empty_network_is_refused() -> None:
    """Without a population there is nothing to act on."""
    with pytest.raises(ValueError, match="TimedArray has no population to act on"):
        Network(TimedArray([1.0])).run(0.003)


def test_an_input_with_too_many_channels_is_refused() -> None:
    """A random input needs a neuron for each of its channels."""
    drive = PoissonInput(n=3, rate_hz=10.0, weight=1.0)
    drive.target = cells(2, label="small")
    message = "PoissonInput has 3 channels for the 2 neurons of population 'small'"
    with pytest.raises(ValueError, match=message):
        Network(drive.target, drive).run(0.003)


@pytest.mark.parametrize("missing", ["source", "target"])
@pytest.mark.parametrize("backend", ["python", "rust"])
def test_a_projection_of_another_network_is_refused(missing: str, backend: str) -> None:
    """Both ends of a projection have to be in the network."""
    ends = {"source": cells(label="a"), "target": cells(label="b")}
    projection = Projection(ends["source"], ends["target"], weight=1.0)
    absent = ends.pop(missing)
    network = Network(*ends.values(), projection)
    message = f"the {missing} of a projection, population '{absent.label}', is not in this network"
    with pytest.raises(ValueError, match=message):
        network.run(0.003, backend=backend)
