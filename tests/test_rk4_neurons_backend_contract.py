# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Contract tests of the RK4 neuron backends

"""The compiled RK4 neuron backends integrate as the Python neurons do, or refuse where those refuse.

The libraries, the engine and the Julia are the real ones of this host. A lane that the host does not have is a skip
here and a failure in the hosted run, which builds all of them and starts Julia.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from sc_neurocore.neurons.models.adex import AdExNeuron
from sc_neurocore.neurons.models.hodgkin_huxley import HodgkinHuxleyNeuron
from sc_neurocore.neurons.sc_izhikevich import SCIzhikevichNeuron
from tests.bare_host import COMPILED_LANES, BareHost, bare_host
from tests.engine_requirement import require_engine

_REFERENCES: dict[str, Callable[[float], Any]] = {
    "izhikevich": lambda dt: SCIzhikevichNeuron(dt=dt, noise_std=0.0, integrator="rk4"),
    "hodgkin_huxley": lambda dt: HodgkinHuxleyNeuron(dt=dt, integrator="rk4"),
    "adex": lambda dt: AdExNeuron(dt=dt, integrator="rk4"),
}
_MODULES = {
    "go": "sc_neurocore.accel.go.rk4_neurons",
    "mojo": "sc_neurocore.accel.mojo.rk4_neurons",
    "julia": "sc_neurocore.accel.julia.neurons.rk4_neurons",
}
#: The lanes with a wrapper of their own, and the engine, whose function takes the arrays itself.
_LANES = (*_MODULES, "rust")
_STATES = {"izhikevich": "vu", "hodgkin_huxley": "vmhn", "adex": "vw"}


def _simulator(lane: str) -> Callable[..., dict[str, Any]]:
    """Return the entry point of ``lane``, or skip when the host lacks it and the run does not demand it."""
    if lane == "rust":
        engine = require_engine()
        return lambda model, drive, dt: engine.py_rk4_neuron_simulate(model, np.array(drive), dt)
    module = importlib.import_module(_MODULES[lane])
    simulate: Callable[..., dict[str, Any]] = module.simulate_rk4_neuron
    try:
        simulate("izhikevich", [0.0])
    except ImportError as absence:
        if os.environ.get(f"SC_NEUROCORE_REQUIRE_{lane.upper()}") == "1":
            raise
        pytest.skip(str(absence))
    return simulate


@pytest.mark.parametrize("lane", _LANES)
@pytest.mark.parametrize(
    ("model", "drive", "dt"),
    [
        ("hodgkin_huxley", [10.0, 12.0], 0.4),
        ("hodgkin_huxley", [10.0], 2.0 / 3.0),
        ("hodgkin_huxley", [10.0, 12.0], 2.0),
        ("hodgkin_huxley", [10.0] * 60, 0.02),
        ("izhikevich", [4.0, 9.0, 14.0] * 100, 0.5),
        ("adex", [480.0] * 300, 0.2),
    ],
)
def test_a_trace_equals_the_steps_of_the_python_neuron(
    lane: str, model: str, drive: list[float], dt: float
) -> None:
    """One millisecond of 2.5, 1.5 and 0.5 sub-steps takes 2, 2 and none, as ``round`` of Python says."""
    simulate = _simulator(lane)
    neuron = _REFERENCES[model](dt)
    fired = [index for index, current in enumerate(drive) if neuron.step(current)]
    assert bool(fired) == (len(drive) > 2)
    result = simulate(model, drive, dt)
    assert result["n_steps"] == len(drive)
    assert result["spikes"].tolist() == fired
    assert result["spikes"].dtype == np.uint64
    for name in _STATES[model]:
        assert result[name][-1] == pytest.approx(getattr(neuron, name), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("lane", _LANES)
@pytest.mark.parametrize(
    ("model", "drive", "dt"),
    [
        ("hodgkin_huxley", [10.0, 1e6, 0.0], 0.01),
        ("hodgkin_huxley", [10.0, 10.0, 10.0], 0.4),
        ("izhikevich", [10.0, 1e200], 1.0),
        ("izhikevich", [1e150], 1.0),
        ("adex", [500.0, 1e308], 100.0),
        ("adex", [-1e308], 100.0),
    ],
)
def test_a_run_ends_where_the_python_neuron_refuses_the_state(
    lane: str, model: str, drive: list[float], dt: float
) -> None:
    """No NaN, no value out of the physical bounds and no spike of an infinite state reaches the caller."""
    simulate = _simulator(lane)
    neuron = _REFERENCES[model](dt)
    accepted = 0
    with pytest.raises((ArithmeticError, ValueError)), np.errstate(all="ignore"):
        for current in drive:
            neuron.step(current)
            accepted += 1
    with pytest.raises(FloatingPointError, match=f"finite bounds at sample {accepted} with dt"):
        simulate(model, drive, dt)


@pytest.mark.parametrize("lane", _MODULES)
@pytest.mark.parametrize(
    ("model", "drive", "dt", "reason"),
    [
        ("lif", [1.0], None, "unsupported RK4 neuron model 'lif'"),
        ("adex", [[1.0]], None, "current_trace must be 1-D, got 2-D"),
        ("adex", [], None, "current_trace must be non-empty"),
        ("adex", [np.inf], None, "current_trace must contain only finite values"),
        ("adex", [1.0], -0.1, "dt must be a positive finite scalar"),
        ("adex", [1.0], np.inf, "dt must be a positive finite scalar"),
        ("adex", [1.0], "0.1", "dt must be a positive finite scalar"),
        ("hodgkin_huxley", [1.0], 1e-300, "dt 1e-300 gives more sub-steps for one sample than"),
    ],
)
def test_a_run_out_of_the_contract_is_refused_before_the_kernel(
    lane: str, model: str, drive: Any, dt: Any, reason: str
) -> None:
    """The refusal names what is wrong and is the same in every lane."""
    simulate = _simulator(lane)
    with pytest.raises(ValueError, match=f"^{reason}"):
        simulate(model, drive, dt)


@pytest.mark.parametrize("lane", _MODULES)
@pytest.mark.parametrize(
    ("model", "default"), [("Izhikevich", 1.0), ("Hodgkin-Huxley", 0.01), ("AdExNeuron", 0.1)]
)
def test_every_second_sample_of_an_array_is_a_trace(lane: str, model: str, default: float) -> None:
    """The kernel reads the samples that the caller chose, with the step that the page states."""
    simulate = _simulator(lane)
    samples = np.array([10.0, -900.0, 12.0, -900.0, 14.0])
    chosen = simulate(model, samples[::2])
    assert chosen["v"].tolist() == simulate(model, [10.0, 12.0, 14.0], default)["v"].tolist()


_CALL = """
import importlib, json, sys
refusals, traces = {}, {}
for lane in ("go", "mojo"):
    simulate = importlib.import_module(f"sc_neurocore.accel.{lane}.rk4_neurons").simulate_rk4_neuron
    try:
        traces[lane] = simulate("adex", [500.0] * 200)["spikes"].tolist()
    except ImportError as error:
        refusals[lane] = str(error)
print(json.dumps({"refusals": refusals, "traces": traces}))
"""


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BareHost:
    """Lay out a host without accelerators and without the libraries of the RK4 neurons."""
    return bare_host(tmp_path_factory.mktemp("rk4_neurons"), "rk4_neurons")


@pytest.mark.parametrize("lane", COMPILED_LANES)
def test_the_named_command_builds_the_library(host: BareHost, lane: str) -> None:
    """A lane without its library names the command, and after the command the lane answers."""
    refusal = host.run(_CALL)["refusals"][lane]
    host.expect_the_command(lane, refusal)
    host.build(lane, refusal)
    neuron = AdExNeuron(integrator="rk4")
    fired = [index for index in range(200) if neuron.step(500.0)]
    assert fired
    assert host.run(_CALL)["traces"][lane] == fired
