# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — lanes of the energy, working-memory and field models on a host without accelerators

"""Run the energy, working-memory and field models on a bare host, then give it one library."""

from __future__ import annotations

import json
import shutil
from typing import Any

import numpy as np
import pytest
from numpy.random import mtrand

from sc_neurocore.accel.mojo.native_library import refusal_for_host
from tests.bare_host import COMPILED_LANES, BareHost, bare_host
from tests.fidelity_model_batches import BATCHES, LANES
from tests.model_lane_reports import batch_report, other_source, without_library_afterwards


def _report(host: BareHost) -> dict[str, Any]:
    """Ask every lane of the host's model for the same batch."""
    return batch_report(host, BATCHES[host.kernel].arguments)


@pytest.fixture(scope="module", params=list(BATCHES))
def host(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> BareHost:
    """Lay out one host for each model, without the engine, juliacall and the model's libraries."""
    return bare_host(tmp_path_factory.mktemp("bare"), request.param)


@pytest.fixture(scope="module")
def absent(host: BareHost) -> dict[str, Any]:
    """Ask the host before it has any library."""
    return _report(host)


def test_a_bare_host_computes_in_python_and_refuses_the_named_lanes(
    host: BareHost, absent: dict[str, Any]
) -> None:
    """A lane asked for by name is never replaced, and its wrapper names the build command."""
    title = BATCHES[host.kernel].title
    assert absent["available"] == list(absent["results"]) == ["python"]
    assert absent["chosen"] == "python"
    assert absent["refusals"] == {
        lane: f"RuntimeError: {lane} {title} backend is unavailable" for lane in LANES[1:]
    }
    for lane in COMPILED_LANES:
        host.expect_the_command(lane, absent["needs"][lane])


@pytest.mark.parametrize("lane", COMPILED_LANES)
def test_a_library_that_does_not_fit_is_an_absent_lane(host: BareHost, lane: str) -> None:
    """A damaged file and a library of other sources name the command and stop no other lane."""
    with without_library_afterwards(host, lane) as library:
        library.write_bytes(b"not a shared library")
        damaged = _report(host)
        shutil.copy2(str(mtrand.__file__), library)
        foreign = _report(host)
    refused_unread = lane == "mojo" and refusal_for_host() is not None
    other = "cannot be loaded on this host" if refused_unread else "was built from other sources"
    for report, reason in ((damaged, "cannot be loaded on this host"), (foreign, other)):
        assert report["available"] == ["python"]
        assert report["chosen"] == "python"
        assert report["refusals"][lane].endswith(" backend is unavailable")
        needs = report["needs"][lane]
        assert needs.startswith(f"{library.name} {reason}. Run: cd {library.parent} && {lane} ")


@pytest.mark.parametrize("lane", COMPILED_LANES)
def test_the_named_command_builds_the_lane(
    host: BareHost, absent: dict[str, Any], lane: str
) -> None:
    """After the command of the refusal the new library gives the traces of the Python model."""
    with without_library_afterwards(host, lane):
        host.build(lane, absent["needs"][lane])
        report = _report(host)
    assert report["available"] == list(report["results"]) == ["python", lane]
    assert report["chosen"] == lane
    assert lane not in report["needs"]
    computed, expected = report["results"][lane], report["results"]["python"]
    assert set(computed) == set(expected)
    for name, values in expected.items():
        np.testing.assert_allclose(computed[name], values, rtol=0.0, atol=1.0e-9)


_NORMALIZED = BATCHES["sc_normalized_energy_lif"].title
#: What a damaged kernel does after 1, 2, 3... steps, and how the dispatcher refuses its result.
_FAULTS = {
    "energy_lif": (
        ("voltages[0] = zero / zero", "EnergyLIF backend returned malformed voltages"),
        ("energies[1] = zero / zero", "EnergyLIF backend returned malformed epsilon"),
        ("events[2] = 2", "EnergyLIF backend returned malformed events"),
        ("*(*C.double)(vfinalPtr) = C.double(s.V + 1)", "EnergyLIF v_final disagrees with trace"),
        ("*(*C.double)(efinalPtr) = zero / zero", "EnergyLIF epsilon_final disagrees with trace"),
    ),
    "sc_normalized_energy_lif": (
        ("voltages[0] = zero / zero", f"{_NORMALIZED} backend returned malformed voltages"),
        ("energies[1] = zero / zero", f"{_NORMALIZED} backend returned malformed epsilon"),
        ("events[2] = 2", f"{_NORMALIZED} backend returned malformed events"),
        (
            "*(*C.double)(vfinalPtr) = C.double(s.V + 1)",
            f"{_NORMALIZED} v_final disagrees with trace",
        ),
        (
            "*(*C.double)(efinalPtr) = zero / zero",
            f"{_NORMALIZED} epsilon_final disagrees with trace",
        ),
    ),
    "brunel_wang": (
        ("voltages[0] = zero / zero", "Brunel-Wang backend returned malformed voltages"),
        ("refractory[1] = zero / zero", "Brunel-Wang backend returned malformed refractory"),
        ("events[2] = 2", "Brunel-Wang backend returned malformed events"),
        (
            "*(*C.double)(vFinalPtr) = zero / zero",
            "Brunel-Wang backend returned invalid v_final",
        ),
        ("*(*C.double)(refFinalPtr) += 1", "Brunel-Wang ref_final disagrees with its trace"),
        ("refractory[1] = -1", "Brunel-Wang refractory state became negative"),
    ),
    "compte_wm": (
        ("outputs[0][0] = zero / zero", "Compte backend returned malformed voltages"),
        ("events[1] = 2", "Compte backend returned malformed output events"),
        (
            "*(*C.double)(xNmdaFinalPtr) = zero / zero",
            "Compte backend returned invalid x_nmda_final",
        ),
        ("*(*C.double)(sGabaFinalPtr) += 1", "Compte s_gaba_final disagrees with its trace"),
        ("outputs[2][0] = 1.5", "Compte NMDA state left its unit interval"),
        ("outputs[2][0] = -0.5", "Compte NMDA state left its unit interval"),
        ("outputs[5][0] = -1", "Compte refractory state became negative"),
    ),
    "amari_field": (
        ("statesOut[0] = zero / zero", "Amari backend returned malformed states"),
        ("ratesOut[1] = zero / zero", "Amari backend returned malformed mean_rates"),
        ("ratesOut[1] = 1.5", "Amari mean rates must lie in [0, 1]"),
        ("ratesOut[1] = -0.5", "Amari mean rates must lie in [0, 1]"),
        ("finalOut[0] += 1", "Amari final state disagrees with its state trace"),
    ),
}
_REFUSALS = """
import importlib, json, sys
name, batches = sys.argv[1], json.loads(sys.argv[2])
simulate = getattr(importlib.import_module("sc_neurocore.accel." + name), "simulate_" + name)
refusals = []
for arguments in batches:
    try:
        simulate(**arguments, backend="go")
    except (FloatingPointError, RuntimeError) as error:
        refusals.append(f"{type(error).__name__}: {error}")
print(json.dumps({"refusals": refusals}))
"""


def test_a_library_that_contradicts_itself_is_refused(
    host: BareHost, absent: dict[str, Any]
) -> None:
    """Every trace, every final value and the status that the kernel returns are checked."""
    faults = _FAULTS[host.kernel]
    cases = "".join(f"\tcase {n}:\n\t\t{fault}\n" for n, (fault, _) in enumerate(faults, start=1))
    damaged = f"\tzero := C.double(0)\n\tswitch steps {{\n{cases}\tdefault:\n\t\treturn 9\n\t}}\n"
    end = "\treturn 0\n}"
    with without_library_afterwards(host, "go"):
        with other_source(host, "go", end, damaged + end):
            host.build("go", absent["needs"]["go"])
        batches = [BATCHES[host.kernel].of(steps) for steps in range(1, len(faults) + 2)]
        refusals = host.run(_REFUSALS, host.kernel, json.dumps(batches))["refusals"]
    assert refusals[:-1] == [f"FloatingPointError: {reason}" for _, reason in faults]
    assert refusals[-1].endswith(" 9")
