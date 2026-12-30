# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — lanes of the threshold neuron models on a host without accelerators
"""Run the threshold models on a host that has no accelerator, and give it libraries one by one."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from numpy.random import mtrand

from sc_neurocore.accel.mojo.native_library import refusal_for_host
from tests.bare_host import COMPILED_LANES, BareHost, bare_host
from tests.model_lane_reports import other_source, without_library_afterwards
from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.threshold_model_batches import BATCHES

_LANES = ("rust", "julia", *COMPILED_LANES)
_REPORT = """
import importlib, json, sys
import numpy as np
name = sys.argv[1]
parameters, drive = json.loads(sys.argv[2])
dispatcher = importlib.import_module("sc_neurocore.accel." + name)
simulate = getattr(dispatcher, "simulate_" + name)
report = {"chosen": dispatcher.auto_backend(), "available": [], "results": {}, "refusals": {}}
report["needs"] = {}
for lane in ("auto", "python", "rust", "julia", "go", "mojo"):
    if dispatcher.backend_available(lane):
        report["available"].append(lane)
    try:
        result = simulate(drive, **parameters, backend=lane)
    except (RuntimeError, FloatingPointError) as error:
        report["refusals"][lane] = f"{type(error).__name__}: {error}"
    else:
        report["results"][lane] = {key: np.asarray(value).tolist() for key, value in result.items()}
for lane in ("go", "mojo"):
    wrapper = importlib.import_module(f"sc_neurocore.accel.{lane}.{name}")
    try:
        getattr(wrapper, "simulate_" + name)(*parameters.values(), drive)
    except ImportError as error:
        report["needs"][lane] = str(error)
print(json.dumps(report))
"""


def _report(host: BareHost) -> dict[str, Any]:
    """Ask every lane of the host's model for the same batch."""
    batch = BATCHES[host.kernel]
    return host.run(_REPORT, host.kernel, json.dumps([batch.parameters, batch.drive]))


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
    """The automatic choice goes on; a lane that is asked for by name is never replaced."""
    label = BATCHES[host.kernel].label
    assert absent["available"] == ["python"]
    assert absent["chosen"] == "python"
    assert absent["refusals"] == {
        lane: f"RuntimeError: {lane} {label} backend is unavailable" for lane in _LANES
    }
    assert absent["results"]["auto"] == absent["results"]["python"]
    assert any(absent["results"]["python"]["events"])
    for lane in COMPILED_LANES:
        host.expect_the_command(lane, absent["needs"][lane])


@pytest.mark.parametrize("lane", COMPILED_LANES)
def test_a_library_that_does_not_fit_is_an_absent_lane(host: BareHost, lane: str) -> None:
    """A damaged file and a library of other sources name the command and leave the other lanes."""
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
    """After the command of the refusal the new library runs and gives the same traces."""
    with without_library_afterwards(host, lane):
        host.build(lane, absent["needs"][lane])
        report = _report(host)
    assert report["available"] == ["python", lane]
    assert report["chosen"] == lane
    assert set(report["refusals"]) == set(_LANES) - {lane}
    expected = report["results"]["python"]
    assert set(report["results"][lane]) == set(expected)
    for key, values in expected.items():
        assert report["results"][lane][key] == pytest.approx(values, rel=0.0, abs=2.0e-12)
    assert report["results"]["auto"] == report["results"][lane]


_ANSWERS = """
import importlib, json, sys
name = sys.argv[1]
parameters, value, longest = json.loads(sys.argv[2])
simulate = getattr(importlib.import_module("sc_neurocore.accel." + name), "simulate_" + name)
answers = {}
for lane in ("go", "mojo"):
    answers[lane] = []
    for steps in range(1, longest + 1):
        try:
            simulate([value] * steps, **parameters, backend=lane)
        except Exception as error:
            answers[lane].append(f"{type(error).__name__}: {error}")
        else:
            answers[lane].append("complete")
print(json.dumps(answers))
"""


def _faulty_kernel(model: str) -> tuple[list[str], list[str]]:
    """Return one fault for each number of steps, and the refusal that a caller expects of it.

    The first two numbers of steps are returned as the status of the kernel. The others spoil one
    value of a batch that the kernel reports as complete.
    """
    batch = BATCHES[model]
    label = batch.label
    faults = ["return 1", "return 2"]
    refusals = [f"{{lane}} {label} batch failed with status {status}" for status in (1, 2)]
    for key, row in batch.traces.items():
        faults.append(f"{row}[0] = zero / zero")
        refusals.append(f"{label} backend returned malformed {key}")
    faults.append("events[0] = 7")
    refusals.append(f"{label} backend returned malformed events")
    trace = "its trace" if model in {"mat", "sc_resetting_mat"} else "trace"
    for key, address in batch.finals.items():
        faults.append(f"*(*C.double)({address}) += 1")
        refusals.append(f"{label} {key} disagrees with {trace}")
    if model == "mat":
        faults.append("refractoryTrace[0] = -1")
        refusals.append("MAT refractory state became negative")
    if model == "sc_sigma_delta_accumulator":  # one refusal for whatever is wrong with the batch
        refusals[2:] = [f"{label} backend returned malformed trace"] * (len(faults) - 2)
    return faults, refusals


def test_a_library_that_fails_or_contradicts_itself_gives_no_result(
    host: BareHost, absent: dict[str, Any]
) -> None:
    """Each status and each spoilt value is refused for its own reason, on both compiled lanes."""
    batch = BATCHES[host.kernel]
    faults, refusals = _faulty_kernel(host.kernel)
    cases = "".join(f"\tcase {steps}:\n\t\t{fault}\n" for steps, fault in enumerate(faults, 1))
    spoilt = f"\tzero := C.double(0)\n\t_ = zero\n\tswitch steps {{\n{cases}\t}}\n\treturn 0\n"
    longest = len(faults) + 1
    with (
        without_library_afterwards(host, "go") as library,
        without_library_afterwards(host, "mojo") as other_lane,
    ):
        with other_source(host, "go", "\treturn 0\n", spoilt):
            host.build("go", absent["needs"]["go"])
        shutil.copy2(library, other_lane)  # the lanes take the same arguments in the same order
        request = json.dumps([batch.parameters, batch.drive[0], longest])
        answers = host.run(_ANSWERS, host.kernel, request)
    for lane in ["go"] if refusal_for_host() is not None else COMPILED_LANES:
        named = [f"FloatingPointError: {text.format(lane=lane.title())}" for text in refusals]
        assert answers[lane] == [*named, "complete"]


_AVAILABLE = """
import importlib, json, sys
print(json.dumps({
    name: [
        importlib.import_module("sc_neurocore.accel." + name).backend_available(lane)
        for lane in ("python", "go", "mojo", "undeclared")
    ]
    for name in sys.argv[1:]
}))
"""


def test_a_package_without_the_folders_of_the_kernels_has_no_such_lane(tmp_path: Path) -> None:
    """A distribution may leave the Go and Mojo sources out together with their wrappers."""
    source = linked_installation(
        tmp_path / "installed",
        real_files=[],
        withheld=[f"accel/{lane}/{model}" for lane in COMPILED_LANES for model in BATCHES],
    )
    answer = run_in_installation(source, _AVAILABLE, *BATCHES)
    assert answer == dict.fromkeys(BATCHES, [True, False, False, False])
