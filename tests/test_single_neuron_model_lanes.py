# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — lanes of the exact and mapped neuron models on a host without accelerators
"""Run the exact-flow and map models on a host that has no accelerator, and give it libraries one by one."""

from __future__ import annotations

import json
import shutil
from typing import Any

import pytest
from numpy.random import mtrand

from sc_neurocore.accel.mojo.native_library import refusal_for_host
from tests.bare_host import COMPILED_LANES, BareHost, bare_host
from tests.model_lane_reports import (
    lane_report,
    other_source,
    without_library_afterwards,
)
from tests.single_neuron_batches import BATCHES

_LANES = ("rust", "julia", *COMPILED_LANES)


def _report(host: BareHost) -> dict[str, Any]:
    """Ask every lane of the host's model for the same batch, from the default state of a new unit."""
    batch = BATCHES[host.kernel]
    return lane_report(host, batch.unit, batch.drives, batch.parameters, batch.drives)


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
    """The automatic choice goes on; a lane asked for by name is never replaced and changes no state."""
    report = absent
    assert report["available"] == ["python"]
    assert report["chosen"] == "python"
    assert set(report["refusals"]) == set(_LANES)
    for lane in _LANES:
        refusal = report["refusals"][lane]
        assert refusal.startswith(f"RuntimeError: {lane.title()} ")
        assert refusal.endswith(" backend is unavailable")
        assert report["states"][lane] == report["states"]["fresh"]
    for lane in COMPILED_LANES:
        host.expect_the_command(lane, report["needs"][lane])
    assert report["states"]["python"] != report["states"]["fresh"]


@pytest.mark.parametrize("lane", COMPILED_LANES)
def test_a_library_that_does_not_fit_is_an_absent_lane(host: BareHost, lane: str) -> None:
    """A damaged file and a library of other sources name the command and leave the other lanes alone."""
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
    """After the command of the refusal the model runs on the new library and gives the same state."""
    with without_library_afterwards(host, lane):
        host.build(lane, absent["needs"][lane])
        report = _report(host)
    assert report["available"] == ["python", lane]
    assert report["chosen"] == lane
    assert report["states"][lane] == pytest.approx(report["states"]["python"], abs=1e-9)
    assert lane not in report["refusals"]


def test_an_engine_without_the_function_is_an_absent_lane(host: BareHost) -> None:
    """An engine of another version is installed, and the models that it does not know run on."""
    engine = host.source / "sc_neurocore_engine.py"
    engine.write_text('"""An engine of another version."""\n', encoding="utf-8")
    try:
        report = _report(host)
    finally:
        engine.unlink()
    assert report["available"] == ["python"]
    assert report["chosen"] == "python"
    assert report["refusals"]["rust"].endswith(" backend is unavailable")


#: Final values that a kernel writes, and the same passage of one that reports another value than its trace ends with.
_FINAL_VALUES = {
    "adaptive_threshold_if": ("*vFinal = C.double(v)", "*vFinal = C.double(v + 1.0)"),
    "aihara_map": ("*yFinal = C.double(y)", "*yFinal = C.double(y + 1.0)"),
    "alpha": ("*vFinal = C.double(v)", "*vFinal = C.double(v + 1.0)"),
    "nagumo_sato_map": ("*spikeCount = C.double(y),", "*spikeCount = C.double(y + 1.0),"),
    "resonate_and_fire": ("*xFinal = C.double(x)", "*xFinal = C.double(x + 1.0)"),
    "sc_adaptive_threshold_map": ("*spikeCount = C.double(x),", "*spikeCount = C.double(x + 1.0),"),
    "sc_chaotic_map": ("*spikeCount = C.double(x),", "*spikeCount = C.double(x + 1.0),"),
}


def test_a_library_that_contradicts_itself_changes_no_state(
    host: BareHost, absent: dict[str, Any]
) -> None:
    """The final values are compared with the traces before the model takes anything over."""
    with without_library_afterwards(host, "go"):
        with other_source(host, "go", *_FINAL_VALUES[host.kernel]):
            host.build("go", absent["needs"]["go"])
        report = _report(host)
    assert report["available"] == ["python", "go"]
    assert report["refusals"]["go"].startswith("FloatingPointError: ")
    assert report["refusals"]["go"].endswith(" disagrees with its trace")
    assert report["states"]["go"] == report["states"]["fresh"]


_STATUSES = """
import importlib, json, sys
name = sys.argv[1]
parameters, traces = json.loads(sys.argv[2])
answers = {}
for lane in ("go", "mojo"):
    wrapper = importlib.import_module(f"sc_neurocore.accel.{lane}.{name}")
    answers[lane] = []
    for steps in (1, 2, 3, 4, 5, 9):
        try:
            getattr(wrapper, "simulate_" + name)(*parameters, *[trace[:1] * steps for trace in traces])
        except Exception as error:
            answers[lane].append([type(error).__name__, str(error)])
print(json.dumps(answers))
"""


def test_every_status_of_a_kernel_is_an_error_of_its_kind(
    host: BareHost, absent: dict[str, Any]
) -> None:
    """The library returns the number of steps as its status, and both wrappers hand it on."""
    ends = ("\n\treturn 0\n}\n\nfunc main", "\n\treturn C.int32_t(steps)\n}\n\nfunc main")
    batch = BATCHES[host.kernel]
    with (
        without_library_afterwards(host, "go") as library,
        without_library_afterwards(host, "mojo") as other_lane,
    ):
        with other_source(host, "go", *ends):
            host.build("go", absent["needs"]["go"])
        shutil.copy2(library, other_lane)  # the lanes share the C signature
        request = json.dumps([batch.parameters, batch.drives])
        answers = host.run(_STATUSES, host.kernel, request)
    function = f"{host.kernel}_simulate_c"
    lanes = ["go"] if refusal_for_host() is not None else ["go", "mojo"]
    for lane in lanes:
        kinds, texts = zip(*answers[lane], strict=True)
        assert kinds == (
            "RuntimeError",
            "ValueError",
            "ValueError",
            "FloatingPointError",
            "MemoryError",
            "RuntimeError",
        )
        assert texts[0] == f"{function} rejected code 1"
        assert texts[1] == f"{function} rejected configuration"
        assert texts[2] == f"{function} rejected current"
        assert texts[3].startswith(f"{function} rejected ") and texts[3].endswith("candidate")
        assert texts[4].endswith("trace buffers cannot be allocated")
        assert texts[5] == f"{function} rejected code 9"
