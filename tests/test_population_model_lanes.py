# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — lanes of the population models on a host without accelerators

"""Run the population-rate models on a host that has no accelerator, and give it libraries one by one."""

from __future__ import annotations

import _ctypes
import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.accel.mojo.native_library import refusal_for_host
from tests.bare_host import COMPILED_LANES, BareHost, bare_host
from tests.population_kernels import PARAMETERS, TRACES

_LANES = ("rust", "julia", *COMPILED_LANES)
_UNITS = {
    "wilson_cowan": ("WilsonCowanUnit", [4, 3.0]),
    "jansen_rit": ("JansenRitUnit", TRACES["jansen_rit"]),
    "wong_wang": ("WongWangUnit", TRACES["wong_wang"]),
    "ermentrout_kopell_pop": ("ErmentroutKopellPopulation", TRACES["ermentrout_kopell_pop"]),
}
_REPORT = """
import importlib, json, sys
name = sys.argv[1]
unit_name, inputs, parameters, traces = json.loads(sys.argv[2])
dispatcher = importlib.import_module("sc_neurocore.accel." + name)
unit_class = getattr(importlib.import_module("sc_neurocore.neurons.models." + name), unit_name)
report = {"chosen": dispatcher.auto_backend(), "available": [], "states": {}, "refusals": {}, "needs": {}}
for lane in ("python", "rust", "julia", "go", "mojo"):
    if dispatcher.backend_available(lane):
        report["available"].append(lane)
    unit = unit_class()
    try:
        unit.simulate(*inputs, backend=lane)
    except (RuntimeError, FloatingPointError) as error:
        report["refusals"][lane] = f"{type(error).__name__}: {error}"
    report["states"][lane] = vars(unit)
report["states"]["fresh"] = vars(unit_class())
for lane in ("go", "mojo"):
    wrapper = importlib.import_module(f"sc_neurocore.accel.{lane}.{name}")
    try:
        getattr(wrapper, "simulate_" + name)(*parameters, *traces)
    except ImportError as error:
        report["needs"][lane] = str(error)
if hasattr(dispatcher, "simulate_rust"):
    try:
        dispatcher.simulate_rust(*parameters, *inputs)
    except RuntimeError as error:
        report["needs"]["rust"] = str(error)
print(json.dumps(report))
"""


def _report(host: BareHost) -> dict[str, Any]:
    """Ask every lane of the host's model for the same batch."""
    model = host.kernel
    request = [*_UNITS[model], PARAMETERS[model], TRACES[model]]
    return host.run(_REPORT, model, json.dumps(request))


def _folder(host: BareHost, lane: str) -> Path:
    """Return the folder of the host in which the library of ``lane`` belongs."""
    return host.source / "sc_neurocore/accel" / lane / host.kernel


@contextmanager
def _without_library_afterwards(host: BareHost, lane: str) -> Iterator[Path]:
    """Give the place of the library to a test and empty it again."""
    library = _folder(host, lane) / f"lib{host.kernel}.so"
    try:
        yield library
    finally:
        library.unlink(missing_ok=True)


@pytest.fixture(scope="module", params=list(PARAMETERS))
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
        assert refusal.lower().startswith(f"runtimeerror: {lane} ")
        assert refusal.rstrip(".").endswith(" backend is unavailable")
        assert report["states"][lane] == report["states"]["fresh"]
    for lane in COMPILED_LANES:
        host.expect_the_command(lane, report["needs"][lane])
    if host.kernel == "wilson_cowan":  # the only one with a function for each lane
        assert report["needs"]["rust"] == "Rust WilsonCowan backend is unavailable."
    assert report["states"]["python"] != report["states"]["fresh"]


@pytest.mark.parametrize("lane", COMPILED_LANES)
def test_a_library_that_does_not_fit_is_an_absent_lane(host: BareHost, lane: str) -> None:
    """A damaged file and a library of other sources name the command and leave the other lanes alone."""
    with _without_library_afterwards(host, lane) as library:
        library.write_bytes(b"not a shared library")
        damaged = _report(host)
        shutil.copy2(_ctypes.__file__, library)
        foreign = _report(host)
    refused_unread = lane == "mojo" and refusal_for_host() is not None
    other = "cannot be loaded on this host" if refused_unread else "was built from other sources"
    for report, reason in ((damaged, "cannot be loaded on this host"), (foreign, other)):
        assert report["available"] == ["python"]
        assert report["chosen"] == "python"
        assert report["refusals"][lane].rstrip(".").endswith(" backend is unavailable")
        needs = report["needs"][lane]
        assert needs.startswith(f"{library.name} {reason}. Run: cd {library.parent} && {lane} ")


@pytest.mark.parametrize("lane", COMPILED_LANES)
def test_the_named_command_builds_the_lane(
    host: BareHost, absent: dict[str, Any], lane: str
) -> None:
    """After the command of the refusal the model runs on the new library and gives the same state."""
    with _without_library_afterwards(host, lane):
        host.build(lane, absent["needs"][lane])
        report = _report(host)
    assert report["available"] == ["python", lane]
    assert report["chosen"] == lane
    assert report["states"][lane] == pytest.approx(report["states"]["python"], abs=1e-9)
    assert lane not in report["refusals"]


#: A final value that the kernel writes, and the same line of a kernel that reports another one than its trace ends with.
_FINAL_VALUES = {
    "wilson_cowan": ("*eFinalOut = C.double(e)", "*eFinalOut = C.double(e + 0.5)"),
    "jansen_rit": ("*y1Final = C.double(y0f)", "*y1Final = C.double(y0f + 1.0)"),
    "wong_wang": ("*s1FinalOut = C.double(s1)", "*s1FinalOut = C.double(s1 + 0.5)"),
    "ermentrout_kopell_pop": ("*vFinal = C.double(r)", "*vFinal = C.double(r + 1.0)"),
}


def test_a_library_that_contradicts_itself_changes_no_state(
    host: BareHost, absent: dict[str, Any]
) -> None:
    """The final values are compared with the traces before the model takes anything over."""
    source = _folder(host, "go") / f"{host.kernel}.go"
    original = source.resolve()
    text = original.read_text(encoding="utf-8")
    written, falsified = _FINAL_VALUES[host.kernel]
    assert written in text
    with _without_library_afterwards(host, "go"):
        source.unlink()
        source.write_text(text.replace(written, falsified), encoding="utf-8")
        try:
            host.build("go", absent["needs"]["go"])
        finally:
            source.unlink()
            source.symlink_to(original)
        report = _report(host)
    assert report["available"] == ["python", "go"]
    assert report["refusals"]["go"].startswith("FloatingPointError: ")
    assert " disagrees with " in report["refusals"]["go"]
    assert report["states"]["go"] == report["states"]["fresh"]
