# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — lanes of the dispatchers that open their kernels themselves
"""Run models on hosts that lack their kernels, have damaged ones or get them one by one."""

from __future__ import annotations

import shutil
from contextlib import AbstractContextManager, nullcontext
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from numpy.random import mtrand

from sc_neurocore.accel.mojo.native_library import refusal_for_host
from tests.bare_host import COMPILED_LANES, BareHost
from tests.dispatcher_lanes import (
    BATCHES,
    DispatcherHosts,
    absence_reason,
    dispatcher_report,
    kernel_calls,
)
from tests.engine_requirement import require_engine
from tests.julia_requirement import require_julia, require_julia_package
from tests.model_lane_reports import other_source, without_library_afterwards

_LANES = ("rust", "julia", *COMPILED_LANES)
#: Lanes of which one is tried directly after the other, on a host with Julia and on one without it.
#: No test changes the Rust engine or Python, which give equal results: the choice between these two
#: shows only in what they refuse.
_NEIGHBOURS = list(
    dict.fromkeys(
        (model, *pair)
        for model, batch in BATCHES.items()
        for absent in ("", "julia")
        for pair in pairwise([lane for lane in (*batch.order, "python") if lane != absent])
        if pair != ("rust", "python")
    )
)


@pytest.fixture(scope="module")
def hosts(tmp_path_factory: pytest.TempPathFactory) -> DispatcherHosts:
    """Return the hosts of this module."""
    return DispatcherHosts(lambda: tmp_path_factory.mktemp("host"))


def _assert_absent(report: dict[str, Any], *lanes: str) -> None:
    """Require that a lane asked for by name is refused, moves no state and is not chosen."""
    assert report["runs"]["auto"] == report["runs"]["python"]
    assert report["states"]["auto"] == report["states"]["python"]
    for lane in lanes:
        assert report["runs"][lane].startswith("RuntimeError: ")
        assert lane.title() in report["runs"][lane]
        assert report["states"][lane] == report["states"]["fresh"]
        assert lane == "rust" or report["loaded"][lane] is False


def _assert_computed(host: BareHost, report: dict[str, Any], lane: str) -> None:
    """Require the numbers of the Python model from a lane, and its trace from each function."""
    expected = report["runs"]["python"]
    assert report["loaded"] == {lane: True}
    assert len(report["runs"][lane]) == len(expected)
    for part, other in zip(report["runs"][lane], expected, strict=True):
        assert part == pytest.approx(other, abs=1e-9)
    assert report["states"][lane] == pytest.approx(report["states"]["python"], abs=1e-9)
    for function in BATCHES[host.kernel].functions:
        (answer,) = report["calls"][function.name.format(lane)]
        assert answer[0] == pytest.approx(expected[0], abs=1e-9)


@pytest.mark.parametrize("model", BATCHES)
def test_a_bare_host_computes_in_python_and_says_what_it_lacks(
    hosts: DispatcherHosts, model: str
) -> None:
    """The functions of the dispatcher name the package or the command that brings the lane."""
    host, batch = hosts.host(model), BATCHES[model]
    calls = kernel_calls(model, *_LANES)
    report = dispatcher_report(host, "auto", "python", *_LANES, calls=calls)
    _assert_absent(report, *_LANES)
    if batch.state:
        assert report["states"]["python"] != report["states"]["fresh"]
    for function in batch.functions:
        (refusal,) = report["calls"][function.name.format("rust")]
        assert refusal.startswith(f"RuntimeError: Rust {batch.title} ")
        assert refusal.endswith(" is unavailable.")
    assert absence_reason(host, report, "julia") == (
        "The Julia backend needs juliacall with a started Julia; install the `julia` extra"
    )
    for lane in COMPILED_LANES:
        host.expect_the_command(lane, absence_reason(host, report, lane))


@pytest.mark.parametrize("lane", COMPILED_LANES)
@pytest.mark.parametrize("model", BATCHES)
def test_a_library_that_does_not_fit_is_an_absent_lane(
    hosts: DispatcherHosts, model: str, lane: str
) -> None:
    """A damaged file and a library of other sources are told apart, and the model runs on."""
    host, calls = hosts.host(model), kernel_calls(model, lane)
    with without_library_afterwards(host, lane) as library:
        library.write_bytes(b"not a shared library")
        damaged = dispatcher_report(host, "auto", "python", lane, calls=calls)
        shutil.copy2(str(mtrand.__file__), library)
        foreign = dispatcher_report(host, "auto", "python", lane, calls=calls)
    refused_unread = lane == "mojo" and refusal_for_host() is not None
    other = "cannot be loaded on this host" if refused_unread else "was built from other sources"
    for report, reason in ((damaged, "cannot be loaded on this host"), (foreign, other)):
        _assert_absent(report, lane)
        start = f"{library.name} {reason}. Run: cd {library.parent} && {lane} "
        assert absence_reason(host, report, lane).startswith(start)


@pytest.mark.parametrize(
    "model", [name for name, batch in BATCHES.items() if len(batch.functions) > 1]
)
def test_a_library_with_one_of_two_functions_is_an_absent_lane(
    hosts: DispatcherHosts, model: str
) -> None:
    """Sources from before the second function build a library that does not fit."""
    host, export = hosts.host(model), f"//export {model}_simulate_complete_c\n"
    with hosts.library(host, "go", (export, "//\n")):
        report = dispatcher_report(host, "auto", "python", "go", calls=kernel_calls(model, "go"))
    _assert_absent(report, "go")
    assert "was built from other sources" in absence_reason(host, report, "go")


@pytest.mark.parametrize("lane", COMPILED_LANES)
@pytest.mark.parametrize("model", BATCHES)
def test_the_named_command_builds_the_lane(hosts: DispatcherHosts, model: str, lane: str) -> None:
    """After the command of the refusal the first call of a function runs on the new library."""
    host = hosts.host(model)
    with hosts.library(host, lane):
        report = dispatcher_report(host, "python", lane, calls=kernel_calls(model, lane))
    _assert_computed(host, report, lane)


@pytest.mark.parametrize("lane", COMPILED_LANES)
@pytest.mark.parametrize("model", BATCHES)
def test_arguments_that_a_kernel_refuses_are_an_error(
    hosts: DispatcherHosts, model: str, lane: str
) -> None:
    """The library writes nothing, and no number of its buffer reaches the caller."""
    host, functions = hosts.host(model), BATCHES[model].functions
    calls = [
        (function.name.format(lane), arguments)
        for function in functions
        for arguments in function.refused
    ]
    with hosts.library(host, lane):
        report = dispatcher_report(host, calls=calls)
    for function in functions:
        refusal = f"FloatingPointError: {function.refusal.format(lane.title())}"
        answers = report["calls"][function.name.format(lane)]
        assert answers == [refusal] * len(function.refused)


@pytest.mark.parametrize("model", BATCHES)
def test_an_engine_without_the_function_is_an_absent_lane(
    hosts: DispatcherHosts, model: str
) -> None:
    """An engine of another version is installed, and the models that it does not know run on."""
    host = hosts.host(model)
    engine = host.source / "sc_neurocore_engine.py"
    engine.write_text('"""An engine of another version."""\n', encoding="utf-8")
    try:
        report = dispatcher_report(host, "auto", "python", "rust")
    finally:
        engine.unlink()
    _assert_absent(report, "rust")


@pytest.mark.parametrize(("model", "first", "second"), _NEIGHBOURS)
def test_the_automatic_choice_follows_the_order_of_the_model(
    hosts: DispatcherHosts, model: str, first: str, second: str
) -> None:
    """Of two lanes one runs a changed kernel, whose result tells which of them was chosen."""
    pair = {first, second}
    if "rust" in pair:
        require_engine()
    if "julia" in pair:
        require_julia()
    host = hosts.host(model, *sorted(pair & {"rust", "julia"}))
    changed = first if first != "rust" else second
    marks = BATCHES[model].marks

    def go_kernel(lane: str) -> AbstractContextManager[None]:
        if lane not in pair:
            return nullcontext()
        change = marks["go"] if lane == changed else None
        return hosts.library(host, "go", change, in_place_of=lane)

    module = other_source(host, "julia", *marks["julia"]) if changed == "julia" else nullcontext()
    with go_kernel("go"), go_kernel("mojo"), module:
        runs = dispatcher_report(host, "auto", first, second)["runs"]
    assert not isinstance(runs[first], str) and not isinstance(runs[second], str)
    assert runs["auto"] == runs[first] != runs[second]


@pytest.mark.parametrize("model", [name for name, batch in BATCHES.items() if batch.unbounded])
def test_the_automatic_choice_tries_the_engine_before_python(
    hosts: DispatcherHosts, model: str
) -> None:
    """A batch that leaves the finite numbers is refused in the words of the engine."""
    require_engine()
    unbounded = BATCHES[model].unbounded
    assert unbounded is not None
    settings, inputs = unbounded
    host = hosts.host(model, "rust")
    report = dispatcher_report(host, "auto", "rust", "python", settings=settings, inputs=inputs)
    runs = report["runs"]
    assert "Error: " in runs["rust"] and runs["python"].startswith("ValueError: ")
    assert runs["auto"] == runs["rust"] != runs["python"]
    assert report["states"]["auto"] == report["states"]["fresh"]


@pytest.mark.parametrize(
    "model",
    [
        name
        for name, batch in BATCHES.items()
        if batch.order.index("go") < batch.order.index("julia")
    ],
)
def test_the_automatic_choice_of_go_does_not_start_julia(
    hosts: DispatcherHosts, model: str
) -> None:
    """A process that runs on the Go library does not wait for Julia."""
    require_julia_package()
    host = hosts.host(model, "julia")
    with hosts.library(host, "go", BATCHES[model].marks["go"]):
        report = dispatcher_report(host, "auto", "python")
    assert report["runs"]["auto"] != report["runs"]["python"]
    assert report["julia_started"] is False


@pytest.mark.parametrize("model", BATCHES)
def test_a_package_without_the_julia_source_names_the_file(
    hosts: DispatcherHosts, model: str
) -> None:
    """The wheel does not ship the sources; the file is looked for before Julia is started."""
    host = hosts.host(model)
    source = host.folder("julia") / f"{model}.jl"
    original = source.resolve()
    source.unlink()
    try:
        report = dispatcher_report(
            host, "auto", "python", "julia", calls=kernel_calls(model, "julia")
        )
    finally:
        source.symlink_to(original)
    _assert_absent(report, "julia")
    assert absence_reason(host, report, "julia") == f"{source.name} is missing at {source.parent}"


@pytest.mark.parametrize("model", BATCHES)
def test_a_julia_that_does_not_start_is_an_absent_lane(
    hosts: DispatcherHosts, tmp_path: Path, model: str
) -> None:
    """The bridge is installed and its Julia is missing: the model runs on in Python."""
    require_julia_package()
    broken = {
        "PYTHON_JULIACALL_EXE": str(tmp_path / "no-julia"),
        "PYTHON_JULIACALL_PROJECT": str(tmp_path),
        "PYTHON_JULIACALL_INIT": "yes",
    }
    host, calls = hosts.host(model, "julia"), kernel_calls(model, "julia")
    report = dispatcher_report(host, "auto", "python", "julia", calls=calls, environment=broken)
    _assert_absent(report, "julia")
    assert absence_reason(host, report, "julia") == (
        "Julia did not start. Check the PYTHON_JULIACALL settings"
    )


@pytest.mark.parametrize("model", BATCHES)
def test_a_source_that_julia_does_not_take_is_an_absent_lane(
    hosts: DispatcherHosts, model: str
) -> None:
    """Julia runs and refuses the source: the model runs on in Python."""
    require_julia()
    host, calls = hosts.host(model, "julia"), kernel_calls(model, "julia")
    with other_source(host, "julia", "\nmodule ", "\nmodule (("):
        report = dispatcher_report(host, "auto", "python", "julia", calls=calls)
    _assert_absent(report, "julia")
    assert absence_reason(host, report, "julia") == f"{model}.jl does not load in this Julia"


@pytest.mark.parametrize("model", BATCHES)
def test_the_first_call_of_a_function_starts_julia(hosts: DispatcherHosts, model: str) -> None:
    """Nothing has to be loaded before; the module gives the numbers of the Python model."""
    require_julia()
    host = hosts.host(model, "julia")
    report = dispatcher_report(host, "python", "julia", calls=kernel_calls(model, "julia"))
    _assert_computed(host, report, "julia")
