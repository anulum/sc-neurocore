# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the backends that neuron models open themselves

"""Hold the neuron models that open their backends themselves to hosts that really lack a lane.

A lane is told from the others by a kernel whose source halves the current: its numbers differ from those of Python by
far more than any rounding. The automatic choice has taken the lane whose numbers it returns.
"""

from __future__ import annotations

import shutil
from typing import Any

import pytest
from numpy.random import mtrand

from sc_neurocore.accel.mojo.native_library import refusal_for_host
from tests.bare_host import COMPILED_LANES, BareHost
from tests.julia_requirement import require_julia
from tests.model_lane_reports import other_source, write_order
from tests.model_loader_host import (
    MODELS,
    build_go,
    library_of,
    model_host,
    report_of,
    taken,
)

NATIVE = ("rust", "julia", *COMPILED_LANES)


@pytest.fixture(scope="module", params=MODELS)
def bare(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> BareHost:
    """Lay out one host for each model, without any accelerated lane."""
    return model_host(tmp_path_factory.mktemp(request.param), request.param)


@pytest.fixture
def empty(bare: BareHost) -> Any:
    """Take the libraries that a test has built away again."""
    yield bare
    for lane in COMPILED_LANES:
        library_of(bare, lane).unlink(missing_ok=True)


def _expect_refused(answer: dict[str, Any], lane: str) -> None:
    """Check that a lane that was asked for by name is refused by its name and left the state alone."""
    assert answer["error"].lower().startswith(f"runtimeerror: {lane} ")
    assert "unavailable" in answer["error"] or "is not built; run " in answer["error"]
    assert answer["unchanged"] is True


def test_a_bare_host_computes_in_python_and_refuses_the_named_lanes(bare: BareHost) -> None:
    """The automatic choice ends at Python, and no named lane is replaced by another one."""
    report = report_of(bare)
    assert report["auto"] == report["python"]
    assert report["python"]["spikes"] > 0
    for lane in NATIVE:
        _expect_refused(report[lane], lane)


@pytest.mark.parametrize("lane", COMPILED_LANES)
def test_a_library_that_does_not_fit_is_an_absent_lane(empty: BareHost, lane: str) -> None:
    """A cut-off file and a library without the function leave the other lanes alone."""
    library = library_of(empty, lane)
    library.write_bytes(b"\x7fELF")
    damaged = report_of(empty)
    shutil.copy2(str(mtrand.__file__), library)
    for report in (damaged, report_of(empty)):
        assert report["auto"] == report["python"]
        _expect_refused(report[lane], lane)


def test_the_automatic_choice_takes_the_library_that_is_there(empty: BareHost) -> None:
    """The Go library alone is taken. Beside a Mojo library that computes something else the order decides.

    Both lanes have the same C signature, so a Go build stands in the place of the Mojo library. An older processor
    refuses every Mojo library.
    """
    model = MODELS[empty.kernel]
    halved = build_go(empty, model.halved["go"])
    alone = report_of(empty)
    assert alone["auto"] == alone[taken(empty.kernel, ["go"])]
    assert alone["go"]["trace"] != pytest.approx(alone["python"]["trace"], abs=1.0e-3)
    halved.rename(library_of(empty, "mojo"))
    second = report_of(empty)
    _expect_refused(second["go"], "go")
    if refusal_for_host() is not None:
        assert second["auto"] == second["python"]
        return
    assert second["mojo"] == alone["go"]
    assert second["auto"] == second[taken(empty.kernel, ["mojo"])]
    build_go(empty)
    both = report_of(empty)
    assert both["go"]["trace"] == pytest.approx(both["python"]["trace"], abs=1.0e-9)
    assert both["auto"] == both[taken(empty.kernel, COMPILED_LANES)]


@pytest.mark.parametrize(
    ("name", "changed"), [(name, changed) for name in MODELS for changed in MODELS[name].faults]
)
def test_a_result_that_contradicts_itself_changes_no_state(
    tmp_path_factory: pytest.TempPathFactory, name: str, changed: tuple[str, str]
) -> None:
    """The model compares the traces, the events and the last state before it takes anything over."""
    host = model_host(tmp_path_factory.mktemp("faulty"), name)
    build_go(host, changed)
    report = report_of(host)
    assert report["go"] == {
        "error": f"FloatingPointError: {MODELS[name].faults[changed]}",
        "unchanged": True,
    }
    assert report["auto"] == report[taken(name, ["go"])]


@pytest.mark.parametrize(
    ("name", "changed"),
    [(name, changed) for name in MODELS for changed in MODELS[name].julia_faults],
)
def test_a_trace_of_another_length_changes_no_state(
    tmp_path_factory: pytest.TempPathFactory, name: str, changed: tuple[str, str]
) -> None:
    """Only Julia and the engine choose the length themselves."""
    require_julia()
    host = model_host(tmp_path_factory.mktemp("short"), name, lanes=["julia"])
    with other_source(host, "julia", *changed):
        report = report_of(host)
    assert report["julia"] == {"error": MODELS[name].julia_faults[changed], "unchanged": True}


@pytest.mark.parametrize("name", MODELS)
def test_the_engine_is_taken_where_the_order_names_it(
    tmp_path_factory: pytest.TempPathFactory, name: str
) -> None:
    """Beside the engine stands a Go library that computes something else."""
    host = model_host(tmp_path_factory.mktemp("engine"), name, lanes=["rust"])
    model = MODELS[name]
    alone = report_of(host)
    assert alone["auto"] == alone["rust"]
    assert alone["rust"]["trace"] == pytest.approx(alone["python"]["trace"], abs=1.0e-9)
    build_go(host, model.halved["go"])
    report = report_of(host)
    assert report["auto"] == report[taken(name, ["rust", "go"])]


@pytest.mark.parametrize("name", MODELS)
def test_julia_is_taken_where_the_order_names_it(
    tmp_path_factory: pytest.TempPathFactory, name: str
) -> None:
    """The Julia source halves the current, the Go library does not."""
    require_julia()
    host = model_host(tmp_path_factory.mktemp("julia"), name, lanes=["julia"])
    model = MODELS[name]
    with other_source(host, "julia", *model.halved["julia"]):
        alone = report_of(host)
        build_go(host)
        report = report_of(host)
    assert alone["auto"] == alone[taken(name, ["julia"])]
    assert alone["julia"]["trace"] != pytest.approx(alone["python"]["trace"], abs=1.0e-3)
    assert report["auto"] == report[taken(name, ["julia", "go"])]


@pytest.mark.parametrize("name", [name for name in MODELS if MODELS[name].measured_as])
def test_a_measured_order_comes_before_the_static_one(
    tmp_path_factory: pytest.TempPathFactory, name: str
) -> None:
    """A host whose table names Go first takes it although the engine is there. Unknown lanes are passed over."""
    host = model_host(tmp_path_factory.mktemp("measured"), name, lanes=["rust"])
    model = MODELS[name]
    build_go(host, model.halved["go"])
    for order, chosen in (
        (["go", "rust"], "go"),
        (["rust", "go"], "rust"),
        (["unknown", "go"], "go"),
    ):
        write_order(host, model.measured_as, order)
        report = report_of(host)
        assert report["auto"] == report[chosen]
