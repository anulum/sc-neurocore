# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the lanes of the rate-adaptation and McKean models on a host without accelerators
"""Run the rate-adaptation and McKean models on a host that has no accelerator, and give it libraries one by one."""

from __future__ import annotations

import ctypes
import importlib
import shutil
from typing import Any

import pytest
from numpy.random import mtrand

from sc_neurocore.accel.mojo.native_library import refusal_for_host
from tests.bare_host import COMPILED_LANES, BareHost, bare_host
from tests.model_lane_reports import batch_report, other_source, without_library_afterwards
from tests.rate_model_batches import BATCHES

_LANES = ("rust", "julia", *COMPILED_LANES)


def _report(host: BareHost) -> dict[str, Any]:
    """Ask every lane of the host's model for its valid batch."""
    batch = BATCHES[host.kernel]
    return batch_report(host, {**batch.parameters, **batch.traces})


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
    """The automatic choice goes on; a lane asked for by name is never replaced and says what it needs."""
    assert absent["available"] == ["python"]
    assert absent["chosen"] == "python"
    assert list(absent["results"]) == ["python"]
    assert set(absent["refusals"]) == set(_LANES)
    for lane in _LANES:
        assert absent["refusals"][lane].startswith(f"RuntimeError: {lane} ")
        assert absent["refusals"][lane].endswith(" backend is unavailable")
    for lane in COMPILED_LANES:
        host.expect_the_command(lane, absent["needs"][lane])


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
    """After the command of the refusal the model runs on the new library and gives the same result."""
    with without_library_afterwards(host, lane):
        host.build(lane, absent["needs"][lane])
        report = _report(host)
    assert report["available"] == ["python", lane]
    assert report["chosen"] == lane
    result, expected = report["results"][lane], report["results"]["python"]
    assert list(result) == list(expected)
    assert expected["events"].count(1) == 1
    for name, values in expected.items():
        assert result[name] == pytest.approx(values, rel=1e-9, abs=0.0), name


#: For each model and fault: the lane, a passage of its kernel, the passage with the fault and what the dispatcher says.
#: The faulty state is infinite after the last step of the batch, because no kernel would go on with it.
_FAULTY_KERNELS = {
    ("benda_herz", "event"): (
        "go",
        "event: C.int32_t(event)",
        "event: C.int32_t(event + 2)",
        "Benda-Herz malformed events",
    ),
    ("benda_herz", "state"): (
        "go",
        "a: C.double(s.A)",
        "a: C.double(s.A) / ((current - 2.5) * (current - 2.5))",
        "Benda-Herz malformed adaptation",
    ),
    ("benda_herz", "final"): (
        "mojo",
        "a_final[0] = a\n",
        "a_final[0] = a + 0.5\n",
        "Benda-Herz a_final disagrees with trace",
    ),
    ("sc_stochastic_rate_adaptation", "event"): (
        "go",
        "event := C.int32_t(0)",
        "event := C.int32_t(2)",
        "SC stochastic backend returned malformed trace",
    ),
    ("sc_stochastic_rate_adaptation", "state"): (
        "go",
        "a: C.double(next)",
        "a: C.double(next) / ((current - 25) * (current - 25))",
        "SC stochastic backend returned malformed trace",
    ),
    ("sc_stochastic_rate_adaptation", "final"): (
        "mojo",
        "a_final[0] = a\n",
        "a_final[0] = a + 0.5\n",
        "SC stochastic final adaptation disagrees with trace",
    ),
    ("mckean", "event"): (
        "go",
        "event: C.int32_t(event)",
        "event: C.int32_t(event + 2)",
        "McKean backend returned malformed events",
    ),
    ("mckean", "state"): (
        "go",
        "w: C.double(s.W)",
        "w: C.double(s.W) / ((current + 0.2) * (current + 0.2))",
        "McKean backend returned malformed recovery",
    ),
    ("mckean", "final"): (
        "mojo",
        "v_final[0] = v\n",
        "v_final[0] = v + 0.5\n",
        "McKean v_final disagrees with trace",
    ),
}


@pytest.mark.parametrize("fault", ["event", "state", "final"])
def test_a_result_that_cannot_be_right_is_refused(
    host: BareHost, absent: dict[str, Any], fault: str
) -> None:
    """Events, states and final values are checked before a caller gets them, whatever library was built."""
    lane, written, instead, refusal = _FAULTY_KERNELS[host.kernel, fault]
    source = f"{host.kernel}_abi.mojo" if lane == "mojo" else None
    with without_library_afterwards(host, lane):
        with other_source(host, lane, written, instead, name=source):
            host.build(lane, absent["needs"][lane])
        report = _report(host)
    assert report["available"] == ["python", lane]
    assert report["refusals"][lane] == f"FloatingPointError: {refusal}"


@pytest.mark.parametrize("model", ["benda_herz", "sc_stochastic_rate_adaptation"])
def test_the_opened_go_library_can_still_be_imported(model: str) -> None:
    """The name ``library`` of an earlier release is there exactly when the lane is."""
    wrapper = importlib.import_module(f"sc_neurocore.accel.go.{model}")
    with pytest.warns(DeprecationWarning, match=f"Call simulate_{model}, which uses the library"):
        library = wrapper.library
    dispatcher = importlib.import_module(f"sc_neurocore.accel.{model}")
    assert isinstance(library, ctypes.CDLL) is dispatcher.backend_available("go")
