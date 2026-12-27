# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — results that a dispatcher does not take from its kernels
"""Give dispatchers kernels of other sources whose results cannot be true.

Every kernel is a real one: a library or a Julia module made from its source with one changed
passage.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pytest

from tests.bare_host import BareHost
from tests.dispatcher_lanes import (
    BATCHES,
    DispatcherHosts,
    Passage,
    dispatcher_report,
)
from tests.julia_requirement import require_julia
from tests.model_lane_reports import other_source


@dataclass(frozen=True)
class WrongKernel:
    """A changed kernel and what is said about its results.

    Attributes
    ----------
    model : str
        One of :data:`tests.dispatcher_lanes.BATCHES`.
    change : Passage
        The passage of the source and what stands there instead.
    calls : Sequence[Sequence[object]]
        Arguments with which the function of the dispatcher is called.
    reasons : Sequence[str]
        The refusal of each call.
    function : str, default="simulate_{}"
        Name of the function, with ``{}`` for the lane.
    """

    model: str
    change: Passage
    calls: Sequence[Sequence[object]]
    reasons: Sequence[str]
    function: str = "simulate_{}"


def _poisson(*steps: int) -> list[Sequence[object]]:
    """Return the arguments of the Poisson batch for each number of steps."""
    return [(250.0, 1.0, 0xACE1, n_steps, -1.0) for n_steps in steps]


_GO = {
    "poisson, events that are neither zero nor one": WrongKernel(
        "poisson",
        (
            "staged[index] = float64(event)",
            "zero := float64(rateHz) - float64(rateHz)\n"
            "\t\tstaged[index] = []float64{2, 0.5, -1, zero / zero}[n%4]",
        ),
        _poisson(1, 2, 3, 4),
        ["Poisson backend returned non-binary events."] * 4,
    ),
    "poisson, one spike more than events": WrongKernel(
        "poisson",
        ("return C.int64_t(spikes)", "return C.int64_t(spikes + 1)"),
        _poisson(0, 1),
        ["Poisson C ABI spike count disagrees with its event trace."] * 2,
    ),
    "poisson, a state that is none of the generator": WrongKernel(
        "poisson",
        (
            "staged[n] = float64(final.RNGState)",
            "zero := float64(rateHz) - float64(rateHz)\n"
            "\tlast := float64(final.RNGState)\n"
            "\tstaged[n] = []float64{0, 1.5, -last, 65536, 1 / zero, zero / zero}[n%6]",
        ),
        _poisson(*range(6)),
        ["Poisson backend returned an invalid LFSR state."] * 6,
    ),
    "mcculloch_pitts, one event more than ones": WrongKernel(
        "mcculloch_pitts",
        ("return C.int64_t(eventCount)", "return C.int64_t(eventCount + 1)"),
        [(2, ["int64", [1, 2, 2]], ["uint8", [0, 1, 0]]), (2, ["int64", [2]], ["uint8", [0]])],
        [
            "McCulloch-Pitts backend event count disagrees with its event trace.",
            "McCulloch-Pitts backend returned an invalid event count.",
        ],
        "evaluate_{}",
    ),
    "iqif, another voltage at the end than in the trace": WrongKernel(
        "iqif",
        ("staged[n] = float64(final.V)", "staged[n] = float64(final.V + 1)"),
        [(128, 128, 200, 128, 1, 1, 255, 0, 1, 40)],
        ["IQIF backend final voltage disagrees with its trace."],
    ),
    "quadratic_if, one event more than ones": WrongKernel(
        "quadratic_if",
        ("return C.int64_t(count)", "return C.int64_t(count + 1)"),
        [(-1.0, -1.0, 1.0, 0.01, False, 1, 40.0)],
        ["Go Quadratic IF kernel rejected its packet."],
        "simulate_{}_complete",
    ),
    "theta, one event more than ones": WrongKernel(
        "theta",
        ("return C.int64_t(count)", "return C.int64_t(count + 1)"),
        [(0.0, 0.01, 1, 40.0)],
        ["Go Theta kernel rejected its packet."],
        "simulate_{}_complete",
    ),
    "dpi_neuron, one event more than ones": WrongKernel(
        "dpi_neuron",
        ("return C.int64_t(spikes)", "return C.int64_t(spikes + 1)"),
        [(*BATCHES["dpi_neuron"].functions[1].arguments[:-2], 1, 50.0)],
        ["Go DPI complete kernel rejected its packet."],
        "simulate_{}_complete",
    ),
    "lapicque, one event more than ones": WrongKernel(
        "lapicque",
        ("return C.int64_t(eventCount)", "return C.int64_t(eventCount + 1)"),
        [(*BATCHES["lapicque"].functions[1].arguments[:-2], 1, 2.2)],
        ["Go Lapicque event count disagrees with its event trace."],
        "simulate_{}_complete",
    ),
    "perfect_integrator, one event more than ones": WrongKernel(
        "perfect_integrator",
        ("return C.int64_t(count)", "return C.int64_t(count + 1)"),
        [(0.0, 1.0, 1.0, 0.0, 0.1, False, 1, 2.2)],
        ["Go PerfectIntegrator kernel rejected its packet."],
        "simulate_{}_complete",
    ),
}
_JULIA = {
    "poisson, no numbers, no row, no state": WrongKernel(
        "poisson",
        (
            "return (events=events, rng_state_f=state.rng_state)",
            'wrong = (("none", 1), (events, "none"), (reshape(events, 1, :), 1), (events, true))\n'
            "    return NamedTuple{(:events, :rng_state_f)}(wrong[mod1(n_steps, 4)])",
        ),
        _poisson(1, 2, 3, 4),
        [
            "Poisson backend returned non-numeric state.",
            "Poisson backend returned non-numeric state.",
            "Poisson backend returned a malformed event trace.",
            "Poisson backend returned an invalid LFSR state.",
        ],
    ),
    "mcculloch_pitts, no count": WrongKernel(
        "mcculloch_pitts",
        ("return (events=events, event_count=event_count)", "return events"),
        [(2, ["int64", [2]], ["uint8", [0]])],
        ["McCulloch-Pitts backend returned a malformed result."],
        "evaluate_{}",
    ),
    "iqif, no final voltage": WrongKernel(
        "iqif",
        ("vf=state.v)", 'vf="none")'),
        [(128, 128, 200, 128, 1, 1, 255, 0, 1, 40)],
        ["IQIF backend returned non-numeric state."],
    ),
}

#: A passage of the Go source of the differential-pair integrator before which a test spoils the
#: results of 1, 2, 3 and 4 steps, and what the model says to each of them.
_DPI_COPY = "copy(unsafe.Slice((*float64)(unsafe.Pointer(iMemOutput)), n+1), stagedIMem)"
_SPOILED_DPI = """zero := input - input
	switch n {
	case 1:
		stagedIMem[0] = zero / zero
	case 2:
		stagedIMem[0] = 0
	case 3:
		stagedIMem[n] = 0.5
	case 4:
		events[0] = 2
	}
	"""
_DPI_REFUSALS = [
    "FloatingPointError: DPI backend returned non-finite state",
    "RuntimeError: DPI backend returned state outside the physical domain",
    "RuntimeError: DPI backend final state disagrees with its traces",
    "RuntimeError: DPI backend returned non-binary events",
]


@pytest.fixture(scope="module")
def hosts(tmp_path_factory: pytest.TempPathFactory) -> DispatcherHosts:
    """Return the hosts of this module."""
    return DispatcherHosts(lambda: tmp_path_factory.mktemp("host"))


def _assert_refused(host: BareHost, wrong: WrongKernel, lane: str) -> None:
    """Require the reasons from every call, and a model that keeps its state.

    The automatic choice finds no other kernel on this host. It must not hide the refusal by a run
    in Python.
    """
    function = wrong.function.format(lane)
    calls = [(function, arguments) for arguments in wrong.calls]
    report = dispatcher_report(host, lane, "auto", calls=calls)
    refusals = [f"FloatingPointError: {reason}" for reason in wrong.reasons]
    assert report["calls"][function] == refusals
    assert report["runs"]["auto"] == report["runs"][lane]
    assert report["runs"][lane] in refusals
    assert report["states"][lane] == report["states"]["auto"] == report["states"]["fresh"]


@pytest.mark.parametrize("wrong", _GO.values(), ids=_GO)
def test_a_library_of_other_sources_that_answers_wrongly_is_refused(
    hosts: DispatcherHosts, wrong: WrongKernel
) -> None:
    """The numbers of the library are checked, and the model goes no step with them."""
    host = hosts.host(wrong.model)
    with hosts.library(host, "go", wrong.change):
        _assert_refused(host, wrong, "go")


@pytest.mark.parametrize("wrong", _JULIA.values(), ids=_JULIA)
def test_a_module_of_other_sources_that_answers_wrongly_is_refused(
    hosts: DispatcherHosts, wrong: WrongKernel
) -> None:
    """A result that holds no numbers or has another shape does not reach the model."""
    require_julia()
    host = hosts.host(wrong.model, "julia")
    with other_source(host, "julia", *wrong.change):
        _assert_refused(host, wrong, "julia")


def test_the_integrator_model_takes_no_state_that_cannot_be_true(hosts: DispatcherHosts) -> None:
    """The model checks the numbers of a library before it moves its own state."""
    host = hosts.host("dpi_neuron")
    with hosts.library(host, "go", (_DPI_COPY, _SPOILED_DPI + _DPI_COPY)):
        for n_steps, refusal in enumerate(_DPI_REFUSALS, start=1):
            report = dispatcher_report(host, "go", inputs=(n_steps, 50.0))
            assert report["runs"]["go"] == refusal
            assert report["states"]["go"] == report["states"]["fresh"]


def test_the_integrator_model_takes_no_trace_of_another_length(hosts: DispatcherHosts) -> None:
    """A Julia module of other sources returns fewer currents than steps."""
    require_julia()
    host = hosts.host("dpi_neuron", "julia")
    with other_source(host, "julia", "i_mem=i_mem_trace,", "i_mem=zeros(0),"):
        report = dispatcher_report(host, "julia")
    assert report["runs"]["julia"] == "RuntimeError: DPI backend returned an invalid packet shape"
    assert report["states"]["julia"] == report["states"]["fresh"]
