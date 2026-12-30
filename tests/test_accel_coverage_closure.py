# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Three rate units where a backend is absent, damaged or wrong

"""The rate units refuse a backend that is absent, damaged or gives a wrong result, and say so.

Every host is a real one (:mod:`tests.rate_unit_host`): an interpreter without the engine or the
Julia bridge, a file in the place of a library, or a library built from a changed source.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from numpy.random import mtrand

from sc_neurocore.accel import sigmoid_rate, threshold_linear_rate
from tests.engine_requirement import require_engine
from tests.julia_requirement import require_julia, require_julia_package
from tests.rate_unit_host import STEPS, UNITS, RateUnitHost, rate_unit_host
from tests.studio_reduced_interpreter import run_in_reduced_interpreter

#: The refusal of each native function before its backend was loaded.
UNLOADED = {
    "rust": "RuntimeError: Rust {} engine is unavailable.",
    "julia": "RuntimeError: Julia {} module is unavailable.",
    "go": "RuntimeError: Go {} library is unavailable.",
    "mojo": "RuntimeError: Mojo {} library is unavailable.",
}


@pytest.fixture(scope="module")
def bare(tmp_path_factory: pytest.TempPathFactory) -> RateUnitHost:
    """Lay out a host without the engine, the Julia bridge and compiled libraries.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Maker of folders for the module.

    Returns
    -------
    RateUnitHost
        The host.
    """
    withheld = ["sc-neurocore-engine", "juliacall"]
    return rate_unit_host(tmp_path_factory.mktemp("bare"), withheld=withheld)


@pytest.fixture(scope="module")
def with_bridge(tmp_path_factory: pytest.TempPathFactory) -> RateUnitHost:
    """Lay out a host with the Julia bridge, without the engine and compiled libraries.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Maker of folders for the module.

    Returns
    -------
    RateUnitHost
        The host.
    """
    return rate_unit_host(tmp_path_factory.mktemp("bridge"), withheld=["sc-neurocore-engine"])


def _expected(unit: str) -> list[float]:
    """Work out the batch of a unit from its equation.

    The first two relax exponentially: the membrane of the escape unit from -70 towards 5 above
    it with a time constant of 10 steps, the sigmoid rate from 0 towards the logistic function of
    the input with one of 100 steps. The threshold-linear rate is its input. The hazard of the
    escape unit is so small here that it does not spike.

    Parameters
    ----------
    unit : str
        One of :data:`tests.rate_unit_host.UNITS`.

    Returns
    -------
    list[float]
        The trace.
    """
    steps = range(1, STEPS + 1)
    if unit == "escape_rate":
        return [-70.0 + 5.0 * (1.0 - math.exp(-step / 10.0)) for step in steps]
    if unit == "sigmoid_rate":
        target = 1.0 / (1.0 + math.exp(-3.0))
        return [target * (1.0 - math.exp(-step / 100.0)) for step in steps]
    return [3.0] * STEPS


def _assert_absent(report: dict[str, Any], *lanes: str) -> None:
    """Require that every unit refuses the lanes by name and chooses Python by itself.

    Parameters
    ----------
    report : dict[str, Any]
        Answers of the host to ``auto``, ``python`` and the lanes.
    *lanes : str
        The lanes that the host does not have.
    """
    assert report["units"].keys() == UNITS.keys()
    for name, answers in report["units"].items():
        title = UNITS[name].title
        runs = answers["runs"]
        assert runs["auto"] == runs["python"] == pytest.approx(_expected(name), rel=1e-12)
        assert {lane: runs[lane] for lane in lanes} == {
            lane: f"RuntimeError: {lane.title()} {title} backend is unavailable." for lane in lanes
        }
        refusals = {lane: UNLOADED[lane].format(title) for lane in lanes}
        assert answers["unloaded"] == answers["negative"] == refusals


def test_the_installed_engine_computes_the_batch(tmp_path: Path) -> None:
    """With the engine alone, it answers for its name, and the automatic choice finds a backend.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test for the host.
    """
    require_engine()
    report = rate_unit_host(tmp_path, withheld=["juliacall"]).report("auto", "rust")
    assert report["units"].keys() == UNITS.keys()
    for name, answers in report["units"].items():
        batch = pytest.approx(_expected(name), rel=1e-12)
        assert answers["unloaded"] == {"rust": batch}
        assert answers["runs"] == {"auto": batch, "rust": batch}


def test_a_host_without_accelerators_refuses_each_backend_by_name(bare: RateUnitHost) -> None:
    """The automatic choice is Python, and a backend asked for by name is not replaced.

    Parameters
    ----------
    bare : RateUnitHost
        A host without any accelerator.
    """
    lanes = ("rust", "julia", "go", "mojo")
    report = bare.report("auto", "python", *lanes)
    _assert_absent(report, *lanes)
    assert report["juliacall"] is False


def test_the_population_unit_refuses_the_absent_engine_by_name(bare: RateUnitHost) -> None:
    """The Wilson-Cowan unit runs in Python where the engine is not installed.

    Parameters
    ----------
    bare : RateUnitHost
        A host without any accelerator.
    """
    answer = run_in_reduced_interpreter(
        bare.interpreter,
        "import json\n"
        "from sc_neurocore.accel import wilson_cowan\n"
        "from sc_neurocore.neurons.models.wilson_cowan import WilsonCowanUnit\n"
        "refusals = []\n"
        "arguments = [0.1, 0.05, 10.0, 6.0, 10.0, 1.0, 1.0, 2.0, 1.2, 2.8, 0.1, 3, 1.0]\n"
        "for call in (lambda: WilsonCowanUnit().simulate(3, 1.0, backend='rust'),\n"
        "             lambda: wilson_cowan.simulate_rust(*arguments)):\n"
        "    try:\n"
        "        call()\n"
        "    except RuntimeError as error:\n"
        "        refusals.append(str(error))\n"
        "print(json.dumps({'rust': wilson_cowan.backend_available('rust'), 'refusals': refusals}))",
    )
    refusal = "Rust WilsonCowan backend is unavailable."
    assert answer == {"rust": False, "refusals": [refusal, refusal]}


@pytest.mark.parametrize("kind", ["no library", "another library"])
def test_a_file_that_is_not_the_kernel_is_an_absent_backend(bare: RateUnitHost, kind: str) -> None:
    """A file that the loader refuses and a library without the function are no backend.

    Parameters
    ----------
    bare : RateUnitHost
        A host without any accelerator.
    kind : str
        What lies in the place of the libraries.
    """
    content = Path(str(mtrand.__file__)) if kind == "another library" else b"not a shared library"
    with bare.libraries(content):
        _assert_absent(bare.report("auto", "python", "go", "mojo"), "go", "mojo")


def test_a_package_without_the_julia_sources_does_not_start_julia(tmp_path: Path) -> None:
    """The bridge is installed, and the sources that a wheel does not ship are missing.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test.
    """
    require_julia_package()
    withheld = ["sc-neurocore-engine"]
    host = rate_unit_host(tmp_path, withheld=withheld, without_julia_sources=True)
    report = host.report("auto", "python", "julia")
    _assert_absent(report, "julia")
    assert report["juliacall"] is False


def test_a_julia_that_does_not_start_is_an_absent_backend(
    with_bridge: RateUnitHost, tmp_path: Path
) -> None:
    """The bridge is installed and its Julia is missing: the units run on in Python.

    Parameters
    ----------
    with_bridge : RateUnitHost
        A host with the Julia bridge alone.
    tmp_path : Path
        Folder of the test, in which no Julia is.
    """
    require_julia_package()
    broken = {
        "PYTHON_JULIACALL_EXE": str(tmp_path / "no-julia"),
        "PYTHON_JULIACALL_PROJECT": str(tmp_path),
        "PYTHON_JULIACALL_INIT": "yes",
    }
    _assert_absent(with_bridge.report("auto", "python", "julia", environment=broken), "julia")


def test_a_julia_source_that_does_not_load_is_an_absent_backend(with_bridge: RateUnitHost) -> None:
    """Julia runs and refuses the source of the unit: the unit runs on in Python.

    Parameters
    ----------
    with_bridge : RateUnitHost
        A host with the Julia bridge alone.
    """
    require_julia()
    with with_bridge.julia_source("sigmoid_rate", {"\nmodule SigmoidRateAccel": "\nmodule (("}):
        report = with_bridge.report("auto", "python", "julia", units=["sigmoid_rate"])
    runs = report["units"]["sigmoid_rate"]["runs"]
    assert runs["auto"] == runs["python"]
    assert runs["julia"] == "RuntimeError: Julia SigmoidRate backend is unavailable."
    assert report["juliacall"] is True


@pytest.mark.parametrize("unit", UNITS)
def test_a_built_library_computes_the_batch_and_refuses_a_negative_length(
    bare: RateUnitHost, tmp_path: Path, unit: str
) -> None:
    """The Go kernel gives the trace of the equation, and its refusal is an error in Python.

    Parameters
    ----------
    bare : RateUnitHost
        A host without any accelerator.
    tmp_path : Path
        Folder of the test for the compiler.
    unit : str
        The unit.
    """
    with bare.go_library(unit, tmp_path):
        answers = bare.report("auto", "go", units=[unit])["units"][unit]
    title = UNITS[unit].title
    assert answers["unloaded"] == {"go": UNLOADED["go"].format(title)}
    assert answers["runs"]["go"] == pytest.approx(_expected(unit), rel=1e-12)
    assert answers["runs"]["auto"] == pytest.approx(_expected(unit), rel=1e-12)
    refusal = f"FloatingPointError: Go {title} kernel rejected the contract."
    assert answers["negative"] == {"go": refusal}


_NOT_A_NUMBER = "(final.V - final.V) / (final.V - final.V)"


@pytest.mark.parametrize(
    ("unit", "written", "instead", "reason"),
    [
        (
            "escape_rate",
            "C.int64_t(spikes)",
            "C.int64_t(spikes + 1)",
            "C ABI spike count disagrees",
        ),
        ("escape_rate", "= float64(event)", "= float64(event) + 2", "returned non-binary events"),
        ("escape_rate", "= float64(final.RNGState)", "= 0", "returned an invalid LFSR state"),
        ("escape_rate", "= final.V\n", f"= {_NOT_A_NUMBER}\n", "returned a non-finite state"),
        ("sigmoid_rate", "= final.R", "= final.R + 2", "returned an invalid final rate"),
        ("sigmoid_rate", "= final.R", "= final.R + 0.5", "final rate disagrees with its trace"),
        ("sigmoid_rate", "= final.R", "= final.R; staged[0] = 2", "non-finite or unbounded rate"),
        ("threshold_linear_rate", "= final.R", "= -final.R", "returned an invalid final rate"),
        (
            "threshold_linear_rate",
            "= final.R",
            "= final.R + 1",
            "final rate disagrees with its trace",
        ),
        (
            "threshold_linear_rate",
            "= final.R",
            "= final.R; staged[0] = -1",
            "non-finite or negative rate",
        ),
    ],
)
def test_a_library_of_other_sources_that_answers_wrongly_is_refused(
    bare: RateUnitHost, tmp_path: Path, unit: str, written: str, instead: str, reason: str
) -> None:
    """The result of a kernel is checked before the neuron takes it.

    Parameters
    ----------
    bare : RateUnitHost
        A host without any accelerator.
    tmp_path : Path
        Folder of the test for the compiler.
    unit : str
        The unit.
    written : str
        A passage of the source of the kernel.
    instead : str
        What the library was built from instead.
    reason : str
        Part of the refusal.
    """
    with bare.go_library(unit, tmp_path, {written: instead}):
        answer = bare.report("go", units=[unit])["units"][unit]["runs"]["go"]
    assert answer.startswith(f"FloatingPointError: {UNITS[unit].title} ")
    assert reason in answer


@pytest.mark.parametrize(
    ("unit", "written", "instead", "reason"),
    [
        ("escape_rate", "events=events,", "events=events[2:end],", "malformed trace arrays"),
        ("escape_rate", "(trace=trace, events", '(trace="none", events', "non-numeric state"),
        ("sigmoid_rate", "(trace=trace,", "(trace=trace[2:end],", "malformed rate trace"),
        ("sigmoid_rate", "(trace=trace,", '(trace="none",', "non-numeric state"),
        ("threshold_linear_rate", "(trace=trace,", "(trace=trace[2:end],", "malformed rate trace"),
        ("threshold_linear_rate", "(trace=trace,", '(trace="none",', "non-numeric state"),
    ],
)
def test_a_julia_module_of_other_sources_that_answers_wrongly_is_refused(
    with_bridge: RateUnitHost, unit: str, written: str, instead: str, reason: str
) -> None:
    """A trace of another length and one that holds no numbers do not reach the neuron.

    Parameters
    ----------
    with_bridge : RateUnitHost
        A host with the Julia bridge alone.
    unit : str
        The unit.
    written : str
        A passage of the Julia source.
    instead : str
        What the module says instead.
    reason : str
        Part of the refusal.
    """
    require_julia()
    with with_bridge.julia_source(unit, {written: instead}):
        answer = with_bridge.report("julia", units=[unit])["units"][unit]["runs"]["julia"]
    assert answer.startswith(f"FloatingPointError: {UNITS[unit].title} ")
    assert reason in answer


@pytest.mark.parametrize("module", (sigmoid_rate, threshold_linear_rate))
def test_rate_backend_inventory_rejects_unknown_names(module: ModuleType) -> None:
    """Rate dispatch accepts Python and rejects undeclared backend names."""
    assert module.backend_available("python") is True
    assert module.backend_available("unknown") is False


@pytest.mark.parametrize("module", (sigmoid_rate, threshold_linear_rate))
def test_a_result_that_holds_no_numbers_is_refused(module: ModuleType) -> None:
    """A trace and a final rate that are no numbers do not become a result."""
    with pytest.raises(FloatingPointError, match="non-numeric"):
        module.normalise_result([object()], object(), n_steps=1, initial_rate=0.0)


@pytest.mark.parametrize("module", (sigmoid_rate, threshold_linear_rate))
@pytest.mark.parametrize(
    ("trace", "final", "reason"),
    [
        ([0.0, 0.0], 0.0, "malformed rate trace"),
        ([-1.0], 0.0, "non-finite or"),
        ([0.0], -1.0, "invalid final rate"),
        ([0.0], 1.0, "disagrees with its trace"),
    ],
)
def test_a_result_that_contradicts_itself_is_refused(
    module: ModuleType, trace: list[float], final: float, reason: str
) -> None:
    """The trace has the length of the batch, its rates are possible, and its end is the final rate.

    Parameters
    ----------
    module : ModuleType
        Dispatcher of a rate unit.
    trace : list[float]
        Rates after each step.
    final : float
        Rate that the kernel reports at the end.
    reason : str
        Part of the refusal.
    """
    with pytest.raises(FloatingPointError, match=reason):
        module.normalise_result(trace, final, n_steps=1, initial_rate=0.0)
