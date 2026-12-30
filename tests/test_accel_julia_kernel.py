# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the start of an optional Julia kernel

"""A host without a working Julia has no Julia lane, and importing a wrapper starts nothing.

The refusals that a module of Julia marks as its own arrive as errors of Python, its range errors as well, and no others.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.accel.julia.kernel import JuliaKernel, find_julia_module
from tests.julia_requirement import require_julia, require_julia_package
from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter

_SOURCE = "accel/julia/adc_to_spike/adc_to_spike.jl"

_REFUSAL = """
import json, sys
import sc_neurocore.accel.julia.adc_to_spike as wrapper

started = "juliacall" in sys.modules
try:
    wrapper.adc_to_spike_windows([1] * 8, 16, 8, 8, 8, 1, 256)
except ImportError as refusal:
    print(json.dumps({"started": started, "refusal": str(refusal)}))
"""


_MODULE = """
module CountdownAccel

struct RefusedArgument <: Exception
    message::String
end
struct LeftRange <: Exception
    message::String
end
Base.showerror(io::IO, error::Union{RefusedArgument,LeftRange}) = print(io, error.message)
is_configuration_error(error)::Bool = error isa RefusedArgument
is_candidate_error(error)::Bool = error isa LeftRange

function count_down!(trace::AbstractVector, start::Real)
    start >= 0 || throw(RefusedArgument("start must not be negative"))
    start >= length(trace) - 1 || throw(LeftRange("the count left its range"))
    for step in eachindex(trace)
        trace[step] = start - (step - 1)
    end
    return trace[end]
end

logarithm(value::Real) = log(value)
factorial_of(value::Int) = factorial(value)

end
"""


@pytest.fixture(scope="module")
def countdown(tmp_path_factory: pytest.TempPathFactory) -> JuliaKernel:
    """Return the kernel of a module that marks two of its refusals."""
    require_julia()
    source = tmp_path_factory.mktemp("julia") / "countdown.jl"
    source.write_text(_MODULE, encoding="utf-8")
    return JuliaKernel(source, "CountdownAccel")


def test_a_missing_source_is_named(tmp_path: Path) -> None:
    """The source is looked for before Julia is started."""
    kernel = JuliaKernel(tmp_path / "kernel.jl", "Kernel")
    with pytest.raises(FileNotFoundError, match=f"^kernel.jl is missing at {tmp_path}$"):
        kernel.require()


def test_a_module_is_looked_for_once(countdown: JuliaKernel, tmp_path: Path) -> None:
    """The answer stays, whether there is a module or none."""
    source = tmp_path / "countdown.jl"
    assert find_julia_module(str(source), "CountdownAccel") is None
    source.write_text(_MODULE, encoding="utf-8")
    assert find_julia_module(str(source), "CountdownAccel") is None
    found = find_julia_module(str(countdown.source), "CountdownAccel")
    assert found is find_julia_module(str(countdown.source), "CountdownAccel")
    assert bool(found.is_candidate_error(1)) is False


def test_a_host_without_juliacall_names_the_extra(tmp_path: Path) -> None:
    """The package that starts Julia is not installed."""
    answer = run_in_installation(
        linked_installation(tmp_path / "installed", real_files=["accel/julia/kernel.py"]),
        _REFUSAL,
        interpreter=reduced_interpreter(tmp_path / "environment", withheld=["juliacall"]),
    )
    assert answer == {
        "started": False,
        "refusal": "The Julia backend needs juliacall with a started Julia; install the `julia` extra",
    }


_TWO_CALLS = """
import json
from pathlib import Path
from sc_neurocore.accel import wilson_cowan
from sc_neurocore.accel.julia.adc_to_spike import adc_to_spike_windows
from sc_neurocore.accel.julia.mixed_dense import mixed_dense_forward_batch

refusals = []
for call in (
    lambda: adc_to_spike_windows([1] * 8, 16, 8, 8, 8, 1, 256),
    lambda: mixed_dense_forward_batch([256], [512], 1, 1),
):
    try:
        call()
    except ImportError as refusal:
        refusals.append(str(refusal))
print(json.dumps({
    "refusals": refusals,
    "rate model": wilson_cowan.backend_available("julia"),
    "starts": Path("starts").read_text().count("started"),
}))
"""


def test_a_failed_start_is_not_tried_again(tmp_path: Path) -> None:
    """The executable is there and ends with an error; no other kernel or model runs it once more."""
    require_julia_package()
    julia = tmp_path / "julia"
    julia.write_text("#!/bin/sh\necho started >> starts\nexit 1\n", encoding="utf-8")
    julia.chmod(0o755)
    answer = run_in_installation(
        linked_installation(tmp_path / "installed", real_files=["accel/julia/kernel.py"]),
        _TWO_CALLS,
        environment={
            "PYTHON_JULIACALL_INIT": "yes",
            "PYTHON_JULIACALL_EXE": str(julia),
            "PYTHON_JULIACALL_PROJECT": str(tmp_path),
        },
    )
    assert answer == {
        "refusals": ["Julia did not start. Check the PYTHON_JULIACALL settings"] * 2,
        "rate model": False,
        "starts": 1,
    }


@pytest.mark.parametrize(
    "text",
    ["module UnfinishedAccel\n", "module AnotherAccel\nend\n"],
    ids=["a part of a module", "a module with another name"],
)
def test_a_source_that_julia_does_not_take_leaves_the_lane_unavailable(
    tmp_path: Path, text: str
) -> None:
    """Such a kernel is written for another Julia; the error of the bridge stays the cause."""
    require_julia()
    source = tmp_path / "unfinished.jl"
    source.write_text(text, encoding="utf-8")
    kernel = JuliaKernel(source, "UnfinishedAccel")
    with pytest.raises(ImportError, match="^unfinished.jl does not load in this Julia$") as refusal:
        kernel.require()
    assert type(refusal.value.__cause__).__name__ in {"JuliaError", "AttributeError"}
    assert find_julia_module(str(source), "UnfinishedAccel") is None


def test_a_julia_that_does_not_start_leaves_the_lane_unavailable(tmp_path: Path) -> None:
    """The executable that the settings name is not there."""
    require_julia_package()
    answer = run_in_installation(
        linked_installation(tmp_path / "installed", real_files=["accel/julia/kernel.py"]),
        _REFUSAL,
        environment={
            "PYTHON_JULIACALL_INIT": "yes",
            "PYTHON_JULIACALL_EXE": str(tmp_path / "absent-julia"),
            "PYTHON_JULIACALL_PROJECT": str(tmp_path),
        },
    )
    assert answer == {
        "started": False,
        "refusal": "Julia did not start. Check the PYTHON_JULIACALL settings",
    }


def test_the_answer_of_the_function_is_returned(countdown: JuliaKernel) -> None:
    """The function writes the array of the caller and its value comes back."""
    trace = np.zeros(4)
    assert countdown.run("count_down_b", trace, 5) == 2.0
    assert trace.tolist() == [5.0, 4.0, 3.0, 2.0]


@pytest.mark.parametrize(
    ("start", "expected", "reason"),
    [
        (-1, ValueError, "start must not be negative"),
        (2, FloatingPointError, "the count left its range"),
    ],
    ids=["a refused argument", "a state out of its range"],
)
def test_a_marked_refusal_becomes_an_error_of_python(
    countdown: JuliaKernel, start: int, expected: type[Exception], reason: str
) -> None:
    """The module says which of the two it was, and its reason is kept."""
    with pytest.raises(expected, match=reason):
        countdown.run("count_down_b", np.zeros(4), start)


@pytest.mark.parametrize(
    ("function", "argument"),
    [("logarithm", -1.0), ("factorial_of", 100)],
    ids=["DomainError", "OverflowError"],
)
def test_a_range_error_of_julia_becomes_an_error_of_python(
    countdown: JuliaKernel, function: str, argument: float
) -> None:
    """Every way to call the module raises what the other lanes raise, without the stack of Julia."""
    found = find_julia_module(str(countdown.source), "CountdownAccel")
    for call in (
        getattr(countdown.require(), function),
        getattr(found, function),
        lambda value: countdown.run(function, value),
    ):
        with pytest.raises(FloatingPointError, match="^Julia refused the state: ") as refusal:
            call(argument)
        assert "Stacktrace" not in str(refusal.value)


def test_an_error_that_the_module_does_not_mark_stays_an_error_of_julia(
    countdown: JuliaKernel,
) -> None:
    """Half a step does not fit into whole numbers; that is no refusal of the module."""
    from juliacall import JuliaError

    with pytest.raises(JuliaError, match="InexactError"):
        countdown.run("count_down_b", np.zeros(4, dtype=np.int64), 4.5)
