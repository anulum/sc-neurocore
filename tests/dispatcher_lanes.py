# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — hosts and batches of the dispatchers that open their kernels themselves
"""Ask a dispatcher that opens its own kernels for a batch on a host whose lanes a test chooses.

Such a dispatcher finds its libraries and its Julia source beside its own file. Here that file is a
real one in an installation of :mod:`tests.bare_host`, so an absent, a damaged or a rebuilt library
is really there.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore import accel
from sc_neurocore.accel.backend_selection import TABLE_RESOURCE, UNRECORDED, current_cpu
from sc_neurocore.accel.mojo.native_library import refusal_for_host
from sc_neurocore.accel.native_kernel import open_native_kernel
from tests.bare_host import BareHost, bare_host
from tests.model_lane_reports import other_source, without_library_afterwards

#: A passage of a kernel's source, and what stands there instead.
Passage = tuple[str, str]


@dataclass(frozen=True)
class KernelFunction:
    """A function of a dispatcher for each lane, and what a test calls it with.

    An array in the arguments is a list of its type and its elements.

    Attributes
    ----------
    name : str
        Name of the function, with ``{}`` for the lane.
    arguments : Sequence[object]
        Arguments that run the batch of the model.
    refused : Sequence[Sequence[object]]
        Arguments that the Go and Mojo lanes refuse.
    refusal : str
        What they say then, with ``{}`` for the lane.
    rust_arguments : Sequence[object] | None, default=None
        Arguments that run the batch on the Rust lane, when it takes others.
    """

    name: str
    arguments: Sequence[object]
    refused: Sequence[Sequence[object]]
    refusal: str
    rust_arguments: Sequence[object] | None = None


@dataclass(frozen=True)
class DispatcherBatch:
    """One model, one batch of it and the passages of its kernels that a test changes.

    Attributes
    ----------
    unit : str
        Module and class of the model below ``sc_neurocore.neurons.models``.
    title : str
        What the refusals of the dispatcher call the model.
    settings : Mapping[str, object]
        Arguments of its constructor.
    inputs : Sequence[object]
        Arguments of ``simulate`` before the backend.
    state : tuple[str, ...]
        Attributes of the model that a batch moves on.
    functions : tuple[KernelFunction, ...]
        The functions of the dispatcher that run a kernel.
    order : tuple[str, ...]
        The lanes in the order in which the automatic choice tries them.
    measured_as : str, default=""
        Name of the kernel in the table of measured orders, when the model takes the order from it.
        The hosts have a table with the ``order`` for the processor of this test run.
    marks : Mapping[str, Passage], default=field(default_factory=dict)
        For ``go`` and ``julia`` a change of the kernel after which it runs the batch with another
        valid result.
    unbounded : tuple[Mapping[str, object], Sequence[object]] | None, default=None
        Settings and arguments of ``simulate`` whose batch leaves the finite numbers. A model that
        tries the Rust lane last has them: the engine and Python give equal results and refuse in
        other words.
    """

    unit: str
    title: str
    settings: Mapping[str, object]
    inputs: Sequence[object]
    state: tuple[str, ...]
    functions: tuple[KernelFunction, ...]
    order: tuple[str, ...]
    measured_as: str = ""
    marks: Mapping[str, Passage] = field(default_factory=dict)
    unbounded: tuple[Mapping[str, object], Sequence[object]] | None = None


#: Folder of each kernel below ``sc_neurocore/accel``, with ``{}`` for the model.
_FOLDERS = {"go": "go/neurons/{}", "mojo": "mojo/kernels", "julia": "julia/neurons"}

#: State and settings of the conductance-based model.
_COBA_LIF = (
    -60.0,
    0.0,
    0.0,
    0.0,
    200.0,
    10.0,
    -60.0,
    0.0,
    -80.0,
    5.0,
    10.0,
    -50.0,
    -60.0,
    5.0,
    0.1,
)
#: State and settings of the differential-pair integrator, and those with a wrong timestep.
_DPI = (
    *(0.01, 0.01, 0.0),
    *(1.0, 0.01, 0.1, 1.0, 1.0, 0.1, 1.0, 5.0, 0.01, 0.7, 10.0, 20.0, 100.0, 2.0, 0.1),
)
_DPI_WITHOUT_TIME = (*_DPI[:-1], 0.0)
#: State and settings of the Lapicque model, those with a wrong timestep, and the circuit.
_LAPICQUE = (0.0, 0.0, 0.0, 1.0, 20.0, 1.0, 1.0)
_LAPICQUE_WITHOUT_TIME = (*_LAPICQUE[:-1], 0.0)
_CIRCUIT = (1.1, 10.0, 1.0, False, False)
#: State and settings of the perfect integrator, and its profile.
_PERFECT = (0.0, 1.0, 1.0, 0.0, 0.1, False)

#: The models by the name of their dispatcher below ``sc_neurocore.accel``.
BATCHES = {
    "poisson": DispatcherBatch(
        unit="poisson.PoissonNeuron",
        title="Poisson",
        settings={"rate_hz": 250.0, "dt_ms": 1.0, "seed": 0xACE1},
        inputs=(8,),
        state=("rng_state",),
        functions=(
            KernelFunction(
                name="simulate_{}",
                arguments=(250.0, 1.0, 0xACE1, 8, -1.0),
                refused=(
                    (250.0, 1.0, 0xACE1, -1, -1.0),
                    (250.0, 0.0, 0xACE1, 8, -1.0),
                    (250.0, 1.0, 0, 8, -1.0),
                    (250.0, 1.0, 0x1_0000, 8, -1.0),
                    (250.0, 1.0, 0x1_ACE1, 8, -1.0),
                ),
                refusal="{} Poisson kernel rejected the contract.",
            ),
        ),
        order=("rust", "mojo", "go", "julia"),
        marks={
            "go": ("float64(rateOverride),", "0.0,"),
            "julia": ("UInt8(step!(state, rate_override))", "UInt8(step!(state, 0.0))"),
        },
    ),
    "mcculloch_pitts": DispatcherBatch(
        unit="mcculloch_pitts.McCullochPittsNeuron",
        title="McCulloch-Pitts",
        settings={"theta": 2},
        inputs=([0, 1, 2, 3, 2_147_483_647], [False, False, False, True, False]),
        state=(),
        functions=(
            KernelFunction(
                name="evaluate_{}",
                arguments=(2, ["int64", [0, 1, 2, 3, 2_147_483_647]], ["uint8", [0, 0, 0, 1, 0]]),
                refused=(
                    (0, ["int64", [1]], ["uint8", [0]]),
                    (2**64 + 1, ["int64", [1]], ["uint8", [0]]),
                    (1, ["int64", [1, -1]], ["uint8", [0, 0]]),
                    (1, ["int64", [1, 1]], ["uint8", [0, 2]]),
                    (1, ["int64", [1, 1]], ["uint8", [0]]),
                    (1, ["int64", [[1, 1]]], ["uint8", [[0, 0]]]),
                ),
                refusal="{} McCulloch-Pitts kernel rejected the contract.",
            ),
        ),
        order=("mojo", "go", "rust", "julia"),
        measured_as="mcculloch_pitts_absolute_inhibition_batch",
        marks={
            "go": ("copy(flags, foreignFlags)", "_ = foreignFlags"),
            "julia": ("flags[index] = flag == 1", "flags[index] = false"),
        },
    ),
    "iqif": DispatcherBatch(
        unit="iqif.IntegerQIFNeuron",
        title="IQIF",
        settings={},
        inputs=(6, 40),
        state=("v",),
        functions=(
            KernelFunction(
                name="simulate_{}",
                arguments=(128, 128, 200, 128, 1, 1, 255, 0, 6, 40),
                refused=(
                    (300, 128, 200, 128, 1, 1, 255, 0, 6, 40),
                    (128, 128, 200, 128, -1, 1, 255, 0, 6, 40),
                    (128, 128, 200, 128, 1, 1, 255, 0, -1, 40),
                    (2**64 + 128, 128, 200, 128, 1, 1, 255, 0, 6, 40),
                    (128, 128, 200, 128, 1, 1, 255, 0, 6, 2**64 + 40),
                    (128, 128, 200, 128, 1, 1, 255, 0, 6, 40 - 2**64),
                ),
                refusal="{} IQIF kernel rejected the contract.",
            ),
        ),
        order=("mojo", "go", "rust", "julia"),
        measured_as="iqif_integer_q03_batch",
        marks={
            "go": ("n, int64(current))", "n, int64(current)-1)"),
            "julia": ("step!(state, current)\n", "step!(state, current - 1)\n"),
        },
    ),
    "quadratic_if": DispatcherBatch(
        unit="quadratic_if.QuadraticIFNeuron",
        title="Quadratic IF",
        settings={},
        inputs=(6, 40.0),
        state=("v",),
        functions=(
            KernelFunction(
                name="simulate_{}",
                arguments=(-1.0, -1.0, 1.0, 0.01, 6, 40.0),
                refused=(
                    (-1.0, -1.0, 1.0, 0.01, -1, 40.0),
                    (-1.0, -1.0, 1.0, 0.01, 6, math.nan),
                    (2.0, -1.0, 1.0, 0.01, 6, 40.0),
                ),
                refusal="{} Quadratic IF kernel rejected the simulation contract.",
                rust_arguments=(6, 40.0),
            ),
            KernelFunction(
                name="simulate_{}_complete",
                arguments=(-1.0, -1.0, 1.0, 0.01, False, 6, 40.0),
                refused=(
                    (-1.0, -1.0, 1.0, 0.0, False, 6, 40.0),
                    (-1.0, -1.0, 1.0, 0.01, False, 6, math.inf),
                    (2.0, -1.0, 1.0, 0.01, False, 6, 40.0),
                ),
                refusal="{} Quadratic IF kernel rejected its packet.",
            ),
        ),
        order=("go", "julia", "mojo", "rust"),
        marks={
            "go": ("state, n, float64(current)", "state, n, float64(current)/2"),
            "julia": ("UInt8(step!(s, I_ext))", "UInt8(step!(s, I_ext / 2))"),
        },
        unbounded=({}, (1, -1.0e308)),
    ),
    "theta": DispatcherBatch(
        unit="theta.ThetaNeuron",
        title="Theta",
        settings={},
        inputs=(30, 40.0),
        state=("theta",),
        functions=(
            KernelFunction(
                name="simulate_{}",
                arguments=(0.0, 0.01, 30, 40.0),
                refused=(
                    (0.0, 0.01, -1, 40.0),
                    (0.0, 0.01, 30, math.nan),
                    (0.0, 1.0, 30, 40.0),
                ),
                refusal="{} Theta kernel rejected the simulation contract.",
                rust_arguments=(30, 40.0),
            ),
            KernelFunction(
                name="simulate_{}_complete",
                arguments=(0.0, 0.01, 30, 40.0),
                refused=((0.0, 0.0, 30, 40.0), (0.0, 0.01, 30, math.inf), (0.0, 1.0, 30, 40.0)),
                refusal="{} Theta kernel rejected its packet.",
            ),
        ),
        order=("go", "julia", "mojo", "rust"),
        marks={
            "go": ("state, n, float64(current)", "state, n, float64(current)/2"),
            "julia": ("UInt8(step!(s, I_ext))", "UInt8(step!(s, I_ext / 2))"),
        },
        unbounded=({}, (1, -1.0e308)),
    ),
    "coba_lif": DispatcherBatch(
        unit="coba_lif.COBALIFNeuron",
        title="COBA LIF",
        settings={},
        inputs=(6, 650.0, 0.15, 0.07),
        state=("v", "g_e", "g_i", "refractory_time"),
        functions=(
            KernelFunction(
                name="simulate_{}",
                arguments=(*_COBA_LIF, 6, 650.0, 0.15, 0.07),
                refused=(
                    (*_COBA_LIF, -1, 650.0, 0.15, 0.07),
                    (*_COBA_LIF, 6, math.nan, 0.15, 0.07),
                    (*_COBA_LIF, 6, 650.0, -0.15, 0.07),
                    (-300.0, *_COBA_LIF[1:], 6, 650.0, 0.15, 0.07),
                ),
                refusal="{} COBA LIF kernel rejected the contract.",
            ),
        ),
        order=("julia", "rust", "mojo", "go"),
        marks={
            "go": ("input := float64(current)", "input := float64(current) / 2"),
            "julia": ("step!(state, current; delta_ge", "step!(state, current / 2; delta_ge"),
        },
    ),
    "dpi_neuron": DispatcherBatch(
        unit="dpi_neuron.DPINeuron",
        title="DPI",
        settings={},
        inputs=(30, 50.0),
        state=("i_mem", "i_ahp", "refractory_time"),
        functions=(
            KernelFunction(
                name="simulate_{}",
                arguments=(*_DPI, 30, 50.0),
                refused=(
                    (*_DPI, -1, 50.0),
                    (*_DPI, 30, math.nan),
                    (*_DPI, 30, -1.0),
                    (*_DPI_WITHOUT_TIME, 30, 50.0),
                ),
                refusal="{} DPI kernel rejected the simulation contract.",
                rust_arguments=(30, 50.0),
            ),
            KernelFunction(
                name="simulate_{}_complete",
                arguments=(*_DPI, 30, 50.0),
                refused=(
                    (*_DPI, 30, math.inf),
                    (*_DPI, 30, -1.0),
                    (*_DPI_WITHOUT_TIME, 30, 50.0),
                ),
                refusal="{} DPI complete kernel rejected its packet.",
            ),
        ),
        order=("go", "julia", "mojo", "rust"),
        marks={
            "go": ("input := float64(current)", "input := float64(current) / 2"),
            "julia": ("UInt8(step!(state, current))", "UInt8(step!(state, current / 2))"),
        },
        unbounded=({"tau": sys.float_info.min}, (1, sys.float_info.max)),
    ),
    "lapicque": DispatcherBatch(
        unit="lapicque.LapicqueNeuron",
        title="Lapicque",
        settings={},
        inputs=(20, 2.2),
        state=("v", "excited"),
        functions=(
            KernelFunction(
                name="simulate_{}",
                arguments=(*_LAPICQUE, 20, 2.2),
                refused=(
                    (*_LAPICQUE, -1, 2.2),
                    (*_LAPICQUE, 20, math.nan),
                    (*_LAPICQUE_WITHOUT_TIME, 20, 2.2),
                ),
                refusal="{} Lapicque kernel rejected the simulation contract.",
                rust_arguments=(20, 2.2),
            ),
            KernelFunction(
                name="simulate_{}_complete",
                arguments=(*_LAPICQUE, *_CIRCUIT, 20, 2.2),
                refused=(
                    (*_LAPICQUE, *_CIRCUIT, 20, math.inf),
                    (*_LAPICQUE_WITHOUT_TIME, *_CIRCUIT, 20, 2.2),
                ),
                refusal="{} Lapicque kernel rejected the simulation contract.",
            ),
        ),
        order=("mojo", "julia", "go", "rust"),
        marks={
            "go": ("state, n, float64(drive)", "state, n, float64(drive)/2"),
            "julia": ("UInt8(step!(state, drive))", "UInt8(step!(state, drive / 2))"),
        },
        unbounded=({"v_threshold": 1.0e308, "resistance": 1.0e308}, (1, 1.0e308)),
    ),
    "perfect_integrator": DispatcherBatch(
        unit="perfect_integrator.PerfectIntegratorNeuron",
        title="PerfectIntegrator",
        settings={},
        inputs=(6, 2.2),
        state=("v",),
        functions=(
            KernelFunction(
                name="simulate_{}_complete",
                arguments=(*_PERFECT, 6, 2.2),
                refused=(
                    (*_PERFECT, 6, math.nan),
                    (0.0, 0.0, *_PERFECT[2:], 6, 2.2),
                    (*_PERFECT[:4], 0.0, False, 6, 2.2),
                ),
                refusal="{} PerfectIntegrator kernel rejected its packet.",
            ),
        ),
        order=("mojo", "julia", "go", "rust"),
        marks={
            "go": ("state, n, float64(current)", "state, n, float64(current)/2"),
            "julia": ("UInt8(step!(s, I_ext))", "UInt8(step!(s, I_ext / 2))"),
        },
        unbounded=({"v_threshold": 1.0e308, "c_m": 1.0e-308}, (1, 1.0e308)),
    ),
}

#: Run the calls named, then a fresh model on every lane named. A result is a list of numbers for
#: each of its parts, an error its type and text.
_REPORT = """
import importlib, json, sys
import numpy as np


def given(argument):
    if isinstance(argument, list):
        return np.array(argument[1], dtype=argument[0])
    return argument


def answer(call):
    try:
        result = call()
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    parts = result if isinstance(result, tuple) else (result,)
    return [np.ravel(np.asarray(part, dtype=np.float64)).tolist() for part in parts]


name, request = sys.argv[1], json.loads(sys.argv[2])
dispatcher = importlib.import_module("sc_neurocore.accel." + name)
module, unit = request["unit"].split(".")
model = getattr(importlib.import_module("sc_neurocore.neurons.models." + module), unit)
calls = {}
for function, arguments in request["calls"]:
    call = answer(lambda: getattr(dispatcher, function)(*map(given, arguments)))
    calls.setdefault(function, []).append(call)
loaded = {
    lane: getattr(dispatcher, f"ensure_{lane}_loaded")()
    for lane in request["lanes"]
    if lane in ("julia", "go", "mojo")
}
runs, states = {}, {}
for lane in ("fresh", *request["lanes"]):
    neuron = model(**request["settings"])
    if lane != "fresh":
        runs[lane] = answer(lambda: neuron.simulate(*request["inputs"], backend=lane))
    states[lane] = [getattr(neuron, state) for state in request["state"]]
answers = {"calls": calls, "loaded": loaded, "runs": runs, "states": states}
print(json.dumps({**answers, "julia_started": "juliacall" in sys.modules}))
"""


def dispatcher_report(
    host: BareHost,
    *lanes: str,
    calls: Sequence[tuple[str, Sequence[object]]] = (),
    settings: Mapping[str, object] | None = None,
    inputs: Sequence[object] | None = None,
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Call the kernels of the host's dispatcher, then run a fresh model on every lane named.

    Parameters
    ----------
    host : BareHost
        A host of :class:`DispatcherHosts`.
    *lanes : str
        Backends, each of ``auto``, ``python``, ``rust``, ``julia``, ``go`` and ``mojo``.
    calls : Sequence[tuple[str, Sequence[object]]], default=()
        Functions of the dispatcher and their arguments. They are the first use of its kernels.
    settings : Mapping[str, object] | None, default=None
        Arguments of the constructor, when they are not those of the batch.
    inputs : Sequence[object] | None, default=None
        Arguments of ``simulate``, when they are not those of the batch.
    environment : Mapping[str, str] | None, default=None
        Variables set for the child only.

    Returns
    -------
    dict[str, Any]
        What the ``calls`` answered, as a list for each function, which lanes the dispatcher
        ``loaded``, what the ``runs`` of the model answered, the ``states`` of the models
        afterwards, with that of a ``fresh`` one, and whether ``julia_started``. An answer is a list
        of numbers for each part of the result, or the type and the text of an error.
    """
    batch = BATCHES[host.kernel]
    request = {
        "unit": batch.unit,
        "settings": dict(batch.settings if settings is None else settings),
        "inputs": batch.inputs if inputs is None else inputs,
        "state": batch.state,
        "calls": calls,
        "lanes": lanes,
    }
    return host.run(_REPORT, host.kernel, json.dumps(request), environment=environment)


def kernel_calls(model: str, *lanes: str) -> list[tuple[str, Sequence[object]]]:
    """Return the calls that run the batch of a model on the kernels of the lanes.

    Parameters
    ----------
    model : str
        One of :data:`BATCHES`.
    *lanes : str
        Lanes that have a kernel.

    Returns
    -------
    list[tuple[str, Sequence[object]]]
        Every function of the first lane, then those of the next.
    """
    calls = []
    for lane in lanes:
        for function in BATCHES[model].functions:
            arguments = function.arguments
            if lane == "rust" and function.rust_arguments is not None:
                arguments = function.rust_arguments
            calls.append((function.name.format(lane), arguments))
    return calls


def absence_reason(host: BareHost, report: Mapping[str, Any], lane: str) -> str:
    """Return why a lane is absent, as every function of the lane says it.

    Parameters
    ----------
    host : BareHost
        The host that gave the report.
    report : Mapping[str, Any]
        A report with the :func:`kernel_calls` of the lane.
    lane : str
        ``"go"``, ``"mojo"`` or ``"julia"``.

    Returns
    -------
    str
        The refusal without its first sentence, which says that the lane is unavailable.
    """
    batch = BATCHES[host.kernel]
    kernel = "module" if lane == "julia" else "library"
    start = f"RuntimeError: {lane.title()} {batch.title} {kernel} is unavailable. "
    answers = [
        str(answer)
        for function in batch.functions
        for answer in report["calls"][function.name.format(lane)]
    ]
    assert all(answer.startswith(start) for answer in answers), answers
    (reason,) = {answer.removeprefix(start) for answer in answers}
    return reason


def library_function(
    model: str, lane: str, symbol: str, argtypes: Sequence[Any]
) -> Callable[..., int]:
    """Return a C function of the library that is built beside the package under test.

    Parameters
    ----------
    model : str
        One of :data:`BATCHES`.
    lane : str
        ``"go"`` or ``"mojo"``.
    symbol : str
        Name of the function.
    argtypes : Sequence[Any]
        Its ``ctypes`` parameter types.

    Returns
    -------
    Callable[..., int]
        The function.
    """
    library = Path(accel.__file__).parent / _FOLDERS[lane].format(model) / f"lib{model}.so"
    return open_native_kernel(library, symbol, argtypes, build=f"{lane} build").require()


def _write_order(host: BareHost, kernel: str, order: Sequence[str]) -> None:
    """Give a host a table that orders the lanes of a kernel for the processor of this run."""
    table = host.source / "sc_neurocore/accel" / TABLE_RESOURCE
    table.unlink()
    entry = {
        "kernel": kernel,
        "cpu_model": current_cpu(),
        "isa_level": UNRECORDED,
        "order": list(order),
    }
    table.write_text(json.dumps({"entries": [entry]}), encoding="utf-8")


class DispatcherHosts:
    """The hosts of a test module. Each of them is laid out once and each library is built once.

    Parameters
    ----------
    new_folder : Callable[[], Path]
        Returns an empty directory.
    """

    def __init__(self, new_folder: Callable[[], Path]) -> None:
        self._new_folder = new_folder
        self._hosts: dict[tuple[str, ...], BareHost] = {}
        self._libraries: dict[tuple[str, str, Passage | None], Path] = {}

    def host(self, model: str, *having: str) -> BareHost:
        """Return a host without compiled libraries of a model.

        Parameters
        ----------
        model : str
            One of :data:`BATCHES`.
        *having : str
            Which of ``rust`` and ``julia`` the host has: the engine and ``juliacall``. The host
            with ``compiler`` is the one on which the libraries are built.

        Returns
        -------
        BareHost
            The host.
        """
        key = (model, *sorted(having))
        if key not in self._hosts:
            packages = {"rust": "sc-neurocore-engine", "julia": "juliacall"}
            host = bare_host(
                self._new_folder(),
                model,
                folders={lane: folder.format(model) for lane, folder in _FOLDERS.items()},
                withheld=[package for lane, package in packages.items() if lane not in having],
            )
            batch = BATCHES[model]
            if batch.measured_as:
                _write_order(host, batch.measured_as, batch.order)
            self._hosts[key] = host
        return self._hosts[key]

    @contextmanager
    def library(
        self,
        host: BareHost,
        lane: str,
        change: Passage | None = None,
        *,
        in_place_of: str | None = None,
    ) -> Iterator[None]:
        """Give a host the library of a lane for the time of the block.

        The test is skipped without the compiler, and for a Mojo lane on a processor that does not
        run Mojo libraries.

        Parameters
        ----------
        host : BareHost
            One of these hosts.
        lane : str
            ``"go"`` or ``"mojo"``, in whose language the kernel is written.
        change : Passage | None, default=None
            A passage of the source and what stands there instead when the library is built.
        in_place_of : str | None, default=None
            The lane that gets the library, when it is the other one. Both take the same arguments.

        Yields
        ------
        None
            Nothing; the library is gone afterwards.
        """
        target = in_place_of or lane
        if target == "mojo" and refusal_for_host() is not None:
            pytest.skip("this processor does not run Mojo libraries")
        built = self._built(host.kernel, lane, change)
        with without_library_afterwards(host, target) as place:
            shutil.copy2(built, place)
            yield

    def _built(self, model: str, lane: str, change: Passage | None) -> Path:
        """Return a library that the command of the refusal has built."""
        key = (model, lane, change)
        if key not in self._libraries:
            # Not the host of the test, which may have a library in this place already.
            host = self.host(model, "compiler")
            report = dispatcher_report(host, calls=kernel_calls(model, lane))
            source = other_source(host, lane, *change) if change else nullcontext()
            with without_library_afterwards(host, lane) as library, source:
                host.build(lane, absence_reason(host, report, lane))
                self._libraries[key] = Path(shutil.copy2(library, self._new_folder()))
        return self._libraries[key]


__all__ = [
    "BATCHES",
    "DispatcherBatch",
    "DispatcherHosts",
    "KernelFunction",
    "Passage",
    "absence_reason",
    "dispatcher_report",
    "kernel_calls",
    "library_function",
]
