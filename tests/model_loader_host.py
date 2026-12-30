# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosts for neuron models that open their own backends

"""Run a neuron model that opens its backends itself on a host whose lanes a test chooses.

Such a model finds its Go and Mojo libraries and its Julia source from the place of its own file. Here that file is a
real one in an installation, so a lane is absent because its library, its source or its distribution is not there.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tests.bare_host import BareHost
from tests.model_lane_reports import other_source
from tests.studio_linked_installation import linked_installation
from tests.studio_reduced_interpreter import reduced_interpreter

#: A passage of a source that a test replaces, and what stands there instead.
Passage = tuple[str, str]


@dataclass(frozen=True)
class LoaderModel:
    """A model with loaders of its own, one batch of it and the passages of its kernels that a test changes.

    Attributes
    ----------
    neuron : str
        Name of the class in the module of the same name as the model.
    settings : Mapping[str, object]
        Arguments of its constructor.
    current : float
        Input current of the batch.
    order : tuple[str, ...]
        The lanes that the automatic choice tries, in this order. After them it takes Python.
    halved : Mapping[str, Passage]
        For ``go`` and ``julia`` a change after which the kernel runs the batch with half of the current.
    faults : Mapping[Passage, str]
        Changes of the Go kernel after which it returns a result that contradicts itself, and what the model says.
    julia_faults : Mapping[Passage, str]
        The same for the Julia source, with the type of the error before what the model says.
    library : str, default=""
        Name of both libraries where it is not that of the model.
    mojo_folder : str, default="mojo/kernels"
        Folder of the Mojo library below ``accel``.
    measured_as : str, default=""
        Name of the kernel in the table of measured orders, when the model takes its order from there.
    """

    neuron: str
    settings: Mapping[str, object]
    current: float
    order: tuple[str, ...]
    halved: Mapping[str, Passage]
    faults: Mapping[Passage, str] = field(default_factory=dict)
    julia_faults: Mapping[Passage, str] = field(default_factory=dict)
    library: str = ""
    mojo_folder: str = "mojo/kernels"
    measured_as: str = ""


_ADEX_COPY = "\tcopy(wOutput, wTrace)\n\tif n > 0"
_EXPIF_COPY = "\tcopy(eventDestination, events)\n"
_HALF_IN_JULIA = ("    v = v0\n", "    v = v0\n    current /= 2\n")
_ONE_STEP_LESS = ("return (trace = trace,", "return (trace = trace[2:end],")

#: The models by the name of their module.
MODELS = {
    "adex": LoaderModel(
        neuron="AdExNeuron",
        settings={"v": -60.0, "w": 3.0},
        current=500.0,
        order=("rust", "julia", "go", "mojo"),
        halved={
            "go": (
                "SimulateComplete(int(n), float64(current))",
                "SimulateComplete(int(n), float64(current)/2)",
            ),
            "julia": (
                "step!(s, I_ext; dt=dt)\n        v_trace[t] = s.v\n        w_trace",
                "step!(s, I_ext / 2; dt=dt)\n        v_trace[t] = s.v\n        w_trace",
            ),
        },
        faults={
            ("vOutput[n] = state.V", "vOutput[n] = state.V + 1"): (
                "AdEx backend final state disagrees with its trace packet."
            ),
            (
                "return C.int64_t(spikes)\n}\n\nfunc main",
                "return C.int64_t(spikes + 1)\n}\n\nfunc main",
            ): ("Go AdEx event count disagrees with its event trace."),
            (_ADEX_COPY, f"\tvOutput[0] /= vOutput[0] - vOutput[0]\n{_ADEX_COPY}"): (
                "AdEx backend returned non-finite trace state."
            ),
            (
                "copy(eventOutput, events)",
                "copy(eventOutput, events)\n\t\teventOutput[0] += 2\n\t\tspikes += 2",
            ): ("AdEx backend returned events outside the binary domain."),
        },
    ),
    "expif": LoaderModel(
        neuron="ExpIFNeuron",
        settings={},
        current=50.0,
        order=("julia", "go", "mojo", "rust"),
        halved={
            "go": (
                "SimulateExpIFComplete(n, float64(current))",
                "SimulateExpIFComplete(n, float64(current)/2)",
            ),
            "julia": (
                "event = step!(state, current)\n        spikes += event\n        voltage",
                "event = step!(state, current / 2)\n        spikes += event\n        voltage",
            ),
        },
        faults={
            ("voltageDestination[n] = state.V", "voltageDestination[n] = state.V + 1"): (
                "ExpIF backend final state disagrees with its trace packet."
            ),
            ("spikes := 0\n\tfor _, event", "spikes := 1\n\tfor _, event"): (
                "Go ExpIF event count disagrees with its event trace."
            ),
            (
                _EXPIF_COPY,
                f"{_EXPIF_COPY}\tvoltageDestination[0] /= voltageDestination[0] - voltageDestination[0]\n",
            ): ("ExpIF backend returned non-finite trace state."),
            (_EXPIF_COPY, f"{_EXPIF_COPY}\tevents[0] += 2\n\teventDestination[0] += 2\n"): (
                "ExpIF backend returned events outside the binary domain."
            ),
        },
    ),
    "chialvo_map": LoaderModel(
        neuron="ChialvoMapNeuron",
        settings={},
        current=0.02,
        order=("rust", "mojo", "julia", "go"),
        halved={
            "go": (
                "SimulateComplete(n, float64(current))",
                "SimulateComplete(n, float64(current)/2)",
            ),
            "julia": ("spikes += step!(state, current)", "spikes += step!(state, current / 2)"),
        },
        library="libchialvo.so",
        mojo_folder="mojo/neurons",
        measured_as="chialvo_map_simulate",
    ),
    "ibarz_tanaka_map": LoaderModel(
        neuron="IbarzTanakaMapNeuron",
        settings={},
        current=0.2,
        order=("rust", "mojo", "julia", "go"),
        halved={
            "go": ("cur := float64(current)", "cur := float64(current) / 2"),
            "julia": _HALF_IN_JULIA,
        },
        faults={
            ("trace[step] = v\n", "trace[step] = math.NaN()\n"): (
                "Ibarz-Tanaka backend returned non-finite state"
            ),
            ("return C.longlong(events)", "return C.longlong(events + 1000)"): (
                "Ibarz-Tanaka backend reported a failed batch"
            ),
        },
        julia_faults={
            _ONE_STEP_LESS: (
                "RuntimeError: Ibarz-Tanaka backend returned trace shape (199,); expected (200,)"
            )
        },
        library="libibarz.so",
        mojo_folder="mojo/neurons",
        measured_as="ibarz_tanaka_map_simulate",
    ),
    "medvedev_map": LoaderModel(
        neuron="MedvedevMapNeuron",
        settings={},
        current=2.0,
        order=("rust", "mojo", "julia", "go"),
        halved={
            "go": ("cur := float64(current)", "cur := float64(current) / 2"),
            "julia": ("    u = u0\n", "    u = u0\n    current /= 2\n"),
        },
        library="libmedvedev.so",
        mojo_folder="mojo/neurons",
        measured_as="medvedev_map_simulate",
    ),
    "mihalas_niebur": LoaderModel(
        neuron="MihalasNieburNeuron",
        settings={},
        current=0.01,
        order=("rust",),
        halved={
            "go": ("drive := float64(current)", "drive := float64(current) / 2"),
            "julia": _HALF_IN_JULIA,
        },
        faults={
            ("trace[index] = v\n", "trace[index] = math.NaN()\n"): (
                "Mihalas-Niebur backend returned a non-finite result"
            ),
            ("return C.longlong(events)", "return C.longlong(events + 1000)"): (
                "Mihalas-Niebur backend returned an invalid event count"
            ),
        },
        julia_faults={
            _ONE_STEP_LESS: (
                "FloatingPointError: Mihalas-Niebur backend returned an invalid trace length"
            )
        },
        library="libmihalasniebur.so",
        mojo_folder="mojo/neurons",
    ),
    "sc_scaled_reset_adaptive_if": LoaderModel(
        neuron="SCScaledResetAdaptiveIFNeuron",
        settings={},
        current=2.0,
        order=("rust",),
        halved={
            "go": ("cur := float64(current)", "cur := float64(current) / 2"),
            "julia": _HALF_IN_JULIA,
        },
        faults={
            ("trace[t] = v\n", "trace[t] = math.NaN()\n"): (
                "retained backend returned a non-finite result"
            ),
            ("return C.longlong(spikes)", "return C.longlong(spikes + 1000)"): (
                "retained backend returned an invalid event count"
            ),
        },
        julia_faults={
            _ONE_STEP_LESS: "FloatingPointError: retained backend returned an invalid trace length"
        },
        mojo_folder="mojo/neurons",
    ),
}

#: Steps of every batch.
STEPS = 200
#: The distribution that carries a lane in the interpreter.
_DISTRIBUTIONS = {"rust": "sc-neurocore-engine", "julia": "juliacall"}

#: Run a fresh neuron on each backend, ``auto`` first, before anything has opened a lane.
_REPORT = """
import importlib, json, sys
name, neuron, settings, steps, current = json.loads(sys.argv[1])
unit_class = getattr(importlib.import_module("sc_neurocore.neurons.models." + name), neuron)
report = {}
for backend in ("auto", "python", "rust", "julia", "go", "mojo"):
    unit = unit_class(**settings)
    before = dict(vars(unit))
    try:
        trace, spikes = unit.simulate(steps, current, backend=backend)
    except (RuntimeError, FloatingPointError) as error:
        report[backend] = {"error": f"{type(error).__name__}: {error}", "unchanged": vars(unit) == before}
    else:
        report[backend] = {"trace": trace.tolist(), "spikes": int(spikes), "state": vars(unit)}
print(json.dumps(report))
"""


def taken(model: str, lanes: Iterable[str]) -> str:
    """Return the backend that the automatic choice of a model takes.

    Parameters
    ----------
    model : str
        One of :data:`MODELS`.
    lanes : Iterable[str]
        The lanes that the host has.

    Returns
    -------
    str
        The first of them in the order of the model, or ``"python"``.
    """
    present = set(lanes)
    return next((lane for lane in MODELS[model].order if lane in present), "python")


def model_host(root: Path, model: str, *, lanes: Sequence[str] = ()) -> BareHost:
    """Lay out a host for a model without the libraries of its Go and Mojo lanes.

    Parameters
    ----------
    root : Path
        An empty directory of the test.
    model : str
        One of :data:`MODELS`.
    lanes : Sequence[str], default=()
        Which of ``"rust"`` and ``"julia"`` the interpreter keeps.

    Returns
    -------
    BareHost
        The host. Its kernel is the name of the model.
    """
    folders = {
        "go": f"go/neurons/{model}",
        "mojo": MODELS[model].mojo_folder,
        "julia": "julia/neurons",
    }
    library = MODELS[model].library or f"lib{model}.so"
    source = linked_installation(
        root / "installed",
        real_files=[f"neurons/models/{model}.py"],
        withheld=[
            f"accel/{folders['go']}/{library}",
            f"accel/{folders['mojo']}/{library}",
            # The build writes a header beside its library: not through a link to the committed one.
            f"accel/{folders['go']}/{Path(library).stem}.h",
            # Makes the folder a real one, so that a test can put a changed source there.
            "accel/julia/neurons/none",
        ],
    )
    absent = [name for lane, name in _DISTRIBUTIONS.items() if lane not in lanes]
    interpreter = reduced_interpreter(root / "environment", withheld=absent)
    return BareHost(model, source, interpreter, folders)


def library_of(host: BareHost, lane: str) -> Path:
    """Return where the library of a lane belongs.

    Parameters
    ----------
    host : BareHost
        A host of :func:`model_host`.
    lane : str
        ``"go"`` or ``"mojo"``.

    Returns
    -------
    Path
        The path, which need not exist.
    """
    return host.folder(lane) / (MODELS[host.kernel].library or f"lib{host.kernel}.so")


def build_go(host: BareHost, *changes: Passage) -> Path:
    """Build the Go library of a host from its source with some passages replaced, or skip without Go.

    Parameters
    ----------
    host : BareHost
        A host of :func:`model_host`.
    *changes : Passage
        Passages of the source and what stands there instead during the build.

    Returns
    -------
    Path
        The library, in its place.
    """
    library = library_of(host, "go")
    command = f"go build -buildvcs=false -buildmode=c-shared -o {library.name} {host.kernel}.go"
    with _changed(host, "go", changes):
        host.build("go", f"{library.name}. Run: cd {shlex.quote(str(library.parent))} && {command}")
    return library


@contextmanager
def _changed(host: BareHost, lane: str, changes: Sequence[Passage]) -> Iterator[None]:
    """Replace several passages in the host's copy of a source for the time of the block."""
    if not changes:
        yield
        return
    with other_source(host, lane, *changes[0]), _changed(host, lane, changes[1:]):
        yield


def report_of(
    host: BareHost, *, environment: Mapping[str, str] | None = None
) -> dict[str, dict[str, Any]]:
    """Run the batch of the model on every backend.

    Parameters
    ----------
    host : BareHost
        A host of :func:`model_host`.
    environment : Mapping[str, str] | None, default=None
        Variables set for the program only.

    Returns
    -------
    dict[str, dict[str, Any]]
        For each backend its trace, spikes and last state, or its error and whether the state is the one before.
    """
    model = MODELS[host.kernel]
    request = json.dumps([host.kernel, model.neuron, model.settings, STEPS, model.current])
    report: dict[str, dict[str, Any]] = host.run(_REPORT, request, environment=environment)
    return report


__all__ = [
    "MODELS",
    "STEPS",
    "LoaderModel",
    "build_go",
    "library_of",
    "model_host",
    "report_of",
    "taken",
]
