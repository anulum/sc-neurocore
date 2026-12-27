# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The escape, sigmoid and threshold-linear rate units on a host of their own

"""Run three rate units on a host whose engine, Julia and compiled libraries a test chooses.

The dispatchers of the three units find their Go and Mojo libraries and their Julia source beside
their own file. Here that file is a real one in an installation, so an absent, a damaged or a
rebuilt library is really there, and the refusals are the ones that a user of such a host gets.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter
from tools.host_limits import time_limit


@dataclass(frozen=True)
class RateUnit:
    """One rate unit and one batch of it.

    Attributes
    ----------
    neuron : str
        Name of the neuron class.
    title : str
        What the refusals call the unit.
    contract : tuple[float, ...]
        Arguments of the native functions before the number of steps: state and parameters of a
        fresh neuron.
    current : float
        Input current.
    """

    neuron: str
    title: str
    contract: tuple[float, ...]
    current: float


#: The units by the name of their dispatcher below ``sc_neurocore.accel``.
UNITS = {
    "escape_rate": RateUnit(
        "EscapeRateNeuron",
        "EscapeRate",
        (-70.0, -70.0, -70.0, -50.0, 10.0, 0.001, 3.0, 1.0, 1.0, 0xACE1),
        5.0,
    ),
    "sigmoid_rate": RateUnit("SigmoidRateNeuron", "SigmoidRate", (0.0, 10.0, 1.0, 0.0, 0.1), 3.0),
    "threshold_linear_rate": RateUnit(
        "ThresholdLinearRateNeuron", "ThresholdLinearRate", (0.0, 0.0, 1.0), 3.0
    ),
}
#: Steps of every batch.
STEPS = 5

#: For each unit named, call the native functions of its dispatcher before anything was loaded, run
#: a fresh neuron on every lane named, and call the native functions again for a negative number of
#: steps. An error is reported by its type and text.
_REPORT = """
import importlib
import json
import sys


def answer(call):
    try:
        result = call()
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    trace = result[0] if isinstance(result, tuple) else result
    return [float(value) for value in trace]


units, lanes, steps = json.loads(sys.argv[1])
report = {}
for name, (neuron, contract, current) in units.items():
    dispatcher = importlib.import_module("sc_neurocore.accel." + name)
    neuron_class = getattr(
        importlib.import_module("sc_neurocore.neurons.models." + name), neuron
    )

    def native(count):
        return {
            lane: answer(
                lambda: getattr(dispatcher, "simulate_" + lane)(*contract, count, current)
            )
            for lane in lanes
            if lane not in ("auto", "python")
        }

    report[name] = {
        "unloaded": native(steps),
        "runs": {
            lane: answer(lambda: neuron_class().simulate(steps, current, backend=lane))
            for lane in lanes
        },
        "negative": native(-1),
    }
print(json.dumps({"units": report, "juliacall": "juliacall" in sys.modules}))
"""


@contextmanager
def _changed(source: Path, changes: Mapping[str, str]) -> Iterator[None]:
    """Put a changed copy of a linked source in its place for the time of the block.

    Parameters
    ----------
    source : Path
        A link to the original.
    changes : Mapping[str, str]
        Passages of the source, each of which it holds once, and what stands there instead.

    Yields
    ------
    None
        Nothing; the source is a link to the original again afterwards.
    """
    original = source.resolve()
    text = original.read_text(encoding="utf-8")
    for passage, instead in changes.items():
        assert text.count(passage) == 1, passage
        text = text.replace(passage, instead)
    source.unlink()
    try:
        source.write_text(text, encoding="utf-8")
        yield
    finally:
        source.unlink(missing_ok=True)
        source.symlink_to(original)


@dataclass(frozen=True)
class RateUnitHost:
    """An installation with the three dispatchers as real files, and its interpreter.

    Attributes
    ----------
    source : Path
        The directory for ``PYTHONPATH``.
    interpreter : Path
        The interpreter that runs it.
    """

    source: Path
    interpreter: Path

    def library(self, lane: str, unit: str) -> Path:
        """Return where the library of a unit belongs.

        Parameters
        ----------
        lane : str
            ``"go"`` or ``"mojo"``.
        unit : str
            One of :data:`UNITS`.

        Returns
        -------
        Path
            The path of the library, which need not exist.
        """
        folder = f"go/neurons/{unit}" if lane == "go" else "mojo/kernels"
        return self.source / "sc_neurocore/accel" / folder / f"lib{unit}.so"

    @contextmanager
    def libraries(self, content: Path | bytes) -> Iterator[None]:
        """Give every unit a Go and a Mojo library of the same content for the time of the block.

        Parameters
        ----------
        content : Path | bytes
            The file to copy, or what to write.

        Yields
        ------
        None
            Nothing; the libraries are gone afterwards.
        """
        places = [self.library(lane, unit) for lane in ("go", "mojo") for unit in UNITS]
        try:
            for place in places:
                place.write_bytes(content if isinstance(content, bytes) else content.read_bytes())
            yield
        finally:
            for place in places:
                place.unlink(missing_ok=True)

    @contextmanager
    def julia_source(self, unit: str, changes: Mapping[str, str]) -> Iterator[None]:
        """Give a unit a changed copy of its Julia source for the time of the block.

        Parameters
        ----------
        unit : str
            One of :data:`UNITS`.
        changes : Mapping[str, str]
            Passages of the source and what stands there instead.

        Yields
        ------
        None
            Nothing; the source is a link to the original again afterwards.
        """
        source = self.source / f"sc_neurocore/accel/julia/neurons/{unit}.jl"
        with _changed(source, changes):
            yield

    @contextmanager
    def go_library(
        self, unit: str, folder: Path, changes: Mapping[str, str] | None = None
    ) -> Iterator[None]:
        """Build the Go library of a unit from its source, or from a changed copy of it.

        Without the Go compiler the test skips.

        Parameters
        ----------
        unit : str
            One of :data:`UNITS`.
        folder : Path
            Empty folder of the test for what the compiler writes.
        changes : Mapping[str, str] | None, default=None
            Passages of the source and what stands there instead.

        Yields
        ------
        None
            Nothing; the library is gone afterwards and the source is a link to the original.
        """
        if shutil.which("go") is None:
            pytest.skip("the go command is not installed")
        library = self.library("go", unit)
        built = folder / library.name
        with _changed(library.with_name(f"{unit}.go"), changes or {}):
            # The compiler writes a header beside its output, so that is not the library's place.
            subprocess.run(
                ["go", "build", "-buildmode=c-shared", "-o", str(built), "."],
                cwd=library.parent,
                check=True,
                capture_output=True,
                timeout=time_limit(300),
            )
        try:
            shutil.copy2(built, library)
            yield
        finally:
            library.unlink(missing_ok=True)

    def report(
        self,
        *lanes: str,
        units: Sequence[str] = tuple(UNITS),
        environment: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Ask the units for one batch on every lane named.

        Parameters
        ----------
        *lanes : str
            Backends, each of ``auto``, ``python``, ``rust``, ``julia``, ``go`` and ``mojo``.
        units : Sequence[str], default=tuple(UNITS)
            The units to ask.
        environment : Mapping[str, str] | None, default=None
            Variables set for the child only.

        Returns
        -------
        dict[str, Any]
            For each unit under ``units`` what the native functions answer before anything is
            loaded (``unloaded``), what the neuron answers (``runs``), and what the native
            functions answer afterwards to a ``negative`` number of steps. An answer is a trace,
            or the type and the text of an error. ``juliacall`` says whether the bridge was
            imported.
        """
        asked = {
            name: [UNITS[name].neuron, UNITS[name].contract, UNITS[name].current] for name in units
        }
        return run_in_installation(
            self.source,
            _REPORT,
            json.dumps([asked, lanes, STEPS]),
            environment=environment,
            interpreter=self.interpreter,
        )


def rate_unit_host(
    root: Path, *, withheld: Sequence[str], without_julia_sources: bool = False
) -> RateUnitHost:
    """Lay out a host without compiled libraries of the three units.

    Parameters
    ----------
    root : Path
        An empty folder.
    withheld : Sequence[str]
        Distributions that the interpreter does not have.
    without_julia_sources : bool, default=False
        Whether the Julia sources of the units are missing, as in a wheel.

    Returns
    -------
    RateUnitHost
        The host.
    """
    sources = [f"accel/julia/neurons/{unit}.jl" for unit in UNITS] if without_julia_sources else []
    source = linked_installation(
        root / "installed",
        # The Julia folder is a real one, because a test may put a changed source there.
        real_files=[*(f"accel/{unit}.py" for unit in UNITS), "accel/julia/neurons/__init__.py"],
        withheld=[
            *(f"accel/go/neurons/{unit}/lib{unit}.so" for unit in UNITS),
            *(f"accel/mojo/kernels/lib{unit}.so" for unit in UNITS),
            *sources,
        ],
    )
    return RateUnitHost(source, reduced_interpreter(root / "environment", withheld=withheld))


__all__ = ["STEPS", "UNITS", "RateUnit", "RateUnitHost", "rate_unit_host"]
