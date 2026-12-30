# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — what the lanes of one model answer on a host without accelerators
"""Ask every lane of a neuron model for the same batch on a bare host, and give that host one library at a time."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sc_neurocore.accel.backend_selection import TABLE_RESOURCE, UNRECORDED, current_cpu
from tests.bare_host import BareHost

_REPORT = """
import importlib, json, sys
name = sys.argv[1]
unit_path, inputs, parameters, traces = json.loads(sys.argv[2])
dispatcher = importlib.import_module("sc_neurocore.accel." + name)
module_name, unit_name = unit_path.split(".")
unit_class = getattr(importlib.import_module("sc_neurocore.neurons.models." + module_name), unit_name)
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

_BATCH_REPORT = """
import importlib, json, sys
name, arguments = sys.argv[1], json.loads(sys.argv[2])
dispatcher = importlib.import_module("sc_neurocore.accel." + name)
report = {"chosen": dispatcher.auto_backend(), "available": []}
report |= {"results": {}, "refusals": {}, "needs": {}}
for lane in ("python", "rust", "julia", "go", "mojo"):
    if dispatcher.backend_available(lane):
        report["available"].append(lane)
    try:
        result = getattr(dispatcher, "simulate_" + name)(**arguments, backend=lane)
    except (RuntimeError, FloatingPointError) as error:
        report["refusals"][lane] = f"{type(error).__name__}: {error}"
    else:
        report["results"][lane] = {
            key: value.tolist() if hasattr(value, "tolist") else value
            for key, value in result.items()
        }
for lane in ("go", "mojo"):
    wrapper = importlib.import_module(f"sc_neurocore.accel.{lane}.{name}")
    try:
        getattr(wrapper, "simulate_" + name)(*arguments.values())
    except ImportError as error:
        report["needs"][lane] = str(error)
print(json.dumps(report))
"""


def lane_report(
    host: BareHost,
    unit: str,
    inputs: Sequence[object],
    parameters: Sequence[float],
    traces: Sequence[object],
) -> dict[str, Any]:
    """Ask every lane of the host's model for the same batch.

    Parameters
    ----------
    host : BareHost
        The host; its kernel is the name of the model.
    unit : str
        Module and class of the model below ``sc_neurocore.neurons.models``.
    inputs : Sequence[object]
        Arguments of ``simulate`` of a fresh unit.
    parameters : Sequence[float]
        Scalar arguments of the native wrappers.
    traces : Sequence[object]
        Their input traces.

    Returns
    -------
    dict[str, Any]
        ``available`` and ``chosen`` lanes, the ``states`` of the units afterwards, the ``refusals`` of the lanes that
        were asked for by name and what the wrappers say that they ``need``.
    """
    request = json.dumps([unit, inputs, parameters, traces])
    return host.run(_REPORT, host.kernel, request)


def batch_report(host: BareHost, arguments: Mapping[str, object]) -> dict[str, Any]:
    """Ask every lane of the host's model for the same batch through its public function.

    Parameters
    ----------
    host : BareHost
        The host; its kernel is the name of the model.
    arguments : Mapping[str, object]
        Arguments of the function by name, in the order of the native wrappers.

    Returns
    -------
    dict[str, Any]
        ``available`` and ``chosen`` lanes, the ``results`` and the ``refusals`` of the lanes that
        were asked for by name and what the wrappers say that they ``need``.
    """
    return host.run(_BATCH_REPORT, host.kernel, json.dumps(dict(arguments)))


def library_folder(host: BareHost, lane: str) -> Path:
    """Return the folder of the host in which the library of a lane belongs.

    Parameters
    ----------
    host : BareHost
        The host.
    lane : str
        ``"go"`` or ``"mojo"``.

    Returns
    -------
    Path
        The folder with the source of the kernel.
    """
    return host.folder(lane)


@contextmanager
def without_library_afterwards(host: BareHost, lane: str) -> Iterator[Path]:
    """Give the place of a library to a test and empty it again.

    Parameters
    ----------
    host : BareHost
        The host.
    lane : str
        ``"go"`` or ``"mojo"``.

    Yields
    ------
    Path
        Where the library belongs.
    """
    library = library_folder(host, lane) / f"lib{host.kernel}.so"
    try:
        yield library
    finally:
        library.unlink(missing_ok=True)


@contextmanager
def other_source(
    host: BareHost, lane: str, written: str, instead: str, *, name: str | None = None
) -> Iterator[None]:
    """Replace one passage in the host's copy of a kernel's source for the time of the block.

    Parameters
    ----------
    host : BareHost
        The host.
    lane : str
        ``"go"``, ``"mojo"`` or ``"julia"``.
    written : str
        A passage of the source. It is replaced wherever it stands.
    instead : str
        What stands there for the time of the block.
    name : str | None, default=None
        Name of the source where it is not that of the kernel.

    Yields
    ------
    None
        Nothing; the source is a link to the original again afterwards.
    """
    suffix = "jl" if lane == "julia" else lane
    source = host.folder(lane) / (name or f"{host.kernel}.{suffix}")
    original = source.resolve()
    text = original.read_text(encoding="utf-8")
    assert written in text
    source.unlink()
    source.write_text(text.replace(written, instead), encoding="utf-8")
    try:
        yield
    finally:
        source.unlink()
        source.symlink_to(original)


def write_order(host: BareHost, kernel: str, order: Sequence[str]) -> None:
    """Give a host a table that orders the lanes of a kernel for the processor of this run.

    Parameters
    ----------
    host : BareHost
        The host. Its table is a link to the one of the checkout until then.
    kernel : str
        Name of the kernel in the table.
    order : Sequence[str]
        The lanes, fastest first.
    """
    table = host.source / "sc_neurocore/accel" / TABLE_RESOURCE
    table.unlink()
    entry = {
        "kernel": kernel,
        "cpu_model": current_cpu(),
        "isa_level": UNRECORDED,
        "order": list(order),
    }
    table.write_text(json.dumps({"entries": [entry]}), encoding="utf-8")


__all__ = [
    "batch_report",
    "lane_report",
    "library_folder",
    "other_source",
    "without_library_afterwards",
    "write_order",
]
