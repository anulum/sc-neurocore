# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio server-side NIR -> FPGA Verilog compilation

"""Compile an uploaded NIR graph to synthesisable FPGA Verilog.

This is the server-side counterpart to the Studio's NIR export: a model from any
NIR-emitting framework (snnTorch, Norse, Sinabs, ...) can be written as a standard
``.nir`` (HDF5) file and lowered here to FPGA RTL via the SC-NeuroCore NIR bridge.
The artefacts are returned as plain strings so the API layer can serialise them
without any hardware toolchain installed.
"""

from __future__ import annotations

import os
import re
import tempfile
from types import ModuleType
from typing import Any, Literal, cast

from sc_neurocore.nir_bridge import compile_network_to_fpga, from_nir, from_scnetwork
from sc_neurocore.nir_bridge.fpga_compiler import MAX_SYNTHESISABLE_SYNAPSES
from sc_neurocore.nir_bridge.refusals import NirRefusal
from sc_neurocore.studio.nir_dependency import require_studio_nir

MAX_NIR_UPLOAD_BYTES = 10 * 1024 * 1024
#: Most memory that the values of a NIR file may take in Studio. The largest network that
#: Studio exports needs half of it.
MAX_NIR_CONTENT_BYTES = 128 * 1024 * 1024
_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
_VALID_MODULE_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
_ALLOWED_SOURCE_KINDS = frozenset({"lfsr", "sobol"})
#: What NIR and h5py raise for a damaged document. A lack of memory is no fault of the file.
_UNREADABLE = (
    ArithmeticError,
    AssertionError,
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


def validate_nir_upload(
    data: bytes,
    *,
    module_name: str = "sc_nir_network",
    source_kind: str = "lfsr",
) -> Literal["lfsr", "sobol"]:
    """Validate raw NIR upload bytes, module identifier and stochastic source kind.

    Parameters
    ----------
    data : bytes
        Uploaded ``.nir`` HDF5 bytes.
    module_name : str, optional
        Target Verilog top-module identifier.
    source_kind : str, optional
        Stochastic bitstream source kind (``"lfsr"`` or ``"sobol"``).

    Returns
    -------
    Literal["lfsr", "sobol"]
        Validated stochastic source kind.

    Raises
    ------
    ValueError
        If the payload is empty, exceeds :data:`MAX_NIR_UPLOAD_BYTES`, lacks the
        HDF5 signature, or carries an invalid ``module_name`` or ``source_kind``.
    """
    if not data:
        raise ValueError("Empty NIR upload: no .nir bytes were provided.")
    if len(data) > MAX_NIR_UPLOAD_BYTES:
        raise ValueError(f"NIR upload exceeded maximum size limit ({MAX_NIR_UPLOAD_BYTES} bytes).")
    if not data.startswith(_HDF5_SIGNATURE):
        raise ValueError("Invalid NIR upload: payload does not carry an HDF5 header.")
    if not isinstance(module_name, str) or not _VALID_MODULE_NAME_RE.fullmatch(module_name):
        raise ValueError("Invalid module_name: expected a Verilog identifier up to 128 chars.")
    if source_kind not in _ALLOWED_SOURCE_KINDS:
        raise ValueError("Invalid source_kind: expected 'lfsr' or 'sobol'.")
    return cast(Literal["lfsr", "sobol"], source_kind)


def compile_nir_graph(
    graph: Any,
    *,
    module_name: str = "sc_nir_network",
    dt: float | None = 1.0,
    data_width: int = 16,
    fraction: int = 8,
    source_kind: Literal["lfsr", "sobol"] = "lfsr",
    target: str = "artix7",
) -> dict[str, Any]:
    """Lower a parsed NIR graph to synthesisable Verilog and return the artefacts.

    ``dt`` is the timestep of the circuit, by default one time unit. With ``None`` the circuit
    keeps the step that the graph records, and a graph without one is compiled for one time
    unit. A step that contradicts the graph is refused. The result states the step as ``dt``.

    It also carries ``interchange_notes``: what importing the graph assumed
    (the timestep, the reset rule, recurrent delays) or approximated. ``timing`` says
    how many steps the spikes come behind their input, and which loops are late.
    """
    if not isinstance(module_name, str) or not _VALID_MODULE_NAME_RE.fullmatch(module_name):
        raise ValueError("Invalid module_name: expected a Verilog identifier up to 128 chars.")
    if source_kind not in _ALLOWED_SOURCE_KINDS:
        raise ValueError("Invalid source_kind: expected 'lfsr' or 'sobol'.")
    network = from_nir(graph, dt=dt)
    neuron_graph = from_scnetwork(network, dt=network.dt, max_synapses=MAX_SYNTHESISABLE_SYNAPSES)
    result = compile_network_to_fpga(
        neuron_graph,
        module_name=module_name,
        data_width=data_width,
        fraction=fraction,
        source_kind=source_kind,
        target=target,
    )
    return {
        "module_name": result.module_name,
        "dt": network.dt,
        "total_neurons": result.total_neurons,
        "total_synapses": result.total_synapses,
        "q_format": result.q_format,
        "top_module": result.top_module,
        "neuron_modules": dict(result.neuron_modules),
        "weight_rom": result.weight_rom,
        "source_modules": dict(result.scnir_source_modules),
        "timing": result.timing.as_dict(),
        "warnings": list(result.warnings),
        "interchange_notes": [note.to_dict() for note in network.interchange_notes],
    }


def _read_graph(nir: ModuleType, path: str) -> Any:
    """Return the graph of a file, or refuse the file without repeating NIR's message."""
    from sc_neurocore.nir_bridge.file_admission import read_nir_graph

    try:
        graph = read_nir_graph(path, max_bytes=MAX_NIR_CONTENT_BYTES)
    except NirRefusal:
        raise
    except _UNREADABLE as exc:
        raise NirRefusal(
            "NIR cannot read this file as a graph: a node, one of its parameters or an edge "
            "is missing, or the widths of two connected nodes differ"
        ) from exc
    if not isinstance(graph, nir.NIRGraph):
        raise NirRefusal("The file holds one node and no graph")
    return graph


def compile_nir_file_bytes(data: bytes, **options: Any) -> dict[str, Any]:
    """Compile a standard ``.nir`` (HDF5) document supplied as raw bytes.

    Parameters
    ----------
    data : bytes
        The document as it was uploaded.
    **options : Any
        Forwarded to :func:`compile_nir_graph`. Without ``dt`` the circuit keeps the timestep of the
        document.

    Returns
    -------
    dict[str, Any]
        The result of :func:`compile_nir_graph` and ``nir_version``, the NIR
        version the document stores (``None`` when it stores none).

    Raises
    ------
    NirRefusal
        If NIR cannot read the document as a graph, or the document refers to values
        outside itself or holds more than :data:`MAX_NIR_CONTENT_BYTES` of them.
    """
    module_name = options.get("module_name", "sc_nir_network")
    source_kind = options.get("source_kind", "lfsr")
    validate_nir_upload(data, module_name=module_name, source_kind=source_kind)
    nir = require_studio_nir()
    from sc_neurocore.nir_bridge.interchange_notes import read_nir_file_version

    handle, path = tempfile.mkstemp(suffix=".nir")
    os.close(handle)
    try:
        with open(path, "wb") as sink:
            sink.write(data)
        graph = _read_graph(nir, path)
        version = read_nir_file_version(path)
    finally:
        os.unlink(path)
    settings = {"dt": None, **options}
    return {**compile_nir_graph(graph, **settings), "nir_version": version}
