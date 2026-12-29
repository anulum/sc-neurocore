# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Optional cortical-column native backend discovery

"""Multiply the stacked delay matrices of the cortical column with the spikes that arrive.

A column whose synapses lie in stacked matrices adds the products of all of them in each step. SciPy
does it on every host; the engine, a Go and a Mojo library and a Julia module do the same in one call.
Each of these is opened when a column first asks for it.
"""

from __future__ import annotations

import ctypes
import importlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import sparse

from sc_neurocore.accel.batch_status import check_batch_status
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.accel.optional_lane import OptionalLane

#: Row offsets, column indices and values of one matrix in compressed rows.
MatrixArrays = tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.float64]]
#: Adds the product of each matrix with its spikes to the output, one element for each row.
BlockProduct = Callable[
    [Sequence[MatrixArrays], Sequence[npt.NDArray[np.float64]], npt.NDArray[np.float64]], None
]

_ACCEL_ROOT = Path(__file__).resolve().parents[1] / "accel"
_SYMBOL = "py_parallel_csr_multi_spmv_add_c"
_ARGUMENTS = [ctypes.c_int32, ctypes.c_int32, *[ctypes.c_void_p] * 6]


def add_scipy_products(
    matrices: Sequence[MatrixArrays],
    sources: Sequence[npt.NDArray[np.float64]],
    output: npt.NDArray[np.float64],
) -> None:
    """Add the products of the matrices with their spikes to ``output`` with SciPy.

    Parameters
    ----------
    matrices : Sequence[MatrixArrays]
        The matrices; each has one row for each element of ``output``.
    sources : Sequence[npt.NDArray[np.float64]]
        The spikes for each matrix, one element for each of its columns.
    output : npt.NDArray[np.float64]
        What the products are added to.
    """
    for (offsets, columns, values), source in zip(matrices, sources, strict=True):
        shape = (output.size, source.size)
        output += sparse.csr_matrix((values, columns, offsets), shape=shape).dot(source)


def _open_rust() -> BlockProduct:
    """Return the product of the engine."""
    engine = importlib.import_module("sc_neurocore_engine")
    try:
        multiply = engine.py_parallel_csr_multi_spmv_add
    except AttributeError as error:
        raise ImportError("The installed engine has no product for stacked matrices") from error

    def add_products(
        matrices: Sequence[MatrixArrays],
        sources: Sequence[npt.NDArray[np.float64]],
        output: npt.NDArray[np.float64],
    ) -> None:
        offsets, columns, values = (list(part) for part in zip(*matrices, strict=True))
        multiply(offsets, columns, values, list(sources), output)

    return add_products


def _addresses(arrays: Sequence[npt.NDArray[Any]]) -> list[int]:
    """Return where the elements of each array start."""
    return [array.ctypes.data for array in arrays]


def _library_product(function: Callable[..., Any]) -> BlockProduct:
    """Return the product of a C function that takes a table of addresses for each part."""

    def add_products(
        matrices: Sequence[MatrixArrays],
        sources: Sequence[npt.NDArray[np.float64]],
        output: npt.NDArray[np.float64],
    ) -> None:
        count = len(matrices)
        table = ctypes.c_void_p * count
        check_batch_status(
            _SYMBOL,
            function(
                count,
                output.size,
                *(table(*_addresses(part)) for part in (*zip(*matrices, strict=True), sources)),
                (ctypes.c_int32 * count)(*(source.size for source in sources)),
                output.ctypes.data,
            ),
        )

    return add_products


def _open_go() -> BlockProduct:
    """Return the product of the Go library."""
    return _library_product(
        open_native_kernel(
            _ACCEL_ROOT / "go" / "cortical_column" / "libcortical_column.so",
            _SYMBOL,
            _ARGUMENTS,
            build="go build -buildmode=c-shared -o libcortical_column.so .",
            restype=ctypes.c_int,
        ).require()
    )


def _open_mojo() -> BlockProduct:
    """Return the product of the Mojo library."""
    return _library_product(
        open_native_kernel(
            _ACCEL_ROOT / "mojo" / "kernels" / "libcortical_column.so",
            _SYMBOL,
            _ARGUMENTS,
            build=(
                f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
                "-o libcortical_column.so cortical_column.mojo"
            ),
            load=load_mojo_library,
            restype=ctypes.c_int,
        ).require()
    )


def _open_julia() -> BlockProduct:
    """Return the product of the Julia module."""
    module = JuliaKernel(
        _ACCEL_ROOT / "julia" / "network" / "cortical_column.jl", "CorticalColumnAccel"
    ).require()

    def add_products(
        matrices: Sequence[MatrixArrays],
        sources: Sequence[npt.NDArray[np.float64]],
        output: npt.NDArray[np.float64],
    ) -> None:
        parts = (*zip(*matrices, strict=True), sources)
        module.py_parallel_csr_multi_spmv_add(
            len(matrices),
            output.size,
            *(np.array(_addresses(part), dtype=np.uintp) for part in parts),
            np.array([source.size for source in sources], dtype=np.int64),
            output.ctypes.data,
        )

    return add_products


#: The lanes beside SciPy, in the order in which the automatic choice asks for them.
LANES: dict[str, OptionalLane[BlockProduct]] = {
    "rust": OptionalLane("Rust product for the cortical column", _open_rust),
    "mojo": OptionalLane("Mojo product for the cortical column", _open_mojo),
    "go": OptionalLane("Go product for the cortical column", _open_go),
    "julia": OptionalLane("Julia product for the cortical column", _open_julia),
}


def backend_available(backend: str) -> bool:
    """Return whether this host can multiply with a backend, and open it.

    Parameters
    ----------
    backend : str
        ``"python"`` or a name in :data:`LANES`.

    Returns
    -------
    bool
        Whether :func:`product_of` returns its product.
    """
    return backend == "python" or LANES[backend].load()


def first_available_backend() -> str:
    """Return the first backend in the order of :data:`LANES` that this host has.

    Returns
    -------
    str
        Its name; ``"python"`` when the host has no native one.
    """
    return next(name for name in (*LANES, "python") if backend_available(name))


def product_of(backend: str) -> BlockProduct:
    """Return the product that a backend computes.

    Parameters
    ----------
    backend : str
        ``"python"`` for SciPy or a name in :data:`LANES`. A backend that this host does not have is
        refused with a :class:`RuntimeError` that says why.

    Returns
    -------
    BlockProduct
        The function that adds the products of the matrices.
    """
    return add_scipy_products if backend == "python" else LANES[backend].require()


__all__ = [
    "LANES",
    "BlockProduct",
    "MatrixArrays",
    "add_scipy_products",
    "backend_available",
    "first_available_backend",
    "product_of",
]
