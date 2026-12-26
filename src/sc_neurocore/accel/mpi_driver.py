# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Distributed SC-NeuroCore Driver using MPI

"""MPI scatter/gather driver for distributed stochastic-computing workloads.

The driver keeps single-process execution deterministic when ``mpi4py`` or the
MPI library of the host is not available, while exposing the same workload partitioning, result collection, and
barrier interface used by multi-node stochastic-computing deployments.
"""

import importlib
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

MPI: Any

try:
    MPI = importlib.import_module("mpi4py.MPI")
    HAS_MPI = True
except Exception as error:
    # Not only ImportError: a wheel of mpi4py loads the MPI library of the host
    # and raises RuntimeError where there is none.
    MPI = None
    HAS_MPI = False
    warnings.warn(
        "mpi4py not found. Distributed computing disabled. Install 'mpi4py'."
        if isinstance(error, ModuleNotFoundError)
        else "mpi4py finds no MPI library. Distributed computing disabled. "
        "Install Open MPI, MPICH or another MPI."
    )


def _rows(values: object) -> np.ndarray[Any, Any]:
    """Return values as a contiguous array of rows that MPI can carry.

    Parameters
    ----------
    values : object
        What a caller wants to distribute or collect.

    Returns
    -------
    np.ndarray[Any, Any]
        The array itself, or a copy if its rows do not lie one after the other.

    Raises
    ------
    ValueError
        If the values cannot be read as an array, if there is no axis to split, or
        if the array holds Python objects.
    """
    try:
        array = np.asarray(values)
    except Exception as error:  # each library of arrays has its own error for it
        raise ValueError("a workload is an array or something that NumPy reads as one") from error
    if array.ndim == 0:
        raise ValueError("a workload is an array with at least one axis")
    if array.dtype.hasobject:
        raise ValueError("an array of Python objects cannot be sent between ranks")
    return np.ascontiguousarray(array)


def _bytes(array: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return a view of the bytes of a contiguous array, whatever its type is."""
    return array.reshape(-1).view(np.uint8)


def _starts(counts: list[int]) -> list[int]:
    """Return at which row the part of each rank begins."""
    return [sum(counts[:rank]) for rank in range(len(counts))]


@contextmanager
def _one_row(array: np.ndarray[Any, Any]) -> Iterator[Any]:
    """Give the MPI datatype of one row, so that counts and starts are rows, not bytes."""
    size = array.itemsize * int(np.prod(array.shape[1:], dtype=np.int64))
    datatype = MPI.BYTE.Create_contiguous(size).Commit()
    try:
        yield datatype
    finally:
        datatype.Free()


class MPIDriver:
    """Distributed sc-neurocore driver built on MPI.

    Handles partitioning and synchronisation of bitstreams across cluster
    nodes. ``comm`` is the communicator of all ranks, or None in a process
    without MPI. All ranks call a method together. An array that one of them
    cannot send is an error on every rank, so none waits for it.
    """

    def __init__(self) -> None:
        self.comm: Any = None
        self.rank = 0
        self.size = 1
        if MPI is not None:
            self.comm = MPI.COMM_WORLD
            self.rank = self.comm.Get_rank()
            self.size = self.comm.Get_size()

    def scatter_workload(self, global_inputs: np.ndarray[Any, Any] | None) -> np.ndarray[Any, Any]:
        """Distribute a large input array across nodes along axis 0.

        Where the rows cannot be shared out evenly, the first ranks get one more. A
        :class:`ValueError` on the root rank says why its array cannot be sent; the
        other ranks then raise a :class:`RuntimeError`.

        Parameters
        ----------
        global_inputs : np.ndarray[Any, Any] | None
            Full input array held on the root rank, split along axis 0
            (batch or neuron dimension). The other ranks may pass None.

        Returns
        -------
        np.ndarray[Any, Any]
            This rank's contiguous chunk of the input array.
        """
        if self.size == 1:
            return _rows(global_inputs)
        if self.rank == 0:
            whole = self._agreed(global_inputs)
            shape, dtype = self.comm.bcast((whole.shape, whole.dtype), root=0)
        else:
            whole = self._agreed(np.empty(0))
            shape, dtype = self.comm.bcast(None, root=0)
        counts = [
            shape[0] // self.size + (rank < shape[0] % self.size) for rank in range(self.size)
        ]
        part = np.empty((counts[self.rank], *shape[1:]), dtype=dtype)
        with _one_row(part) as row:
            self.comm.Scatterv(
                [_bytes(whole), counts, _starts(counts), row] if self.rank == 0 else None,
                [_bytes(part), counts[self.rank], row],
                root=0,
            )
        return part

    def gather_results(self, local_results: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Collect per-node result arrays back to the root rank.

        The ranks may hold different numbers of rows, in arrays of one type and
        with rows of one shape. If the array of one rank cannot be sent, that rank
        raises a :class:`ValueError` and the others a :class:`RuntimeError`.

        Parameters
        ----------
        local_results : np.ndarray[Any, Any]
            The rows of this rank.

        Returns
        -------
        np.ndarray[Any, Any]
            On the root rank the rows of all ranks in the order of the ranks. On the
            others an array of the same type without rows, which keeps downstream
            dtype-sensitive callers deterministic even when they execute on ranks
            that do not receive the gathered payload.

        Raises
        ------
        ValueError
            If the rows of the ranks differ in shape or type.
        """
        if self.size == 1:
            return _rows(local_results)
        part = self._agreed(local_results)
        held = self.comm.allgather((part.shape, part.dtype))
        if len({(shape[1:], dtype) for shape, dtype in held}) > 1:
            raise ValueError("the ranks hold rows of different shapes or types")
        counts = [shape[0] for shape, _ in held]
        whole = np.empty((sum(counts) if self.rank == 0 else 0, *part.shape[1:]), dtype=part.dtype)
        with _one_row(part) as row:
            self.comm.Gatherv(
                [_bytes(part), counts[self.rank], row],
                [_bytes(whole), counts, _starts(counts), row] if self.rank == 0 else None,
                root=0,
            )
        return whole

    def _agreed(self, values: object) -> np.ndarray[Any, Any]:
        """Return the rows of this rank once every rank has rows that can be sent.

        Parameters
        ----------
        values : object
            What this rank wants to send.

        Returns
        -------
        np.ndarray[Any, Any]
            The rows of this rank.

        Raises
        ------
        ValueError
            If the values of this rank cannot be sent.
        RuntimeError
            If the values of another rank cannot be sent.
        """
        refusal: Exception | None = None
        rows = np.empty(0)
        try:
            rows = _rows(values)
        except Exception as error:
            refusal = error
        refused = self.comm.allgather(refusal is not None)
        if refusal is not None:
            raise ValueError(str(refusal)) from refusal
        if any(refused):
            raise RuntimeError(
                f"rank {refused.index(True)} has no array that can be sent; "
                "the error is reported there"
            )
        return rows

    def barrier(self) -> None:
        """Synchronize all nodes."""
        if self.comm is not None:
            self.comm.Barrier()
