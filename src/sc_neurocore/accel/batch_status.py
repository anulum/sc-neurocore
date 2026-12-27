# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — status of the native single-neuron batches
"""The statuses that the Go and Mojo kernels of the single-neuron batches share, as errors of Python.

A kernel writes nothing into the buffers of its caller unless it returns 0. It returns 1 for a buffer that is missing
or overlaps another, 2 for its configuration, 3 for its input, 4 for a state that the recurrence must not reach and 5
when it gets no memory for its traces.
"""

from __future__ import annotations


def check_batch_status(
    kernel: str, status: int, *, candidate: str = "candidate", traces: str = "trace buffers"
) -> None:
    """Return when a batch is complete and raise the refusal of its kernel otherwise.

    Parameters
    ----------
    kernel : str
        Name of the exported function, for the refusal.
    status : int
        What the function returned.
    candidate : str, default="candidate"
        How the refusal names the state that the recurrence computed.
    traces : str, default="trace buffers"
        How the refusal names the memory that the kernel did not get.

    Raises
    ------
    ValueError
        If the kernel refuses its configuration or its input.
    FloatingPointError
        If the recurrence reaches a state out of its range.
    MemoryError
        If the kernel gets no memory for its traces.
    RuntimeError
        If the kernel refuses its buffers or returns a status that this list does not know.
    """
    if status == 2:
        raise ValueError(f"{kernel} rejected configuration")
    if status == 3:
        raise ValueError(f"{kernel} rejected current")
    if status == 4:
        raise FloatingPointError(f"{kernel} rejected {candidate}")
    if status == 5:
        raise MemoryError(f"{traces} cannot be allocated")
    if status != 0:
        raise RuntimeError(f"{kernel} rejected code {status}")


__all__ = ["check_batch_status"]
