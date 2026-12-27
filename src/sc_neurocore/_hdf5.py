# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Named members of an HDF5 file, checked for their kind

"""Look up a member of an HDF5 file and refuse one of the wrong kind.

A name in an HDF5 file can lead to a dataset, a group or a stored datatype. A
reader that indexes whatever it finds fails on the wrong kind with an error about
Python objects. These lookups name the file and the member instead. So does the
reader of integers for a dataset that holds something else.

The module needs h5py, which is optional: import it where a file is read.
"""

from __future__ import annotations

import h5py
import numpy as np
import numpy.typing as npt


def hdf5_dataset(parent: h5py.Group, name: str) -> h5py.Dataset:
    """Return the dataset stored under a name; a missing one stays the ``KeyError`` of h5py.

    Parameters
    ----------
    parent : h5py.Group
        Open file or group that holds the member.
    name : str
        Name or path of the member, relative to ``parent``.

    Returns
    -------
    h5py.Dataset
        The dataset; its values are not read yet.

    Raises
    ------
    ValueError
        If the member is not a dataset.
    """
    member = parent[name]
    if not isinstance(member, h5py.Dataset):
        raise ValueError(f"{parent.file.filename}: {member.name} is not an HDF5 dataset")
    return member


def hdf5_int64(dataset: h5py.Dataset, rows: slice) -> npt.NDArray[np.int64]:
    """Read rows of a dataset of integers as ``int64``.

    A cast turns NaN, a fraction or a larger ``uint64`` into another number without an
    error; a label read in this way would name a class that the file does not state.

    Parameters
    ----------
    dataset : h5py.Dataset
        Dataset of integers of any width and sign.
    rows : slice
        The rows to read.

    Returns
    -------
    npt.NDArray[np.int64]
        The values of the rows.

    Raises
    ------
    ValueError
        If the dataset holds no integers, or if ``int64`` cannot hold one of the rows.
    """
    if dataset.dtype.kind not in "iu":
        raise ValueError(f"{dataset.file.filename}: {dataset.name} does not hold integers")
    stored = dataset[rows]
    if (stored > np.iinfo(np.int64).max).any():
        raise ValueError(
            f"{dataset.file.filename}: {dataset.name} holds {stored.max()}, which is above int64"
        )
    return np.asarray(stored, dtype=np.int64)


def hdf5_group(parent: h5py.Group, name: str) -> h5py.Group:
    """Return the group stored under a name; a missing one stays the ``KeyError`` of h5py.

    Parameters
    ----------
    parent : h5py.Group
        Open file or group that holds the member.
    name : str
        Name or path of the member, relative to ``parent``.

    Returns
    -------
    h5py.Group
        The group.

    Raises
    ------
    ValueError
        If the member is not a group.
    """
    member = parent[name]
    if not isinstance(member, h5py.Group):
        raise ValueError(f"{parent.file.filename}: {member.name} is not an HDF5 group")
    return member
