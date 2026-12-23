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
Python objects. These lookups name the file and the member instead.

The module needs h5py, which is optional: import it where a file is read.
"""

from __future__ import annotations

import h5py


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
