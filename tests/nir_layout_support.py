# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — NIR files in every layout that HDF5 gives them

"""Write one NIR graph in each layout of HDF5 and change single places of the file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from tests.nir_file_support import write_graph

MANY = "node/metadata/many"


@dataclass(frozen=True)
class Layout:
    """How HDF5 stores a file.

    Attributes
    ----------
    oldest : int
        Oldest release that has to be able to read the file.
    place_bytes : int, default=8
        Length of the number of a place in the file.
    length_bytes : int, default=8
        Length of the number that states a length.
    user_block : int, default=0
        Length of the block before the superblock.
    tracked : bool, default=False
        Whether the order of the members is stored, and with the datasets their times and
        limits for their attributes.
    """

    oldest: int
    place_bytes: int = 8
    length_bytes: int = 8
    user_block: int = 0
    tracked: bool = False


FIRST, SECOND, NEWEST = h5py.h5f.LIBVER_EARLIEST, h5py.h5f.LIBVER_V18, h5py.h5f.LIBVER_LATEST
LAYOUTS = {
    "first": Layout(FIRST),
    "short numbers": Layout(FIRST, place_bytes=4, length_bytes=4),
    "short places": Layout(FIRST, place_bytes=4),
    "short lengths": Layout(FIRST, length_bytes=4),
    "user block": Layout(FIRST, user_block=512),
    "first tracked": Layout(FIRST, tracked=True),
    "second": Layout(SECOND, user_block=512),
    "second short places": Layout(SECOND, place_bytes=4),
    "second tracked": Layout(SECOND, length_bytes=4, tracked=True),
    "newest": Layout(NEWEST, tracked=True),
}


def _plan(layout: Layout) -> h5py.h5p.PropDCID:
    plan = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    if layout.tracked:
        plan.set_attr_phase_change(20, 10)
    return plan


def write_layout(path: Path, layout: Layout) -> Path:
    """Write the graph with 300 further members and a dataset of 200 chunks in one layout.

    Parameters
    ----------
    path : Path
        File to write.
    layout : Layout
        How HDF5 stores it.

    Returns
    -------
    Path
        The same path.
    """
    source = write_graph(path.with_suffix(".source"))
    create = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    create.set_sizes(layout.place_bytes, layout.length_bytes)
    create.set_userblock(layout.user_block)
    access = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    access.set_libver_bounds(layout.oldest, NEWEST)
    identifier = h5py.h5f.create(bytes(path), h5py.h5f.ACC_TRUNC, fcpl=create, fapl=access)
    tracked = layout.tracked

    def copy(old: h5py.Group, new: h5py.Group) -> None:
        for name, item in old.items():
            if isinstance(item, h5py.Group):
                copy(item, new.create_group(name, track_order=tracked))
            else:
                new.create_dataset(
                    name,
                    data=item[()],
                    dcpl=_plan(layout),
                    track_times=tracked,
                    track_order=tracked,
                )

    with h5py.File(source, "r") as old, h5py.File(identifier) as new:
        copy(old, new)
        for number in range(300):
            new[f"node/metadata/n{number}"] = float(number)
        many = new.create_dataset(
            MANY,
            data=np.arange(200.0),
            chunks=(1,),
            dcpl=_plan(layout),
            track_times=tracked,
            track_order=tracked,
        )
        new.flush()
        # The first block of a header is full by now, and HDF5 adds a second one.
        for number in range(6):
            many.attrs[f"note{number}"] = np.arange(20.0)
    return path


def replaced(content: bytes, *changes: tuple[int, bytes]) -> bytes:
    """Return the bytes of a file with other bytes at some places.

    Parameters
    ----------
    content : bytes
        The file.
    *changes : tuple[int, bytes]
        A place and what stands there then.

    Returns
    -------
    bytes
        The changed file, as long as before.
    """
    changed = bytearray(content)
    for place, value in changes:
        changed[place : place + len(value)] = value
    return bytes(changed)
