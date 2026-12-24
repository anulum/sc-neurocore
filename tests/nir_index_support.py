# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — NIR files whose HDF5 indexes are damaged

"""Write real NIR files and damage the trees by which HDF5 finds names and chunks.

The oldest layout of HDF5 keeps both in trees without a checksum. A node holds its kind,
its level, the number of its entries and two neighbours, then keys and places in turn.
"""

from __future__ import annotations

import struct
from pathlib import Path

import h5py
import numpy as np

from tests.nir_file_support import WEIGHT, replace_once, write_graph

_HEAD = struct.Struct("<4sBBHQQ")
_PLACE = struct.Struct("<Q")
_NAMES, _CHUNKS = 0, 1
_NOWHERE = 2**64 - 1
#: Length of a block, skipped filters, and the corner of a chunk in two dimensions and one.
_CHUNK_KEY_BYTES = 32
_CHUNK_ENTRY_BYTES = _CHUNK_KEY_BYTES + _PLACE.size
_ENTRIES = 64
_NODE_BYTES = _HEAD.size + _ENTRIES * _CHUNK_ENTRY_BYTES + _CHUNK_KEY_BYTES


def _nodes(content: bytes | bytearray, kind: int, entries: int) -> set[int]:
    """Return the places of the lowest nodes of one kind with a number of entries."""
    found, place = set(), content.find(b"TREE")
    while place >= 0:
        if _HEAD.unpack_from(content, place)[1:4] == (kind, 0, entries):
            found.add(place)
        place = content.find(b"TREE", place + 1)
    return found


def _weight_in_four_chunks(path: Path, spare: int = 0) -> tuple[bytearray, int, int]:
    """Write the graph and return its bytes, the index of the weight and a spare place."""
    write_graph(path)
    with h5py.File(path, "a", libver="earliest") as handle:
        weight = handle[WEIGHT][()]
        del handle[WEIGHT]
        handle.create_dataset(WEIGHT, data=weight, chunks=(1, 1))
        room = handle.create_dataset("spare", data=np.zeros(max(spare, 1), "u1"))
        handle.flush()
        place = room.id.get_offset()
    content = bytearray(path.read_bytes())
    (index,) = _nodes(content, _CHUNKS, 4)
    return content, index, place


def one_chunk_named_four_times(path: Path) -> Path:
    """Let the four entries of the index of the weight name its first chunk.

    Parameters
    ----------
    path : Path
        File to write.

    Returns
    -------
    Path
        The same path.
    """
    content, index, _ = _weight_in_four_chunks(path)
    first = index + _HEAD.size
    for number in range(1, 4):
        entry = first + number * _CHUNK_ENTRY_BYTES
        content[entry : entry + _CHUNK_KEY_BYTES] = content[first : first + _CHUNK_KEY_BYTES]
    path.write_bytes(content)
    return path


def one_block_for_64_chunks(path: Path, *, compression: str | None) -> Path:
    """Let the index of a dataset of 64 chunks state the block of the first for all of them.

    Parameters
    ----------
    path : Path
        File to write.
    compression : str | None
        Filter of the block, whose numbers gzip does not make much shorter.

    Returns
    -------
    Path
        The same path.
    """
    write_graph(path)
    before = _nodes(path.read_bytes(), _CHUNKS, 1)
    with h5py.File(path, "a", libver="earliest") as handle:
        many = handle.create_dataset(
            "node/metadata/many", (64, 1000), "f8", chunks=(1, 1000), compression=compression
        )
        many[0] = np.random.default_rng(3).normal(size=1000)
        chunk = many.id.get_chunk_info(0)
    content = bytearray(path.read_bytes())
    (index,) = _nodes(content, _CHUNKS, 1) - before
    keys = [struct.pack("<II3Q", chunk.size, 0, row, 0, 0) for row in range(_ENTRIES + 1)]
    node = _HEAD.pack(b"TREE", _CHUNKS, 0, _ENTRIES, _NOWHERE, _NOWHERE)
    node += b"".join(key + _PLACE.pack(chunk.byte_offset) for key in keys[:-1]) + keys[-1]
    content[index : index + _NODE_BYTES] = node
    path.write_bytes(content)
    return path


def one_block_for_64_datasets(path: Path) -> Path:
    """Let the indexes of 64 datasets state the block of the first dataset.

    No dataset alone states more bytes than the file has, but all of them together do.

    Parameters
    ----------
    path : Path
        File to write.

    Returns
    -------
    Path
        The same path.
    """
    write_graph(path)
    with h5py.File(path, "a", libver="earliest") as handle:
        parts = [
            handle.create_dataset(
                f"node/metadata/part{number}", (1, 1000), "f8", chunks=(1, 1000), compression="gzip"
            )
            for number in range(_ENTRIES)
        ]
        for number, part in enumerate(parts):
            part[0] = number
        parts[0][0] = np.random.default_rng(3).normal(size=1000)
        handle.flush()
        chunks = [part.id.get_chunk_info(0) for part in parts]
    first, *others = [struct.pack("<II4Q", c.size, 0, 0, 0, 0, c.byte_offset) for c in chunks]
    for other in others:
        replace_once(path, other, first)
    return path


def index_with_levels(path: Path, levels: int) -> Path:
    """Put levels above the index of the weight whose 64 entries all name the level below.

    Every chunk is found, and a walk over the index meets each of them ``64 ** levels`` times.

    Parameters
    ----------
    path : Path
        File to write.
    levels : int
        Number of the levels.

    Returns
    -------
    Path
        The same path.
    """
    content, index, spare = _weight_in_four_chunks(path, levels * _NODE_BYTES)
    first = index + _HEAD.size
    lowest = bytes(content[first : first + _CHUNK_KEY_BYTES])
    end = first + 4 * _CHUNK_ENTRY_BYTES
    highest = bytes(content[end : end + _CHUNK_KEY_BYTES])
    named = content.replace(_PLACE.pack(index), _PLACE.pack(spare + (levels - 1) * _NODE_BYTES), 1)
    below = index
    for level in range(1, levels + 1):
        place = spare + (level - 1) * _NODE_BYTES
        node = _HEAD.pack(b"TREE", _CHUNKS, level, _ENTRIES, _NOWHERE, _NOWHERE)
        node += lowest + _PLACE.pack(below) + (highest + _PLACE.pack(below)) * (_ENTRIES - 1)
        named[place : place + _NODE_BYTES] = node + highest
        below = place
    path.write_bytes(named)
    return path


def endless_chunk_index(path: Path) -> Path:
    """Let the index of the weight name itself as the level below.

    Parameters
    ----------
    path : Path
        File to write.

    Returns
    -------
    Path
        The same path.
    """
    content, index, _ = _weight_in_four_chunks(path)
    content[index + 5] = 1
    for entry in range(4):
        _PLACE.pack_into(
            content, index + _HEAD.size + entry * _CHUNK_ENTRY_BYTES + _CHUNK_KEY_BYTES, index
        )
    path.write_bytes(content)
    return path


def endless_name_index(path: Path) -> Path:
    """Let the index of the names in a group name itself as the level below.

    HDF5 follows such an index until the process ends; read the file in one of its own.

    Parameters
    ----------
    path : Path
        File to write.

    Returns
    -------
    Path
        The same path.
    """
    before = _nodes(write_graph(path).read_bytes(), _NAMES, 1)
    with h5py.File(path, "a", libver="earliest") as handle:
        handle["node/nodes/w/more/name"] = 1.0
    content = bytearray(path.read_bytes())
    (index,) = _nodes(content, _NAMES, 1) - before
    content[index + 5] = 1
    _PLACE.pack_into(content, index + _HEAD.size + _PLACE.size, index)
    path.write_bytes(content)
    return path
