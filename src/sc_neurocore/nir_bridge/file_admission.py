# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — which NIR files the bridge opens

"""Decide from the structure of a NIR file whether its values may be read.

NIR stores a graph in HDF5, a container that can refer to other files, name one
object several times and state far more values than it stores. A graph needs none of
that. :func:`admit_nir_file` therefore walks the members that NIR reads, without
following a link, and refuses a file that does not hold every value itself, once and
in full, or whose values would take more memory than the caller allows.
:func:`read_nir_graph` checks a file and reads it; nothing else in this package calls
``nir.read``.

The module needs h5py, which comes with NIR: import it where a file is read.
"""

from __future__ import annotations

import itertools
import math
import sys
import zlib
from collections.abc import Iterator, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any, BinaryIO

import h5py
import h5py.h5i
import h5py.h5l
import h5py.h5o
import numpy as np

from sc_neurocore._host_memory import host_memory_share
from sc_neurocore.nir_bridge.file_indexes import FileIndexes
from sc_neurocore.nir_bridge.refusals import NirRefusal

NIR_FILE_MEMBERS = ("node", "version")

#: A number counts as the ``float64`` that the bridge computes with, or as its own size.
_BYTES_PER_NUMBER = 8
#: One text as a Python object, without its characters.
_BYTES_PER_TEXT = 64
#: What HDF5 2.0 keeps in memory for each chunk of a dataset that it reads: 3,895 bytes
#: were measured for one dimension and 4,372 bytes for 32.
_BYTES_PER_CHUNK = 4400
#: Longest path of a member. Every node of a nested graph takes the names of the graphs
#: around it into its own name, so one long name would be copied to all of them.
_LONGEST_PATH_BYTES = 4096
#: HDF5 stores a text as its length, the address of a heap and a place in that heap.
_TEXT_LENGTH_AND_PLACE_BYTES = 8
_CHECKSUM_BYTES = 4
_DAMAGED = "has a damaged index"
_WITHOUT_ITS_TEXTS = "refers to a text that the file does not hold in that length"

#: Filters whose result is measured here before HDF5 undoes them.
_NUMBER_FILTERS = frozenset(
    {h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE, h5py.h5z.FILTER_FLETCHER32}
)
#: HDF5 writes no checksum for texts, and a shuffled block does not show their lengths.
_TEXT_FILTERS = frozenset({h5py.h5z.FILTER_DEFLATE})


def read_nir_graph(path: str | Path, *, max_bytes: int | None = None) -> Any:
    """Read a NIR file that :func:`admit_nir_file` admits.

    Parameters
    ----------
    path : str | Path
        The ``.nir`` (HDF5) file.
    max_bytes : int | None, default=None
        Limit of the memory that the values may take, as for :func:`admit_nir_file`.

    Returns
    -------
    Any
        What ``nir.read`` makes of the file, a ``nir.NIRGraph`` as a rule. Its own exceptions
        pass through.
    """
    import nir

    admit_nir_file(path, max_bytes=max_bytes)
    return nir.read(path)


def admit_nir_file(
    path: str | Path,
    *,
    members: Sequence[str] = NIR_FILE_MEMBERS,
    max_bytes: int | None = None,
) -> None:
    """Refuse a NIR file whose values must not be read.

    Call it before anything else reads the file. It reads the structure of the file and its stored
    blocks, one at a time, and lets HDF5 build no value.

    Parameters
    ----------
    path : str | Path
        The ``.nir`` (HDF5) file.
    members : Sequence[str], default=NIR_FILE_MEMBERS
        Members of the root that the caller is going to read. Other members are not
        looked at, and an absent member is left to the caller.
    max_bytes : int | None, default=None
        Limit of the memory that the values may take. Half of the memory of the host
        is a limit in any case.

    Raises
    ------
    NirRefusal
        If a member is a link, lies in another file, is reached twice, has a path for a
        name or a path of more than 4,096 bytes, has an index without an end, is not stored
        in full or in a form that cannot be checked, refers to a text that the file does not
        hold, or if the values are larger than the limit.

    Notes
    -----
    HDF5 itself finds the members, the chunks and the texts. The trees by which its oldest layout
    does so and the heaps of names and texts are followed to their end first, see
    :mod:`sc_neurocore.nir_bridge.file_indexes`, and the ones of the newer layouts are compared
    with what HDF5 writes, see :mod:`sc_neurocore.nir_bridge.file_newer_indexes`. Damage in any other part of the structure can
    still end the process inside HDF5; read a file from a stranger in a process of its own.
    """
    limit = min(host_memory_share(), sys.maxsize if max_bytes is None else max_bytes)
    with h5py.File(str(path), "r") as handle, Path(path).open("rb") as raw:
        indexes = FileIndexes(raw, handle.userblock_size)
        datasets = list(_datasets(handle, members, indexes))
        needed = sum(_stated_bytes(dataset, shape) for dataset, shape in datasets)
        if needed > limit:
            raise NirRefusal(_too_large(needed, limit))
        room = _Room(handle.id.get_filesize())
        for dataset, shape in datasets:
            chunks = dataset.chunks
            for block in (
                _plain_blocks(dataset, shape, raw)
                if chunks is None
                else _Chunks(dataset, shape, chunks, room).contents()
            ):
                if _is_text(dataset.dtype):
                    if not indexes.hold(block):
                        raise NirRefusal(_about(dataset, _WITHOUT_ITS_TEXTS))
                    references = np.frombuffer(block, np.uint8).reshape(-1, _item_bytes(dataset))
                    needed += int(references[:, :4].copy().view("<u4").sum())
                    if needed > limit:
                        raise NirRefusal(_too_large(needed, limit))


def _too_large(needed: int, limit: int) -> str:
    return (
        f"the values of this NIR file take at least {needed} bytes of memory, above the "
        f"limit of {limit}"
    )


def _about(member: Any, reason: str) -> str:
    return f"{member.name!r} in this NIR file {reason}"


def _datasets(
    handle: h5py.File, members: Sequence[str], indexes: FileIndexes
) -> Iterator[tuple[h5py.Dataset, tuple[int, ...]]]:
    """Yield the datasets below the members with their shapes, each an own part of this file.

    A dataset that states no shape holds no value and is left out.

    The link of a member tells its place in the file. HDF5 would also tell it about the
    member itself, but then measures the indexes of the member, and does not return from
    an index that names itself. The indexes of a member are followed here before HDF5 uses
    them.
    """
    if not indexes.have_an_end(indexes.root):
        raise NirRefusal(_about(handle, _DAMAGED))
    reached: set[int] = set()
    names = [name.encode() for name in members]
    pending: list[tuple[h5py.Group, bytes]] = [
        (handle, name) for name in names if handle.id.links.exists(name)
    ]
    while pending:
        parent, name = pending.pop()
        link = parent.id.links.get_info(name)
        if link.type != h5py.h5l.TYPE_HARD:
            raise NirRefusal(
                _about(
                    parent,
                    f"holds the link {name.decode(errors='backslashreplace')!r}; "
                    "a graph has to hold its own values",
                )
            )
        full_name = h5py.h5i.get_name(parent.id).rstrip(b"/") + b"/" + name
        member = f"{full_name.decode(errors='backslashreplace')!r} in this NIR file"
        if link.u in reached:
            raise NirRefusal(f"{member} is a second name of another member; store it as a copy")
        reached.add(link.u)
        if not indexes.have_an_end(link.u):
            raise NirRefusal(f"{member} {_DAMAGED}")
        if indexes.lie_elsewhere(link.u):
            raise NirRefusal(f"{member} lies in another file; a graph has to hold its own values")
        identifier = h5py.h5o.open(parent.id, name)
        if isinstance(identifier, h5py.h5g.GroupID):
            group = h5py.Group(identifier)
            pending.extend((group, child) for child in _member_names(group))
        elif isinstance(identifier, h5py.h5d.DatasetID):
            dataset = h5py.Dataset(identifier)
            shape = _shape(dataset, member, link.u, indexes)
            if shape is not None:
                yield dataset, shape


def _shape(
    dataset: h5py.Dataset, member: str, place: int, indexes: FileIndexes
) -> tuple[int, ...] | None:
    """Return the shape that a dataset states, or refuse one whose values are not checked here.

    HDF5 reads the fill value as soon as it is asked how the dataset is stored.
    """
    text = _is_text(dataset.dtype)
    if dataset.dtype.hasobject and not text:
        raise NirRefusal(f"{member} holds values of no fixed size; a graph holds numbers and texts")
    if text and indexes.share_fill_value(place):
        raise NirRefusal(
            f"{member} keeps its fill value in a table for the whole file, which is not read here; "
            "write it without shared messages"
        )
    if text and not indexes.hold_fill_value(place):
        raise NirRefusal(f"{member} {_WITHOUT_ITS_TEXTS}")
    shape: tuple[int, ...] | None = dataset.shape
    return shape


def _member_names(group: h5py.Group) -> list[bytes]:
    """Return the names in a group, or refuse them before they take more room than the file."""
    before, file_bytes = len(h5py.h5i.get_name(group.id)) + 1, group.file.id.get_filesize()
    names: dict[bytes, None] = {}
    named, reason = 0, ""

    def look(name: bytes) -> bool | None:
        nonlocal named, reason
        named += len(name)
        if before + len(name) > _LONGEST_PATH_BYTES:
            reason = f"holds a member whose path is longer than {_LONGEST_PATH_BYTES} bytes"
        elif named > file_bytes:
            reason = "states longer names than it has room for"
        elif b"/" in name or name == b".":
            reason = "holds a member whose name is a path"
        elif name in names:
            reason = "names two members of a group alike"
        names[name] = None
        return True if reason else None  # Any value but None ends the walk; h5py loses exceptions.

    # In any other order HDF5 collects all names before it shows the first.
    group.id.links.iterate(look, order=h5py.h5.ITER_NATIVE)
    if reason:
        raise NirRefusal(f"this NIR file {reason}")
    return list(names)


def _is_text(dtype: np.dtype[Any]) -> bool:
    kind = h5py.check_string_dtype(dtype)
    return kind is not None and kind.length is None


def _cells(shape: tuple[int, ...], chunks: tuple[int, ...]) -> int:
    """Return how many chunks the shape of a chunked dataset has room for."""
    return math.prod(-(-length // step) for length, step in zip(shape, chunks, strict=True))


def _item_bytes(dataset: h5py.Dataset) -> int:
    """Return the size of one value in the file, which for a text is that of its reference."""
    if _is_text(dataset.dtype):
        address_bytes: int = dataset.file.id.get_create_plist().get_sizes()[0]
        return address_bytes + _TEXT_LENGTH_AND_PLACE_BYTES
    size: int = dataset.id.get_type().get_size()
    return size


def _stated_bytes(dataset: h5py.Dataset, shape: tuple[int, ...]) -> int:
    """Return the memory that reading a dataset takes, by what the file states about it."""
    text = _is_text(dataset.dtype)
    each = _BYTES_PER_TEXT if text else max(_item_bytes(dataset), _BYTES_PER_NUMBER)
    chunks: tuple[int, ...] | None = dataset.chunks
    if chunks is None:
        return math.prod(shape) * each
    return _cells(shape, chunks) * (math.prod(chunks) * each + _BYTES_PER_CHUNK)


def _plain_blocks(dataset: h5py.Dataset, shape: tuple[int, ...], raw: BinaryIO) -> Iterator[bytes]:
    """Yield the references of texts without chunks; HDF5 itself reads plain numbers in full."""
    expected = math.prod(shape) * _item_bytes(dataset)
    if dataset.id.get_storage_size() < expected:  # HDF5 reads the rest as zeros.
        raise NirRefusal(_about(dataset, "is not stored in full"))
    if not _is_text(dataset.dtype):
        return
    place = dataset.id.get_offset()
    if expected and place is None:
        raise NirRefusal(_about(dataset, "holds texts without a place of their own in the file"))
    raw.seek(place or 0)
    # HDF5 1.10 opens a dataset that lies behind the end of the file. No reference is all ones.
    yield raw.read(expected).ljust(expected, b"\xff")


class _Room:
    """The memory into which the stored blocks of one file are read, one after the other.

    HDF5 writes as many bytes of a block as the index of the dataset states, whatever room
    it was given, but none from behind the end of the file. The memory is therefore as long
    as the file, and it is taken for the first block. An index can also state one block for
    every chunk, so all blocks together may not be longer than the file either.

    Parameters
    ----------
    file_bytes : int
        Length of the file.
    """

    def __init__(self, file_bytes: int) -> None:
        self._file_bytes = file_bytes
        self._stored = 0

    @cached_property
    def _memory(self) -> Any:
        try:
            return np.empty(self._file_bytes, np.uint8)
        except MemoryError as exc:
            raise NirRefusal(
                "this NIR file is longer than the memory that is left to check its chunks"
            ) from exc

    def filtered(self, dataset: h5py.Dataset, corner: tuple[int, ...]) -> tuple[int, Any]:
        """Return the mask of skipped filters and the stored bytes of the chunk at a corner.

        The bytes are valid until the next block is read.
        """
        skipped, block = self._read(dataset, corner)
        self._count(len(block))
        return skipped, block

    def plain(self, dataset: h5py.Dataset, corner: tuple[int, ...], expected: int) -> Any:
        """Return the block of a dataset without filters, or nothing if its length is wrong.

        HDF5 does not tell the length of such a block. The block is read over two marks: it
        has to replace the last byte of the chunk and to leave the byte behind it.
        """
        self._count(expected)
        ends = slice(expected - 1, expected + 1)
        found = []
        for mark in (0, 255):
            self._memory[ends] = mark
            block = self._read(dataset, corner)[1]
            found.append(self._memory[ends].tolist())
        (last, behind), (last_again, behind_again) = found
        return block if last == last_again and behind != behind_again else b""

    def _read(self, dataset: h5py.Dataset, corner: tuple[int, ...]) -> tuple[int, Any]:
        memory = self._memory
        try:
            skipped, block = dataset.id.read_direct_chunk(corner, out=memory)
        except (OSError, RuntimeError, ValueError) as exc:
            raise NirRefusal(
                _about(dataset, "is not stored in full: a chunk of it cannot be read")
            ) from exc
        return skipped, block

    def _count(self, block_bytes: int) -> None:
        self._stored += block_bytes
        if self._stored >= self._file_bytes:
            raise NirRefusal("this NIR file states more stored bytes than it has")


class _Chunks:
    """The stored blocks of a chunked dataset.

    HDF5 takes the length of a block from the file and does not compare it with the room
    of its chunk, so every block is measured here in the form in which HDF5 will use it.
    Each block is looked up by its place in the dataset, as HDF5 does when it reads the
    values: an index can hold more entries than the dataset has chunks, and no end.

    Parameters
    ----------
    dataset : h5py.Dataset
        A dataset that is stored in chunks.
    shape : tuple[int, ...]
        Shape of the dataset.
    chunks : tuple[int, ...]
        Shape of each of its chunks.
    room : _Room
        Memory for the blocks of the file.

    Raises
    ------
    NirRefusal
        If the dataset has another filter than the checked ones.
    """

    def __init__(
        self,
        dataset: h5py.Dataset,
        shape: tuple[int, ...],
        chunks: tuple[int, ...],
        room: _Room,
    ) -> None:
        self._dataset, self._shape, self._chunks, self._room = dataset, shape, chunks, room
        self._expected = math.prod(chunks) * _item_bytes(dataset)
        self._plan = dataset.id.get_create_plist()
        self._filters = [self._plan.get_filter(i)[0] for i in range(self._plan.get_nfilters())]
        known = _TEXT_FILTERS if _is_text(dataset.dtype) else _NUMBER_FILTERS
        if len(known.intersection(self._filters)) != len(self._filters):
            raise NirRefusal(
                _about(dataset, "is stored with a filter that is not read here; write it with gzip")
            )

    def contents(self) -> Iterator[Any]:
        """Yield every block with its filters undone, or refuse one that is not full."""
        cut_blocks_are_filtered = self._cut_blocks_are_filtered()
        sides = zip(self._shape, self._chunks, strict=True)
        for corner in itertools.product(*(range(0, length, step) for length, step in sides)):
            if not self._filters:
                block = self._room.plain(self._dataset, corner, self._expected)
            else:
                skipped, block = self._room.filtered(self._dataset, corner)
                if cut_blocks_are_filtered or not self._is_cut(corner):
                    block = self._unfiltered(block, skipped)
            if len(block) != self._expected:
                raise NirRefusal(
                    _about(self._dataset, "has a stored block that does not fill its chunk")
                )
            yield block

    def _unfiltered(self, block: Any, skipped: int) -> Any:
        for place, code in reversed(list(enumerate(self._filters))):
            if skipped >> place & 1:
                continue
            if code == h5py.h5z.FILTER_FLETCHER32:
                block = block[:-_CHECKSUM_BYTES]
            elif code == h5py.h5z.FILTER_DEFLATE:
                block = _inflated(block, self._expected + _CHECKSUM_BYTES)
        return block

    def _is_cut(self, corner: tuple[int, ...]) -> bool:
        """Return whether a chunk reaches beyond the shape of the dataset."""
        return any(
            place + step > length
            for place, step, length in zip(corner, self._chunks, self._shape, strict=True)
        )

    def _cut_blocks_are_filtered(self) -> bool:
        """Return whether HDF5 applies the filters to a chunk that the shape cuts.

        A file can turn that off, and h5py does not tell. HDF5 is therefore asked to store
        zeros in memory by the same plan: without a filter they stay zeros.
        """
        shape, steps = self._shape, self._chunks
        last = tuple((length - 1) // step * step for length, step in zip(shape, steps, strict=True))
        if not self._filters or 0 in shape or not self._is_cut(last):
            return True
        value = np.zeros((), dtype=f"V{_item_bytes(self._dataset)}")
        plan = self._plan.copy()
        plan.set_fill_value(value)
        with h5py.File("plan", "w", driver="core", backing_store=False) as memory:
            space = h5py.h5s.create_simple(shape, (h5py.h5s.UNLIMITED,) * len(shape))
            kind = h5py.h5t.py_create(value.dtype)
            copy = h5py.h5d.create(memory.id, b"copy", kind, space, plan)
            h5py.Dataset(copy)[tuple(length - 1 for length in shape)] = value
            memory.flush()
            stored: bytes = copy.read_direct_chunk(last)[1]
        return stored != bytes(self._expected)


def _inflated(content: Any, most: int) -> bytes:
    """Return a gzip block, or nothing if it is damaged or longer than the most."""
    try:
        inflated = zlib.decompressobj().decompress(content, most + 1)
    except zlib.error:
        return b""
    return inflated if len(inflated) <= most else b""
