# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — whether the indexes of a NIR file have an end

"""Follow the indexes and the heaps of an HDF5 file to their end before HDF5 does.

In its oldest layout, which h5py writes unless it is told otherwise, HDF5 finds the members
of a group and the chunks of a dataset through trees. A node of a tree states its level and
names the nodes one level below. HDF5 goes down until it meets level zero, and not every
release compares the levels on its way. :class:`FileIndexes` therefore reads the trees from
the file itself, each node once.

The names of the oldest layout lie in a heap of their own, whose free parts form a chain. HDF5
goes along the chain and keeps every part in memory, so a part that names itself takes all the
memory of the host. Texts of any layout lie in collections, one after the other with their
lengths. Between two wrong lengths HDF5 goes back and forth without an end, and older releases
also read behind the collection. All of them are read here first.

A dataset can also lie in other files. HDF5 reads the list of those files when it opens the
dataset, and takes memory for as many entries as the list states. :class:`FileIndexes` tells from
the header alone that there is such a list, so that nobody has to open the dataset.

The newer layouts have trees and heaps of another form. :mod:`file_newer_indexes` compares them
with what HDF5 writes.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any, BinaryIO

import numpy as np

from sc_neurocore.nir_bridge.file_newer_indexes import DamagedIndex, NewerIndexes, read_number

_NAMES, _CHUNKS = 0, 1
_CHUNKED, _VIRTUAL = 2, 3
#: Messages in the header of an object.
_MANY_MEMBERS, _OLD_FILL, _FILL, _OTHER_FILES = 0x02, 0x04, 0x05, 0x07
_LAYOUT, _CONTINUATION, _SYMBOL_TABLE, _MANY_ATTRIBUTES = 0x08, 0x10, 0x11, 0x15
#: Flag of a message whose content stands in a table for the whole file.
_SHARED = 0x02
#: Where the chain of the free parts of a heap ends: no part starts at an odd place.
_LAST_FREE = 1
#: HDF5 makes no shorter collection, and reads as much before it knows the length.
_SHORTEST_COLLECTION_BYTES = 4096
#: Room for the longest superblock and for the longest start of an object header.
_SUPERBLOCK_BYTES, _PREFIX_BYTES = 256, 34


def _aligned(size: int) -> int:
    """Return the room that HDF5 takes for a part of a collection."""
    return -(-size // 8) * 8


class FileIndexes:
    """The trees by which HDF5 finds the names and the chunks in one file, and its heaps.

    Places are counted as in the file, from its superblock.

    Parameters
    ----------
    raw : BinaryIO
        The file, which HDF5 was able to open.
    start : int
        Place of the superblock, which is the length of the user block.

    Attributes
    ----------
    root : int
        Place of the root group.
    """

    root: int

    def __init__(self, raw: BinaryIO, start: int) -> None:
        self._raw, self._start = raw, start
        self._file_bytes = self._left = raw.seek(0, os.SEEK_END)
        block = self._read(0, _SUPERBLOCK_BYTES)
        version = block[8]
        if version < 2:
            self._place_bytes, self._length_bytes = block[13], block[14]
            # The entry of the root starts with a number as long as a length, not as a place.
            root = 24 + 4 * version + 4 * self._place_bytes + self._length_bytes
        else:
            self._place_bytes, self._length_bytes = block[9], block[10]
            root = 12 + 3 * self._place_bytes
        self.root = read_number(block, root, self._place_bytes)
        self._newer = NewerIndexes(self._part, self._place_bytes, self._length_bytes)
        self._fill_values: dict[int, list[bytes]] = {}
        self._sharing: set[int] = set()
        self._elsewhere: set[int] = set()
        self._collections: dict[int, tuple[Any, Any]] = {}

    def have_an_end(self, place: int) -> bool:
        """Return whether HDF5 comes to an end in every tree and heap of names of an object.

        Parameters
        ----------
        place : int
            Place of the header of the object, as the link to the object states it.

        Returns
        -------
        bool
            False if a tree does not go down by one level with every step, if a tree of names
            leads to one node twice, if a free part of a heap reaches beyond the heap or is named
            twice, or if the parts of the header and of the trees that were looked at are longer
            together than the file.
        """
        try:
            for message, flags, content in self._messages(place):
                if message in (_OLD_FILL, _FILL):
                    self._note_fill_value(place, message, flags, content)
                elif message == _OTHER_FILES:
                    self._elsewhere.add(place)
                elif message == _SYMBOL_TABLE:
                    self._follow_free_parts(
                        read_number(content, self._place_bytes, self._place_bytes)
                    )
                    self._follow(
                        _NAMES, self._length_bytes, read_number(content, 0, self._place_bytes)
                    )
                elif message == _LAYOUT:
                    self._follow_chunks(place, content)
                elif message == _MANY_MEMBERS:
                    self._newer.follow_members(content)
                elif message == _MANY_ATTRIBUTES:
                    self._newer.follow_attributes(content)
        except DamagedIndex:
            return False
        return True

    def lie_elsewhere(self, place: int) -> bool:
        """Return whether the header of an object says that its values lie in other files.

        Parameters
        ----------
        place : int
            Place of the header of the object, for which :meth:`have_an_end` was true.

        Returns
        -------
        bool
            True for a virtual dataset, also for one without a source, and for external storage.
        """
        return place in self._elsewhere

    def share_fill_value(self, place: int) -> bool:
        """Return whether the fill value of a dataset stands in a table for the whole file.

        Parameters
        ----------
        place : int
            Place of the header of a dataset, for which :meth:`have_an_end` was true.

        Returns
        -------
        bool
            True if the header only tells where the fill value is. It is not looked for there.
        """
        return place in self._sharing

    def hold_fill_value(self, place: int) -> bool:
        """Return whether the file holds the text that fills a dataset where nothing was stored.

        HDF5 reads that text as soon as it is asked how the dataset is stored.

        Parameters
        ----------
        place : int
            Place of the header of a dataset of texts, for which :meth:`have_an_end` was true
            and :meth:`share_fill_value` was not.

        Returns
        -------
        bool
            True also for a dataset without such a text. A header can state the text twice, for
            older and for newer releases; then the file has to hold both.
        """
        return all(self.hold(value) for value in self._fill_values.get(place, ()))

    def hold(self, references: Any) -> bool:
        """Return whether the file holds the texts that a stored block refers to.

        Parameters
        ----------
        references : Any
            Bytes of the block. For each text it has the length, the place of a collection and
            the number of the text in that collection.

        Returns
        -------
        bool
            False if a reference is cut off, if a collection is damaged, or if a collection does
            not have the text in the stated length.
        """
        width = self._place_bytes
        each = 4 + width + 4
        content = np.frombuffer(references, np.uint8)
        if len(content) % each or not len(content):
            return not len(content)
        rows = content.reshape(-1, each)
        lengths = rows[:, :4].copy().view("<u4").ravel()
        numbers = rows[:, 4 + width :].copy().view("<u4").ravel()
        places, group = np.unique(rows[:, 4 : 4 + width], axis=0, return_inverse=True)
        order = np.argsort(group.ravel(), kind="stable")
        ends = np.cumsum(np.bincount(group.ravel(), minlength=len(places)))
        try:
            for place, chosen in zip(places, np.split(order, ends[:-1]), strict=True):
                stated, wanted = lengths[chosen], numbers[chosen]
                where = int.from_bytes(place.tobytes(), "little")
                if where == 0:  # An empty text may have no place.
                    if stated.any():
                        return False
                    continue
                known, sizes = self._texts(where)
                at = np.searchsorted(known, wanted)
                if (at == len(known)).any() or (known[at] != wanted).any():
                    return False
                if (sizes[at] != stated).any():
                    return False
        except DamagedIndex:
            return False
        return True

    def _read(self, place: int, size: int) -> bytes:
        if self._start + place > self._file_bytes:
            raise DamagedIndex
        self._raw.seek(self._start + place)
        return self._raw.read(size)

    def _part(self, place: int, size: int) -> bytes:
        """Return a part of the file whose length the file states."""
        if not 0 <= size <= self._left:
            raise DamagedIndex
        self._left -= size
        return self._read(place, size)

    def _messages(self, place: int) -> Iterator[tuple[int, int, bytes]]:
        """Yield kind, flags and content of every message in the header of an object."""
        start = self._read(place, _PREFIX_BYTES)
        if start.startswith(b"OHDR"):
            flags = read_number(start, 5, 1)
            before = 6 + 16 * (flags >> 5 & 1) + 4 * (flags >> 4 & 1)
            width = 1 << (flags & 3)
            blocks = [(place + before + width, read_number(start, before, width))]
            kind_bytes, head_bytes = 1, 4 + 2 * (flags >> 2 & 1)
            edge = 4  # A signature before the messages of a further block, a checksum behind.
        else:
            blocks = [(place + 16, read_number(start, 8, 4))]
            kind_bytes, head_bytes, edge = 2, 8, 0
        while blocks:
            block_place, size = blocks.pop()
            block, at = self._part(block_place, size), 0
            while size - at >= head_bytes:
                kind = read_number(block, at, kind_bytes)
                flags = read_number(block, at + kind_bytes + 2, 1)
                at, length = at + head_bytes, read_number(block, at + kind_bytes, 2)
                content = block[at : at + length]
                at += length
                if kind == _CONTINUATION:
                    next_place = read_number(content, 0, self._place_bytes)
                    next_size = read_number(content, self._place_bytes, self._length_bytes)
                    blocks.append((next_place + edge, next_size - 2 * edge))
                yield kind, flags, content

    def _note_fill_value(self, place: int, message: int, flags: int, content: bytes) -> None:
        """Keep the bytes of a fill value, or note that they are not in the header."""
        if flags & _SHARED:
            self._sharing.add(place)
            return
        at = 0
        if message == _FILL:
            if read_number(content, 0, 1) > 2:
                stated, at = read_number(content, 1, 1) & 0x20, 2
            else:
                stated, at = read_number(content, 3, 1), 4
            if not stated:
                return
        size = read_number(content, at, 4)
        value = content[at + 4 : at + 4 + size]
        if len(value) < size:
            raise DamagedIndex
        self._fill_values.setdefault(place, []).append(value)

    def _follow_free_parts(self, place: int) -> None:
        """Visit every free part of a heap of names once."""
        numbers = self._length_bytes
        head = self._read(place, 8 + 2 * numbers + self._place_bytes)
        if not head.startswith(b"HEAP"):
            raise DamagedIndex
        size, free = read_number(head, 8, numbers), read_number(head, 8 + numbers, numbers)
        segment = self._part(read_number(head, 8 + 2 * numbers, self._place_bytes), size)
        if len(segment) < size:
            raise DamagedIndex
        reached: set[int] = set()
        while free != _LAST_FREE:
            if free in reached or read_number(segment, free + numbers, numbers) > size - free:
                raise DamagedIndex
            reached.add(free)
            free = read_number(segment, free, numbers)

    def _texts(self, place: int) -> tuple[Any, Any]:
        """Return the numbers of the texts in a collection, in order, and their lengths."""
        if place in self._collections:
            return self._collections[place]
        head = self._read(place, 8 + self._length_bytes)
        size = read_number(head, 8, self._length_bytes)
        if head[:5] != b"GCOL\x01" or size < _SHORTEST_COLLECTION_BYTES:
            raise DamagedIndex
        block = self._part(place, size)
        if len(block) < size:
            raise DamagedIndex
        head_bytes = _aligned(8 + self._length_bytes)
        at, texts = head_bytes, dict[int, int]()
        while size - at >= head_bytes:
            number = read_number(block, at, 2)
            length = read_number(block, at + 8, self._length_bytes)
            # The part without a number is free, and its length includes its own head.
            room = head_bytes + _aligned(length) if number else length
            if number in texts or not head_bytes <= room <= size - at:
                raise DamagedIndex
            texts[number] = length
            at += room
        # A rest that is too short for a head is the free part, of which there is only one.
        if at < size and 0 in texts:
            raise DamagedIndex
        texts.pop(0, None)
        known = np.array(sorted(texts), dtype=np.uint16)
        lengths = np.array([texts[number] for number in sorted(texts)], dtype=np.uint64)
        self._collections[place] = known, lengths
        return known, lengths

    def _follow_chunks(self, place: int, content: bytes) -> None:
        """Visit the tree of the chunks that a layout names, or note that it names other files."""
        version = read_number(content, 0, 1)
        form, sides, at = (2, 1, 8) if version < 3 else (1, 2, 3)
        kind = read_number(content, form, 1)
        if kind == _VIRTUAL:
            self._elsewhere.add(place)
        if kind != _CHUNKED:
            return
        if version > 3:
            self._newer.follow_chunks(content)
            return
        self._follow(
            _CHUNKS,
            8 + 8 * read_number(content, sides, 1),
            read_number(content, at, self._place_bytes),
        )

    def _follow(self, kind: int, key_bytes: int, root: int) -> None:
        """Visit every node of a tree once."""
        if root == (1 << 8 * self._place_bytes) - 1:  # No value was ever stored.
            return
        levels: dict[int, int] = {}
        pending: list[tuple[int, int | None]] = [(root, None)]
        while pending:
            place, expected = pending.pop()
            if place not in levels:
                head = self._read(place, 8)
                if not head.startswith(b"TREE") or read_number(head, 4, 1) != kind:
                    raise DamagedIndex
                levels[place] = level = read_number(head, 5, 1)
                if level:
                    each = key_bytes + self._place_bytes
                    size = read_number(head, 6, 2) * each
                    entries = self._part(place + 8 + 2 * self._place_bytes, size)
                    pending.extend(
                        (read_number(entries, at + key_bytes, self._place_bytes), level - 1)
                        for at in range(0, size, each)
                    )
            elif kind == _NAMES:  # HDF5 would go through it once for every way that leads there.
                raise DamagedIndex
            if expected not in (None, levels[place]):
                raise DamagedIndex
