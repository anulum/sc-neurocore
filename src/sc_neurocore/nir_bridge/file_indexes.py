# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — whether the indexes of a NIR file have an end

"""Follow the indexes of an HDF5 file to their end before HDF5 does.

In its oldest layout, which h5py writes unless it is told otherwise, HDF5 finds the members
of a group and the chunks of a dataset through trees. A node of a tree states its level and
names the nodes one level below. HDF5 goes down until it meets level zero, and not every
release compares the levels on its way. :class:`FileIndexes` therefore reads the trees from
the file itself, each node once.

The newer layouts state the depth of an index once and protect it with a checksum. They are
left to HDF5.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import BinaryIO

_NAMES, _CHUNKS = 0, 1
_CHUNKED = 2
#: Messages in the header of an object.
_LAYOUT, _CONTINUATION, _SYMBOL_TABLE = 0x08, 0x10, 0x11
#: Room for the longest superblock and for the longest start of an object header.
_SUPERBLOCK_BYTES, _PREFIX_BYTES = 256, 34


class _DamagedIndex(ValueError):
    """An index names a place where no part of it can be."""


def _number(content: bytes, place: int, width: int) -> int:
    part = content[place : place + width]
    if len(part) < width:
        raise _DamagedIndex
    return int.from_bytes(part, "little")


class FileIndexes:
    """The trees by which HDF5 finds the names and the chunks in one file.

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
        self.root = _number(block, root, self._place_bytes)

    def have_an_end(self, place: int) -> bool:
        """Return whether HDF5 comes to an end in every tree of an object.

        Parameters
        ----------
        place : int
            Place of the header of the object, as the link to the object states it.

        Returns
        -------
        bool
            False if a tree does not go down by one level with every step, if a tree of names
            leads to one node twice, or if the parts of the header and of the trees that were
            looked at are longer together than the file.
        """
        try:
            for kind, key_bytes, root in self._trees(place):
                self._follow(kind, key_bytes, root)
        except _DamagedIndex:
            return False
        return True

    def _read(self, place: int, size: int) -> bytes:
        if self._start + place > self._file_bytes:
            raise _DamagedIndex
        self._raw.seek(self._start + place)
        return self._raw.read(size)

    def _part(self, place: int, size: int) -> bytes:
        """Return a part of the file whose length the file states."""
        if not 0 <= size <= self._left:
            raise _DamagedIndex
        self._left -= size
        return self._read(place, size)

    def _messages(self, place: int) -> Iterator[tuple[int, bytes]]:
        """Yield the kind and the content of every message in the header of an object."""
        start = self._read(place, _PREFIX_BYTES)
        if start.startswith(b"OHDR"):
            flags = _number(start, 5, 1)
            before = 6 + 16 * (flags >> 5 & 1) + 4 * (flags >> 4 & 1)
            width = 1 << (flags & 3)
            blocks = [(place + before + width, _number(start, before, width))]
            kind_bytes, head_bytes = 1, 4 + 2 * (flags >> 2 & 1)
            edge = 4  # A signature before the messages of a further block, a checksum behind.
        else:
            blocks = [(place + 16, _number(start, 8, 4))]
            kind_bytes, head_bytes, edge = 2, 8, 0
        while blocks:
            block_place, size = blocks.pop()
            block, at = self._part(block_place, size), 0
            while size - at >= head_bytes:
                kind = _number(block, at, kind_bytes)
                at, length = at + head_bytes, _number(block, at + kind_bytes, 2)
                content = block[at : at + length]
                at += length
                if kind == _CONTINUATION:
                    next_place = _number(content, 0, self._place_bytes)
                    next_size = _number(content, self._place_bytes, self._length_bytes)
                    blocks.append((next_place + edge, next_size - 2 * edge))
                yield kind, content

    def _trees(self, place: int) -> Iterator[tuple[int, int, int]]:
        """Yield the kind, the length of a key and the root of every tree of an object."""
        for message, content in self._messages(place):
            if message == _SYMBOL_TABLE:
                kind, key_bytes, at = _NAMES, self._length_bytes, 0
            elif message == _LAYOUT:
                version = _number(content, 0, 1)
                form, sides, at = (2, 1, 8) if version < 3 else (1, 2, 3)
                if version > 3 or _number(content, form, 1) != _CHUNKED:
                    continue
                kind, key_bytes = _CHUNKS, 8 + 8 * _number(content, sides, 1)
            else:
                continue
            root = _number(content, at, self._place_bytes)
            if root != (1 << 8 * self._place_bytes) - 1:  # No value was ever stored.
                yield kind, key_bytes, root

    def _follow(self, kind: int, key_bytes: int, root: int) -> None:
        """Visit every node of a tree once."""
        levels: dict[int, int] = {}
        pending: list[tuple[int, int | None]] = [(root, None)]
        while pending:
            place, expected = pending.pop()
            if place not in levels:
                head = self._read(place, 8)
                if not head.startswith(b"TREE") or _number(head, 4, 1) != kind:
                    raise _DamagedIndex
                levels[place] = level = _number(head, 5, 1)
                if level:
                    each = key_bytes + self._place_bytes
                    size = _number(head, 6, 2) * each
                    entries = self._part(place + 8 + 2 * self._place_bytes, size)
                    pending.extend(
                        (_number(entries, at + key_bytes, self._place_bytes), level - 1)
                        for at in range(0, size, each)
                    )
            elif kind == _NAMES:  # HDF5 would go through it once for every way that leads there.
                raise _DamagedIndex
            if expected not in (None, levels[place]):
                raise _DamagedIndex
