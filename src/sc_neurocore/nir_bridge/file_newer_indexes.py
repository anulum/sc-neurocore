# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — whether the newer indexes of a NIR file are as HDF5 writes them

"""Compare the trees and heaps of the newer HDF5 layouts with what HDF5 writes.

A group with many members, an object with many attributes and a dataset that grows on two sides
have a tree of the second version. Its header states the length of a node and of a record, and
how deep the tree is. HDF5 divides by the first two and takes memory for the third before it
looks at a node. The names and the attributes themselves lie in a heap, whose header states the
sizes from which HDF5 works out where each block starts.

The checksum in such a header shows an accident. It shows no intent, because whoever changes a
header can count the checksum again. HDF5 writes the same sizes into every file, though, and the
depth follows from the number of the records. :class:`NewerIndexes` accepts only these.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

#: Kinds of trees: large values of a heap by number or by place, each also filtered; names and
#: order of members; names and order of attributes; chunks, plain and filtered.
_LARGE = (1, 2, 3, 4)
_MEMBER_NAMES, _MEMBER_ORDER = 5, 6
_ATTRIBUTE_NAMES, _ATTRIBUTE_ORDER = 8, 9
_PLAIN_CHUNKS, _FILTERED_CHUNKS = 10, 11
#: A node of a tree is split when it is full and joined with another when it is 40 % full.
_SPLIT_AND_JOIN = bytes((100, 40))
_NODE_BYTES, _CHUNK_NODE_BYTES = 512, 2048
#: Signature, version and kind before the records of a node, and the checksum behind them.
_FRAME_BYTES = 10
#: Length of a reference, shortest block and number of bits of a place in the two sorts of heap.
_MEMBER_HEAP, _ATTRIBUTE_HEAP = (7, 512, 32), (8, 1024, 40)
_HEAP_WIDTH, _LARGEST_BLOCK, _LARGEST_SHARED = 4, 65536, 4096
#: The way to find a chunk that is a tree of the second version.
_BY_TREE = 5
#: Flags of the messages that name the indexes of members and attributes.
_ORDER_IS_KEPT, _ORDER_IS_INDEXED = 1, 2


class DamagedIndex(ValueError):
    """An index or a heap names a place where no part of it can be."""


def read_number(content: bytes, place: int, width: int) -> int:
    """Return a number that stands in a part of a file.

    Parameters
    ----------
    content : bytes
        Part of the file.
    place : int
        Where the number starts in it.
    width : int
        How many bytes the number has.

    Returns
    -------
    int
        The number.

    Raises
    ------
    DamagedIndex
        The part ends before the number does.
    """
    part = content[place : place + width]
    if len(part) < width:
        raise DamagedIndex
    return int.from_bytes(part, "little")


def _bytes_for(most: int) -> int:
    """Return how many bytes HDF5 takes for a number that is at most ``most``."""
    return (most.bit_length() - 1) // 8 + 1


class NewerIndexes:
    """The indexes of the newer layouts in one file.

    Parameters
    ----------
    part : Callable[[int, int], bytes]
        Returns the bytes at a place in a length, and raises :class:`DamagedIndex` when the parts
        that were asked for are longer together than the file.
    place_bytes : int
        Length of the number of a place in the file.
    length_bytes : int
        Length of the number that states a length.
    """

    def __init__(
        self, part: Callable[[int, int], bytes], place_bytes: int, length_bytes: int
    ) -> None:
        self._part, self._place_bytes, self._length_bytes = part, place_bytes, length_bytes
        self._nowhere = (1 << 8 * place_bytes) - 1

    def follow_members(self, message: bytes) -> None:
        """Compare the indexes of a group with many members.

        Parameters
        ----------
        message : bytes
            Content of the message that names them.
        """
        records = {_MEMBER_NAMES: 11, _MEMBER_ORDER: 15}
        self._follow_named(message, 8, _MEMBER_HEAP, records)

    def follow_attributes(self, message: bytes) -> None:
        """Compare the indexes of an object with many attributes.

        Parameters
        ----------
        message : bytes
            Content of the message that names them.
        """
        records = {_ATTRIBUTE_NAMES: 17, _ATTRIBUTE_ORDER: 13}
        self._follow_named(message, 2, _ATTRIBUTE_HEAP, records)

    def follow_chunks(self, layout: bytes) -> None:
        """Compare the tree of the chunks of a dataset, if it has such a tree.

        Parameters
        ----------
        layout : bytes
            Content of the message that tells how a dataset in chunks is stored.

        Raises
        ------
        DamagedIndex
            The message states other sizes than HDF5 writes.
        """
        sides, width = read_number(layout, 3, 1), read_number(layout, 4, 1)
        at = 5 + sides * width
        if read_number(layout, at, 1) != _BY_TREE:
            return
        if layout[at + 1 : at + 7] != _CHUNK_NODE_BYTES.to_bytes(4, "little") + _SPLIT_AND_JOIN:
            raise DamagedIndex
        # The sides that are stated include one for the bytes of a value.
        plain = self._place_bytes + 8 * (sides - 1)
        records: dict[int, Sequence[int]] = {
            _PLAIN_CHUNKS: (plain,),
            _FILTERED_CHUNKS: range(plain + 5, plain + 13),
        }
        self._follow_tree(
            read_number(layout, at + 7, self._place_bytes), _CHUNK_NODE_BYTES, records
        )

    def _follow_named(
        self, message: bytes, order_bytes: int, heap: tuple[int, int, int], records: dict[int, int]
    ) -> None:
        """Compare a heap and the one or two trees that lead into it."""
        flags = read_number(message, 1, 1)
        at = 2 + order_bytes * (flags & _ORDER_IS_KEPT)
        self._compare_heap(read_number(message, at, self._place_bytes), *heap)
        trees = list(records.items())[: 2 if flags & _ORDER_IS_INDEXED else 1]
        for nth, (kind, size) in enumerate(trees, 1):
            place = read_number(message, at + nth * self._place_bytes, self._place_bytes)
            self._follow_tree(place, _NODE_BYTES, {kind: (size,)})

    def _compare_heap(self, place: int, reference: int, shortest: int, bits: int) -> None:
        """Compare the header of a heap with the one that HDF5 writes."""
        if place == self._nowhere:  # The header holds the few members or attributes.
            return
        places, lengths = self._place_bytes, self._length_bytes
        head = self._part(place, 22 + 12 * lengths + 3 * places)
        fixed = b"FRHP\0" + reference.to_bytes(2, "little") + b"\0\0"
        if not head.startswith(fixed) or read_number(head, 10, 4) != _LARGEST_SHARED:
            raise DamagedIndex
        spaces = 14 + 2 * lengths + 2 * places
        room, taken, next_block = (
            read_number(head, spaces + n * lengths, lengths) for n in range(3)
        )
        table = spaces + 8 * lengths
        rows = read_number(head, table + 6 + 2 * lengths + places, 2)
        sizes = (read_number(head, table, 2), read_number(head, table + 2, lengths))
        limits = (
            read_number(head, table + 2 + lengths, lengths),
            read_number(head, table + 2 + 2 * lengths, 2),
            read_number(head, table + 4 + 2 * lengths, 2),
        )
        if sizes != (_HEAP_WIDTH, shortest) or limits != (_LARGEST_BLOCK, bits, 1):
            raise DamagedIndex
        # Two rows of the shortest blocks, and from there each row has blocks of twice the length.
        most_rows = bits - (_HEAP_WIDTH * shortest).bit_length() + 2
        whole = (_HEAP_WIDTH * shortest << rows) // 2 if rows else shortest
        if rows > most_rows or room not in (whole, 0) or max(taken, next_block) > room:
            raise DamagedIndex
        large = read_number(head, 14 + lengths, places)
        records = {
            kind: (size,)
            for kind, size in zip(
                _LARGE,
                (
                    places + 2 * lengths,
                    places + 3 * lengths + 4,
                    places + lengths,
                    places + 2 * lengths + 4,
                ),
                strict=True,
            )
        }
        self._follow_tree(large, _NODE_BYTES, records)

    def _follow_tree(
        self, place: int, node_bytes: int, records: Mapping[int, Sequence[int]]
    ) -> None:
        """Compare the header of a tree and visit every node above the lowest level."""
        if place == self._nowhere:
            return
        places = self._place_bytes
        head = self._part(place, 22 + places + self._length_bytes)
        kind, record = read_number(head, 5, 1), read_number(head, 10, 2)
        if (
            head[:5] != b"BTHD\0"
            or read_number(head, 6, 4) != node_bytes
            or record not in records.get(kind, ())
            or head[14:16] != _SPLIT_AND_JOIN
        ):
            raise DamagedIndex
        depth, root = read_number(head, 12, 2), read_number(head, 16, places)
        held = read_number(head, 16 + places, 2)
        total = read_number(head, 18 + places, self._length_bytes)
        # No node is empty but the root of an empty tree, and a node has one part more than records.
        if held > total or (depth and total >> depth == 0):
            raise DamagedIndex
        levels = _Levels(node_bytes, record, places, depth)
        if total and self._records(kind, record, levels, (root, held, depth)) != total:
            raise DamagedIndex

    def _records(self, kind: int, record: int, levels: _Levels, node: tuple[int, int, int]) -> int:
        """Return how many records a node and all below it have, from their own statements."""
        place, held, level = node
        if not 0 < held <= levels.most[level]:
            raise DamagedIndex
        if not level:
            return held
        block = self._part(place, levels.node_bytes)
        if block[:6] != b"BTIN\0" + bytes((kind,)):
            raise DamagedIndex
        total, each, places = held, levels.link_bytes[level], self._place_bytes
        first = 6 + held * record
        for at in range(first, first + (held + 1) * each, each):
            below = read_number(block, at + places, levels.count_bytes)
            whole = self._records(
                kind, record, levels, (read_number(block, at, places), below, level - 1)
            )
            # Above the second level a link also states the records of all that is below it.
            stated = each - places - levels.count_bytes
            if stated and read_number(block, at + each - stated, stated) != whole:
                raise DamagedIndex
            total += whole
        return total


class _Levels:
    """How many records fit into the nodes of a tree, from the lowest level up.

    Parameters
    ----------
    node_bytes : int
        Length of a node.
    record : int
        Length of a record.
    place_bytes : int
        Length of the number of a place in the file.
    depth : int
        How many levels are above the lowest one.

    Attributes
    ----------
    node_bytes : int
        Length of a node.
    most : list[int]
        The largest number of records of a node on each level.
    count_bytes : int
        Length of the number of records that a node states for each part below it.
    link_bytes : list[int]
        Length of all that a node states for each part below it.
    """

    node_bytes: int
    most: list[int]
    count_bytes: int
    link_bytes: list[int]

    def __init__(self, node_bytes: int, record: int, place_bytes: int, depth: int) -> None:
        self.node_bytes = node_bytes
        room = node_bytes - _FRAME_BYTES
        self.most = [room // record]
        self.count_bytes = _bytes_for(self.most[0])
        self.link_bytes = [0]
        below, whole = 0, self.most[0]
        for _ in range(depth):
            link = place_bytes + self.count_bytes + below
            most = (room - link) // (record + link)
            self.link_bytes.append(link)
            self.most.append(most)
            whole = (most + 1) * whole + most
            below = _bytes_for(whole)
