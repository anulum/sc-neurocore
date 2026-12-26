# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — indexes of a NIR file without an end

"""Read NIR files in every layout that HDF5 gives its indexes, whole and damaged."""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest

from sc_neurocore.nir_bridge import from_nir
from sc_neurocore.nir_bridge.file_admission import admit_nir_file
from sc_neurocore.nir_bridge.file_indexes import FileIndexes
from sc_neurocore.nir_bridge.refusals import NirRefusal
from tests.nir_file_support import write_graph

NAMES, CHUNKS = 0, 1
DAMAGED = "in this NIR file has a damaged index$"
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


def _write(path: Path, layout: Layout) -> Path:
    """Write the graph with 300 further members and a dataset of 200 chunks in one layout."""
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


@dataclass(frozen=True)
class Node:
    """A node of a tree in the bytes of a file.

    Attributes
    ----------
    place : int
        Where it starts in the file.
    level : int
        How many levels are below it.
    children : tuple[int, ...]
        Where it names the parts below it.
    """

    place: int
    level: int
    children: tuple[int, ...]


def _nodes(content: bytes, kind: int, layout: Layout) -> Iterator[Node]:
    """Yield the nodes of one kind that name at least one part below them."""
    width = layout.place_bytes
    key_bytes = layout.length_bytes if kind == NAMES else 24
    place = content.find(b"TREE")
    while place >= 0:
        found, level, entries = struct.unpack_from("<BBH", content, place + 4)
        first = place + 8 + 2 * width + key_bytes
        if (found, bool(entries)) == (kind, True):
            children = tuple(first + number * (key_bytes + width) for number in range(entries))
            yield Node(place, level, children)
        place = content.find(b"TREE", place + 1)


def _with(content: bytes, *changes: tuple[int, bytes]) -> bytes:
    changed = bytearray(content)
    for place, value in changes:
        changed[place : place + len(value)] = value
    return bytes(changed)


@pytest.mark.parametrize("layout", LAYOUTS.values(), ids=LAYOUTS)
def test_a_whole_file_is_read_in_every_layout(tmp_path: Path, layout: Layout) -> None:
    """The check knows the superblocks, the headers and the trees that HDF5 writes."""
    path = _write(tmp_path / "graph.nir", layout)
    content = path.read_bytes()
    levels = {
        kind: {node.level for node in _nodes(content, kind, layout)} for kind in (NAMES, CHUNKS)
    }
    if layout.oldest == NEWEST:
        assert levels == {NAMES: set(), CHUNKS: set()}
    else:
        assert levels[CHUNKS] == {0, 1}
        # A group that stores the order of its members keeps their names in the newer way.
        first = {0} if layout.tracked else {0, 1}
        assert levels[NAMES] == (first if layout.oldest == FIRST else set())
    network = from_nir(path)
    np.testing.assert_array_equal(network.nodes["w"].weight, np.full((2, 2), 0.5))


@pytest.mark.parametrize(
    "name",
    [
        "first",
        "short numbers",
        "short places",
        "short lengths",
        "user block",
        "first tracked",
        "second",
        "second short places",
        "second tracked",
    ],
)
@pytest.mark.parametrize("kind", [NAMES, CHUNKS], ids=["names", "chunks"])
def test_a_node_that_names_itself_is_refused(tmp_path: Path, name: str, kind: int) -> None:
    """Whichever node of whichever tree it is, the file is refused before HDF5 goes there."""
    layout = LAYOUTS[name]
    path = _write(tmp_path / "graph.nir", layout)
    content = path.read_bytes()
    nodes = list(_nodes(content, kind, layout))
    assert bool(nodes) == (kind == CHUNKS or layout.oldest == FIRST)
    refusals = set()
    for node in nodes:
        itself = (node.place - layout.user_block).to_bytes(layout.place_bytes, "little")
        level = max(node.level, 1).to_bytes(1, "little")
        path.write_bytes(
            _with(content, (node.place + 5, level), *((child, itself) for child in node.children))
        )
        with pytest.raises(NirRefusal, match=DAMAGED) as refusal:
            from_nir(path)
        refusals.add(str(refusal.value))
    if nodes and kind == NAMES:
        # A group that stores the order of its members, as all but the root do then, has no tree.
        members = ["/"] if layout.tracked else ["/", "/node"]
        assert {f"{name!r} {DAMAGED[:-1]}" for name in members} <= refusals


def _upper(content: bytes, kind: int) -> Node:
    """Return the node above the lowest level of the largest tree of one kind."""
    return max(_nodes(content, kind, LAYOUTS["first"]), key=lambda n: (n.level, len(n.children)))


@pytest.mark.parametrize("kind", [NAMES, CHUNKS], ids=["names", "chunks"])
def test_a_tree_goes_down_by_one_level_with_every_step(tmp_path: Path, kind: int) -> None:
    """A level that is left out, another kind of tree and a place outside the file are refused."""
    path = _write(tmp_path / "graph.nir", LAYOUTS["first"])
    content = path.read_bytes()
    upper = _upper(content, kind)
    other = _upper(content, 1 - kind)
    below = struct.unpack_from("<Q", content, upper.children[0])[0]
    for damage in (
        (upper.place + 5, b"\x02"),
        (upper.place + 4, bytes([1 - kind])),
        (upper.place, b"tree"),
        (below + 5, b"\x01"),
        (upper.children[0], struct.pack("<Q", other.place)),
        (upper.children[0], struct.pack("<Q", len(content))),
        (upper.children[0], struct.pack("<Q", len(content) + 1)),
        (upper.children[0], struct.pack("<Q", 2**64 - 1)),
    ):
        path.write_bytes(_with(content, damage))
        with pytest.raises(NirRefusal, match=DAMAGED):
            from_nir(path)


def test_a_name_is_reached_in_one_way(tmp_path: Path) -> None:
    """HDF5 walks over the names, so levels that name one node many times multiply the walk."""
    path = _write(tmp_path / "graph.nir", LAYOUTS["first"])
    content = path.read_bytes()
    names, chunks = _upper(content, NAMES), _upper(content, CHUNKS)
    first = content[names.children[0] : names.children[0] + 8]
    path.write_bytes(_with(content, (names.children[1], first)))
    with pytest.raises(NirRefusal, match=f"'/node/metadata' {DAMAGED}"):
        from_nir(path)
    first = content[chunks.children[0] : chunks.children[0] + 8]
    path.write_bytes(_with(content, (chunks.children[1], first)))
    with pytest.raises(NirRefusal, match="'/node/metadata/many' in this NIR file is not stored in"):
        from_nir(path)


@pytest.mark.parametrize("name", ["first", "short numbers", "short places", "short lengths"])
def test_the_root_is_followed_before_a_member_is_looked_up(tmp_path: Path, name: str) -> None:
    """The names of the root lie in a tree as well."""
    layout = LAYOUTS[name]
    path = _write(tmp_path / "graph.nir", layout)
    content = path.read_bytes()
    root = min(_nodes(content, NAMES, layout), key=lambda node: node.place)
    itself = root.place.to_bytes(layout.place_bytes, "little")
    path.write_bytes(
        _with(content, (root.place + 5, b"\x01"), *((child, itself) for child in root.children))
    )
    with pytest.raises(NirRefusal, match=f"^'/' {DAMAGED}"):
        admit_nir_file(path, members=("version",))


@pytest.mark.parametrize("name", ["first", "short places"])
def test_a_dataset_without_a_stored_chunk_has_no_tree(tmp_path: Path, name: str) -> None:
    """HDF5 names no place for a tree that it never made; the missing values are refused."""
    path = _write(tmp_path / "graph.nir", LAYOUTS[name])
    with h5py.File(path, "a") as handle:
        handle.create_dataset("node/metadata/none", shape=(4,), dtype="f8", chunks=(2,))
        place = handle["node/metadata/none"].id
        place = h5py.h5o.get_info(place).addr
    with path.open("rb") as raw:
        assert FileIndexes(raw, 0).have_an_end(place)
    with pytest.raises(NirRefusal, match="'/node/metadata/none' in this NIR file is not stored in"):
        from_nir(path)


def _header(path: Path, name: str) -> int:
    with h5py.File(path, "r") as handle:
        place: int = h5py.h5o.get_info(handle[name].id).addr
        return place


def _further_block(content: bytes, header: int) -> int:
    """Return where the first header message is that names a further block of messages."""
    at, end = header + 16, header + 16 + struct.unpack_from("<I", content, header + 8)[0]
    while at < end:
        kind, length = struct.unpack_from("<HH", content, at)
        if kind == 0x10:
            return at + 8
        at += 8 + length
    raise AssertionError("the header has one block only")


def test_a_header_without_an_end_is_refused(tmp_path: Path) -> None:
    """A block of a header that names itself, or more than the file has, ends the check."""
    path = _write(tmp_path / "graph.nir", LAYOUTS["first"])
    content = path.read_bytes()
    header = _header(path, MANY)
    further = _further_block(content, header)
    size = struct.unpack_from("<I", content, header + 8)[0]
    for block in (
        struct.pack("<QQ", header + 16, size),
        struct.pack("<QQ", header + 16, len(content)),
        struct.pack("<QQ", len(content) + 1, 16),
        struct.pack("<QQ", len(content) - 8, 16),
    ):
        path.write_bytes(_with(content, (further, block)))
        with path.open("rb") as raw:
            assert not FileIndexes(raw, 0).have_an_end(header)
    path.write_bytes(_with(content, (header + 8, struct.pack("<I", size + (1 << 24)))))
    with path.open("rb") as raw:
        assert not FileIndexes(raw, 0).have_an_end(header)


def test_a_further_block_of_a_newer_header_holds_its_own_frame(tmp_path: Path) -> None:
    """Such a block starts with a signature and ends with a checksum, together eight bytes."""
    path = _write(tmp_path / "graph.nir", LAYOUTS["second short places"])
    content = path.read_bytes()
    header = _header(path, MANY)
    message = b"\x10" + struct.pack("<HB", 12, 0)  # Its kind, its length and no flag.
    at = content.index(message, header) + len(message)
    place, size = struct.unpack_from("<IQ", content, at)
    assert content[place : place + 4] == b"OCHK"
    for stated, whole in ((size, True), (8, True), (7, False), (0, False)):
        path.write_bytes(_with(content, (at + 4, struct.pack("<Q", stated))))
        with path.open("rb") as raw:
            assert FileIndexes(raw, 0).have_an_end(header) == whole
    itself = message + struct.pack("<IQ", place, size)
    path.write_bytes(_with(content, (place + 4, itself)))
    with path.open("rb") as raw:
        assert not FileIndexes(raw, 0).have_an_end(header)


@pytest.mark.parametrize("name", ["short places", "short lengths"])
def test_a_further_block_is_stated_by_a_place_and_a_length(tmp_path: Path, name: str) -> None:
    """The two numbers have widths of their own, and the bytes behind them mean nothing."""
    layout = LAYOUTS[name]
    path = _write(tmp_path / "graph.nir", layout)
    content = path.read_bytes()
    behind = _further_block(content, _header(path, MANY)) + layout.place_bytes + layout.length_bytes
    path.write_bytes(_with(content, (behind, b"\xff" * 4)))
    np.testing.assert_array_equal(from_nir(path).nodes["w"].weight, np.full((2, 2), 0.5))
    path.write_bytes(_with(content, (behind - 1, b"\x80")))
    with pytest.raises(NirRefusal, match=f"'/node/metadata/many' {DAMAGED}"):
        from_nir(path)


def test_a_superblock_with_the_size_of_its_chunk_trees_is_understood(tmp_path: Path) -> None:
    """The second version of the superblock is four bytes longer than the first."""
    path = _write(tmp_path / "graph.nir", LAYOUTS["first"])
    content = path.read_bytes()
    places, root = content[24:56], content[56:72]
    # Without a cached tree the last 16 bytes of the entry of the root mean nothing, so the
    # header of the root behind the superblock can stay where it is.
    longer = struct.pack("<HH", 32, 0) + places + root + bytes(12)
    path.write_bytes(_with(content, (8, b"\x01"), (24, longer)))
    np.testing.assert_array_equal(from_nir(path).nodes["w"].weight, np.full((2, 2), 0.5))
    with path.open("rb") as raw:
        assert FileIndexes(raw, 0).root == struct.unpack_from("<Q", root, 8)[0]


def _in_the_first_form(content: bytes, header: int, layout_version: int) -> bytes:
    """Rewrite how a dataset states its layout, in place of its time of change.

    The old form is eight bytes longer, which is what the message of the time leaves.
    """
    at, messages = header + 16, []
    size = struct.unpack_from("<I", content, header + 8)[0]
    end = at + size
    while at < end:
        kind, length = struct.unpack_from("<HH", content, at)
        messages.append((kind, content[at : at + 8 + length]))
        at += 8 + length
    changed = []
    for kind, message in messages:
        if kind == 0x08:
            version, form, sides = struct.unpack_from("<BBB", message, 8)
            assert (version, form) == (3, 2)
            place, lengths = message[11:19], message[19 : 19 + 4 * sides]
            body = struct.pack("<BBB5x", layout_version, sides, form) + place + lengths
            body += bytes(-len(body) % 8)
            message = struct.pack("<HHB3x", 0x08, len(body), message[4]) + body
        elif kind == 0x12:
            continue
        changed.append(message)
    block = b"".join(changed)
    block += struct.pack("<HHB3x", 0, size - len(block) - 8, 0)
    return _with(content, (header + 16, block + bytes(size - len(block))))


@pytest.mark.parametrize("version", [1, 2])
def test_the_first_forms_of_a_layout_are_understood(tmp_path: Path, version: int) -> None:
    """Files of HDF5 1.4 and 1.6.2 state the place of a tree in another order."""
    path = write_graph(tmp_path / "graph.nir")
    with h5py.File(path, "a") as handle:
        handle.create_dataset(MANY, data=np.arange(8.0), chunks=(2,), track_times=True)
    header = _header(path, MANY)
    content = _in_the_first_form(path.read_bytes(), header, version)
    path.write_bytes(content)
    admit_nir_file(path)
    with h5py.File(path, "r") as handle:
        np.testing.assert_array_equal(handle[MANY][()], np.arange(8.0))
    for node in _nodes(content, CHUNKS, LAYOUTS["first"]):
        path.write_bytes(
            _with(
                content,
                (node.place + 5, b"\x01"),
                *((child, struct.pack("<Q", node.place)) for child in node.children),
            )
        )
        with pytest.raises(NirRefusal, match=DAMAGED):
            from_nir(path)
