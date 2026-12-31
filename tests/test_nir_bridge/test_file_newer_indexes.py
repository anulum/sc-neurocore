# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the newer indexes of a NIR file

"""Real files of the newer HDF5 layouts, whole and with a changed header whose checksum is right."""

from __future__ import annotations

import struct
from collections.abc import Callable, Iterator
from pathlib import Path

import h5py
import numpy as np
import pytest

from sc_neurocore.nir_bridge import from_nir
from sc_neurocore.nir_bridge.file_admission import admit_nir_file
from sc_neurocore.nir_bridge.refusals import NirRefusal
from tests.nir_layout_support import LAYOUTS, NEWEST, Layout, replaced, write_layout

NEWER = {name: LAYOUTS[name] for name in ("second", "second short places", "newest")}
MEMBERS, ORDER, ATTRIBUTES, CHUNKS, FILTERED, LARGE = 5, 6, 8, 10, 11, 1
DAMAGED = "in this NIR file has a damaged index$"


def _mixed(words: list[int], turns: tuple[int, ...], last: bool) -> None:
    """Mix three words in place as Bob Jenkins' ``lookup3`` does between and after its blocks."""
    a, b, c = words
    mask = 0xFFFFFFFF
    for turn in turns:
        if last:  # c ^= b; c -= rot(b, turn), and round about
            c ^= b
            c = (c - ((b << turn | b >> 32 - turn) & mask)) & mask
            a, b, c = b, c, a
        else:  # a -= c; a ^= rot(c, turn); c += b, and round about
            a = (a - c) & mask ^ ((c << turn | c >> 32 - turn) & mask)
            c = (c + b) & mask
            a, b, c = b, c, a
    words[:] = [a, b, c]


def _checksum(content: bytes) -> int:
    """Return the checksum that HDF5 writes behind a part of its structure."""
    words = [(0xDEADBEEF + len(content)) & 0xFFFFFFFF] * 3
    blocks = range(0, max(len(content), 1), 12)
    for start in blocks:
        block = struct.unpack("<3I", content[start : start + 12].ljust(12, b"\0"))
        words = [(word + more) & 0xFFFFFFFF for word, more in zip(words, block, strict=True)]
        if start == blocks[-1]:
            _mixed(words, (14, 11, 25, 16, 4, 14, 24), last=True)
            return words[1]
        _mixed(words, (4, 6, 8, 16, 19, 4), last=False)
    raise AssertionError("a part of the structure is not empty")


def _header_bytes(signature: bytes, layout: Layout) -> int:
    """Return the length of a header without its checksum."""
    if signature == b"BTHD":
        return 18 + layout.place_bytes + layout.length_bytes
    return 22 + 12 * layout.length_bytes + 3 * layout.place_bytes


def _headers(content: bytes, signature: bytes, layout: Layout) -> Iterator[int]:
    """Yield the places of the headers that HDF5 wrote."""
    size = _header_bytes(signature, layout)
    at = content.find(signature)
    while at >= 0:
        if struct.unpack_from("<I", content, at + size)[0] == _checksum(content[at : at + size]):
            yield at
        at = content.find(signature, at + 1)


def _changed(content: bytes, at: int, size: int, field: int, value: bytes) -> bytes:
    """Change a field of a header or of a node and count its checksum again."""
    part = replaced(content[at : at + size], (field, value))
    return replaced(content, (at, part), (at + size, struct.pack("<I", _checksum(part))))


def _write(path: Path, layout: Layout) -> bytes:
    """Write a graph that has every kind of newer index, and return its bytes."""
    write_layout(path, layout)
    oldest = "latest" if layout.oldest == NEWEST else "v108"
    with h5py.File(path, "a", libver=(oldest, "latest")) as handle:
        notes = handle["node/metadata"]
        notes.create_dataset("grows", data=np.ones((40, 40)), chunks=(2, 2), maxshape=(None, None))
        notes.create_dataset(
            "filtered", data=np.ones((4, 4)), chunks=(2, 2), maxshape=(None, None), compression=1
        )
        several = notes.create_dataset("several", data=np.arange(3.0), track_order=True)
        for number in range(40):
            several.attrs[f"note{number}"] = float(number)
        several.attrs["large"] = np.arange(9000.0)
    return path.read_bytes()


def _trees(content: bytes, layout: Layout) -> dict[int, int]:
    """Return a tree of every kind, the deepest one where there are several."""
    found: dict[int, int] = {}
    for at in _headers(content, b"BTHD", layout):
        kind = content[at + 5]
        if kind not in found or content[found[kind] + 12] < content[at + 12]:
            found[kind] = at
    return found


@pytest.mark.parametrize("layout", NEWER.values(), ids=NEWER)
def test_whole_files_with_every_newer_index_are_read(tmp_path: Path, layout: Layout) -> None:
    """The check knows the trees and the heaps that HDF5 writes."""
    content = _write(tmp_path / "graph.nir", layout)
    kinds = {LARGE, MEMBERS, ATTRIBUTES, ATTRIBUTES + 1}
    if layout.oldest == NEWEST:
        kinds |= {ORDER, CHUNKS, FILTERED}
    trees = _trees(content, layout)
    assert set(trees) == kinds
    assert content[trees[MEMBERS] + 12] == 1
    heaps = {content[at + 5] for at in _headers(content, b"FRHP", layout)}
    assert heaps == {7, 8}
    network = from_nir(tmp_path / "graph.nir")
    np.testing.assert_array_equal(network.nodes["w"].weight, np.full((2, 2), 0.5))


TREE_CHANGES: dict[str, Callable[[Layout], tuple[int, bytes]]] = {
    "another version": lambda _: (4, b"\1"),
    "another kind": lambda _: (5, b"\7"),
    "a node without room": lambda _: (6, struct.pack("<I", 10)),
    "a node of two gigabytes": lambda _: (6, struct.pack("<I", 1 << 31)),
    "a record without length": lambda _: (10, b"\0\0"),
    "a deep tree": lambda _: (12, struct.pack("<H", 0xFFFF)),
    "a node that is never split": lambda _: (14, b"\0"),
    "a node that is never joined": lambda _: (15, b"\0"),
    "more records in the root than in all": lambda layout: (
        18 + layout.place_bytes,
        b"\0" * layout.length_bytes,
    ),
    "more records in all than in the nodes": lambda layout: (18 + layout.place_bytes, b"\xff"),
    "a root without records": lambda layout: (16 + layout.place_bytes, b"\0\0"),
    "a root with too many records": lambda layout: (16 + layout.place_bytes, b"\xff\xff"),
}


@pytest.mark.parametrize("kind", [LARGE, MEMBERS, ORDER, ATTRIBUTES, CHUNKS, FILTERED])
@pytest.mark.parametrize("change", TREE_CHANGES.values(), ids=TREE_CHANGES)
def test_the_header_of_a_tree_is_compared(
    tmp_path: Path, kind: int, change: Callable[[Layout], tuple[int, bytes]]
) -> None:
    """The checksum is right, so HDF5 would work with what the header states."""
    layout = LAYOUTS["newest"]
    path = tmp_path / "graph.nir"
    content = _write(path, layout)
    at, size = _trees(content, layout)[kind], _header_bytes(b"BTHD", layout)
    path.write_bytes(_changed(content, at, size, *change(layout)))
    with pytest.raises(NirRefusal, match=DAMAGED):
        from_nir(path)


HEAP_CHANGES: dict[str, Callable[[Layout], tuple[int, bytes]]] = {
    "another version": lambda _: (4, b"\1"),
    "longer references": lambda _: (5, b"\x40\0"),
    "a filter": lambda _: (7, b"\1\0"),
    "longer shared values": lambda _: (10, struct.pack("<I", 1 << 31)),
    "less room than is taken": lambda w: (14 + 2 * (w.length_bytes + w.place_bytes), b"\1\0"),
    "a table without columns": lambda w: (14 + 10 * w.length_bytes + 2 * w.place_bytes, b"\0\0"),
    "blocks without length": lambda w: (16 + 10 * w.length_bytes + 2 * w.place_bytes, b"\0\0"),
    "largest block of no length": lambda w: (
        16 + 11 * w.length_bytes + 2 * w.place_bytes,
        b"\0\0\0",
    ),
    "places of no bits": lambda w: (16 + 12 * w.length_bytes + 2 * w.place_bytes, b"\0\0"),
    "no first row": lambda w: (18 + 12 * w.length_bytes + 2 * w.place_bytes, b"\0\0"),
    "too many rows": lambda w: (20 + 12 * w.length_bytes + 3 * w.place_bytes, b"\xff\xff"),
}


@pytest.mark.parametrize("name", NEWER)
@pytest.mark.parametrize("reference_bytes", [7, 8], ids=["members", "attributes"])
@pytest.mark.parametrize("change", HEAP_CHANGES.values(), ids=HEAP_CHANGES)
def test_the_header_of_a_heap_is_compared(
    tmp_path: Path,
    name: str,
    reference_bytes: int,
    change: Callable[[Layout], tuple[int, bytes]],
) -> None:
    """HDF5 works out from these sizes where a name or an attribute lies."""
    layout = NEWER[name]
    path = tmp_path / "graph.nir"
    content = _write(path, layout)
    size = _header_bytes(b"FRHP", layout)
    heaps = [at for at in _headers(content, b"FRHP", layout) if content[at + 5] == reference_bytes]
    path.write_bytes(_changed(content, heaps[-1], size, *change(layout)))
    with pytest.raises(NirRefusal, match=DAMAGED):
        from_nir(path)


def test_the_nodes_above_the_lowest_level_are_visited(tmp_path: Path) -> None:
    """Each states how many records the node below it has, and HDF5 reads as many."""
    layout = LAYOUTS["newest"]
    path = tmp_path / "graph.nir"
    content = _write(path, layout)
    header = _trees(content, layout)[MEMBERS]
    root = struct.unpack_from("<Q", content, header + 16)[0]
    held = struct.unpack_from("<H", content, header + 24)[0]
    size = 6 + held * 11 + (held + 1) * 9
    first = 6 + held * 11
    changes = [
        _changed(content, root, size, field, value)
        for field, value in ((4, b"\1"), (5, b"\6"), (first + 8, b"\0"), (first + 8, b"\xff"))
    ]
    behind = struct.pack("<Q", len(content) + 1)
    changes.append(_changed(content, header, _header_bytes(b"BTHD", layout), 16, behind))
    for changed in changes:
        path.write_bytes(changed)
        with pytest.raises(NirRefusal, match=DAMAGED):
            from_nir(path)


def test_a_tree_of_three_levels_is_counted(tmp_path: Path) -> None:
    """Above the second level a node also states how many records lie below each of its links."""
    path = tmp_path / "graph.nir"
    layout = LAYOUTS["newest"]
    write_layout(path, layout)
    with h5py.File(path, "a", libver=("latest", "latest")) as handle:
        for number in range(2000):
            handle.create_group(f"node/metadata/further{number}")
    content = path.read_bytes()
    header = _trees(content, layout)[MEMBERS]
    assert content[header + 12] == 2
    admit_nir_file(path)
    root = struct.unpack_from("<Q", content, header + 16)[0]
    held = struct.unpack_from("<H", content, header + 24)[0]
    link = 6 + held * 11
    # A link has a place, the records of the node that it names and all records below that node.
    size = link + (held + 1) * 11
    below = struct.unpack_from("<H", content, link + 9 + root)[0]
    path.write_bytes(_changed(content, root, size, link + 9, struct.pack("<H", below + 1)))
    with pytest.raises(NirRefusal, match=DAMAGED):
        admit_nir_file(path)


def test_a_way_to_the_chunks_with_other_nodes_is_refused(tmp_path: Path) -> None:
    """The header of the dataset states the sizes of the tree a second time."""
    path = tmp_path / "graph.nir"
    content = _write(path, LAYOUTS["newest"])
    stated = b"\5" + struct.pack("<I", 2048) + bytes((100, 40))
    assert content.count(stated) == 2
    path.write_bytes(content.replace(stated, b"\5" + struct.pack("<I", 4096) + bytes((100, 40))))
    with pytest.raises(NirRefusal, match=DAMAGED):
        admit_nir_file(path)
