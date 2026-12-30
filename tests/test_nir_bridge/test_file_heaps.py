# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The heaps in which a NIR file keeps its names and its texts

"""Read NIR files with whole and with damaged heaps of names and texts.

HDF5 does not come back from several of these files, so a test that reaches it with one of them
does not end either.
"""

from __future__ import annotations

import ctypes
import struct
from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np
import pytest

from sc_neurocore.nir_bridge import from_nir
from sc_neurocore.nir_bridge.file_admission import admit_nir_file
from sc_neurocore.nir_bridge.file_indexes import FileIndexes
from sc_neurocore.nir_bridge.refusals import NirRefusal
from tests.nir_file_support import write_graph
from tests.nir_layout_support import FIRST, LAYOUTS, Layout, replaced, write_layout

DAMAGED = "in this NIR file has a damaged index$"
WITHOUT = "in this NIR file refers to a text that the file does not hold in that length$"
ELSEWHERE = "in this NIR file lies in another file; a graph has to hold its own values$"
FIRST_LAYOUTS = [name for name, layout in LAYOUTS.items() if layout.oldest == FIRST]
TEXTS = np.array(["ž" * (number % 41) for number in range(300)], dtype=object)
ONE, SEVERAL, FILLED = "node/metadata/one", "node/metadata/several", "node/metadata/filled"


def _heaps(content: bytes, layout: Layout) -> Iterator[tuple[int, int, int, int]]:
    """Yield place, length, first free part and segment of every heap of names."""
    numbers, place = layout.length_bytes, content.find(b"HEAP")
    while place >= 0:
        size, free = (
            int.from_bytes(content[at : at + numbers], "little")
            for at in (place + 8, place + 8 + numbers)
        )
        at = place + 8 + 2 * numbers
        segment = int.from_bytes(content[at : at + layout.place_bytes], "little")
        yield place, size, free, segment + layout.user_block
        place = content.find(b"HEAP", place + 1)


@pytest.mark.parametrize("name", FIRST_LAYOUTS)
def test_a_free_part_that_names_itself_is_refused(tmp_path: Path, name: str) -> None:
    """HDF5 would keep the same part again and again until the host has no memory left."""
    layout = LAYOUTS[name]
    path = write_layout(tmp_path / "graph.nir", layout)
    content = path.read_bytes()
    refused = 0
    for _, size, free, segment in _heaps(content, layout):
        if free < size:
            itself = free.to_bytes(layout.length_bytes, "little")
            path.write_bytes(replaced(content, (segment + free, itself)))
            with pytest.raises(NirRefusal, match=DAMAGED):
                from_nir(path)
            refused += 1
    assert refused >= (1 if layout.tracked else 5)


def test_a_chain_of_free_parts_is_followed_to_its_end(tmp_path: Path) -> None:
    """Names that were removed leave several free parts; the last may not lead back to one."""
    path, layout = write_graph(tmp_path / "graph.nir"), LAYOUTS["first"]
    with h5py.File(path, "a") as handle:
        names = handle.create_group("node/metadata/names")
        for number in range(40):
            names[f"a name of some length {number}"] = float(number)
        for number in range(1, 40, 3):
            del names[f"a name of some length {number}"]
    content = path.read_bytes()
    np.testing.assert_array_equal(from_nir(path).nodes["w"].weight, np.full((2, 2), 0.5))
    chains = []
    for place, size, free, segment in _heaps(content, layout):
        chain = []
        while free != 1:
            chain.append(free)
            free = struct.unpack_from("<Q", content, segment + free)[0]
        chains.append((len(chain), place, size, segment, chain))
    parts, place, size, segment, chain = max(chains)
    assert parts > 3
    for damage in (
        (segment + chain[-1], struct.pack("<Q", chain[0])),
        (segment + chain[-1], struct.pack("<Q", chain[-2])),
        (segment + chain[1], struct.pack("<Q", size)),
        (segment + chain[1] + 8, struct.pack("<Q", size - chain[1] + 1)),
        (segment + chain[-1] + 8, struct.pack("<q", -chain[-1])),
        (place + 16, struct.pack("<Q", size)),
        (place + 24, struct.pack("<Q", len(content) + 1)),
        (place + 8, struct.pack("<Q", len(content) + 1)),
        (place, b"heap"),
    ):
        path.write_bytes(replaced(content, damage))
        with pytest.raises(NirRefusal, match=f"'/node/metadata/names' {DAMAGED}"):
            from_nir(path)


def test_a_heap_that_the_file_cuts_off_is_refused(tmp_path: Path) -> None:
    """HDF5 would take as much memory as the heap states before it sees the end of the file."""
    path, layout = write_graph(tmp_path / "graph.nir"), LAYOUTS["first"]
    content = path.read_bytes()
    place, size, free, segment = next(_heaps(content, layout))
    assert free < size
    moved = len(content) - size + 8
    end = content[segment + free : segment + size]
    path.write_bytes(
        replaced(content, (place + 24, struct.pack("<Q", moved)), (moved + free, end[:-8]))
    )
    with pytest.raises(NirRefusal, match=DAMAGED):
        from_nir(path)


def test_external_storage_is_refused_by_the_header_alone(tmp_path: Path) -> None:
    """HDF5 would read the heap with the names of the files as soon as it opens the dataset."""
    path, layout = write_graph(tmp_path / "graph.nir"), LAYOUTS["first"]
    before = {place for place, *_ in _heaps(path.read_bytes(), layout)}
    with h5py.File(path, "a") as handle:
        handle.create_dataset(
            "node/metadata/other", shape=(2,), dtype="f8", external=[("other.bin", 0, 16)]
        )
    content = path.read_bytes()
    added = [
        place
        for place, size, _, segment in _heaps(content, layout)
        if place not in before and b"other.bin" in content[segment : segment + size]
    ]
    assert len(added) == 1
    # The first name of a heap is empty, so a free part at its start names the start again.
    for changed in (content, replaced(content, (added[0] + 16, bytes(8)))):
        path.write_bytes(changed)
        with pytest.raises(NirRefusal, match=f"'/node/metadata/other' {ELSEWHERE}"):
            from_nir(path)


@pytest.mark.parametrize("sources", [1, 0])
@pytest.mark.parametrize("name", LAYOUTS)
def test_a_virtual_dataset_is_refused_by_the_header_alone(
    tmp_path: Path, name: str, sources: int
) -> None:
    """HDF5 would take memory for as many sources as the list states, however short the list is."""
    path = write_layout(tmp_path / "graph.nir", LAYOUTS[name])
    layout = h5py.VirtualLayout(shape=(2,), dtype="f4")
    if sources:
        layout[...] = h5py.VirtualSource("the other file.h5", "values", shape=(2,))
    with h5py.File(path, "a") as handle:
        handle.create_virtual_dataset("node/metadata/virtual", layout)
    content = path.read_bytes()
    # The list has a version, the number of the sources and then the name of the first file.
    list_place = content.find(b"\0" + (1).to_bytes(LAYOUTS[name].length_bytes, "little") + b"the ")
    assert (list_place > 0) == bool(sources)
    many = (1 << 40).to_bytes(8, "little")[: LAYOUTS[name].length_bytes]
    for changed in (content, replaced(content, (list_place + 1, many)) if sources else content):
        path.write_bytes(changed)
        with pytest.raises(NirRefusal, match=f"'/node/metadata/virtual' {ELSEWHERE}"):
            from_nir(path)


def _with_texts(path: Path, layout: Layout) -> Path:
    """Add one text, several in cut and packed chunks, and a dataset with a text for its gaps."""
    write_layout(path, layout)
    kind = h5py.string_dtype()
    with h5py.File(path, "a") as handle:
        handle[ONE] = "hello"
        several = handle.create_dataset(
            SEVERAL, data=TEXTS, dtype=kind, chunks=(64,), compression="gzip"
        )
        several[7] = "another"
        handle["node/metadata/removed"] = TEXTS
        del handle["node/metadata/removed"]
        filled = handle.create_dataset(FILLED, (3,), dtype=kind, chunks=(2,), fillvalue="fill")
        filled[...] = ["", "x", "y"]
    return path


@pytest.mark.parametrize("layout", LAYOUTS.values(), ids=LAYOUTS)
def test_the_texts_of_a_whole_file_are_found(tmp_path: Path, layout: Layout) -> None:
    """Empty, long, changed and missing texts of every layout pass the check and are read."""
    path = _with_texts(tmp_path / "graph.nir", layout)
    np.testing.assert_array_equal(from_nir(path).nodes["w"].weight, np.full((2, 2), 0.5))
    expected = TEXTS.copy()
    expected[7] = "another"
    with h5py.File(path, "r") as handle:
        assert handle[ONE].asstr()[()] == "hello"
        assert list(handle[SEVERAL].asstr()[()]) == list(expected)
        assert list(handle[FILLED].asstr()[()]) == ["", "x", "y"]


def _reference(content: bytes, layout: Layout, start: int, length: int) -> int:
    """Return where behind a place a text of one length is referred to."""
    for at in range(start, len(content)):
        stated = int.from_bytes(content[at : at + 4], "little")
        place = int.from_bytes(content[at + 4 : at + 4 + layout.place_bytes], "little")
        place += layout.user_block
        if stated == length and content[place : place + 5] == b"GCOL\x01":
            return at
    raise AssertionError(f"no text of {length} bytes is referred to")


def _collection(content: bytes, layout: Layout, reference: int) -> tuple[int, int, list[int]]:
    """Return place and length of the collection of a reference, and its parts in order."""
    numbers = layout.length_bytes
    place = int.from_bytes(content[reference + 4 : reference + 4 + layout.place_bytes], "little")
    place += layout.user_block
    size = int.from_bytes(content[place + 8 : place + 8 + numbers], "little")
    parts, at = [], place + 16
    while at + 16 <= place + size:
        parts.append(at)
        if content[at : at + 2] == b"\0\0":
            break
        length = int.from_bytes(content[at + 8 : at + 8 + numbers], "little")
        at += 16 + -(-length // 8) * 8
    return place, size, parts


def _place(path: Path, name: str) -> int:
    with h5py.File(path, "r") as handle:
        place: int = h5py.h5o.get_info(handle[name].id).addr
        return place


@pytest.mark.parametrize("name", ["first", "short numbers", "short lengths", "newest"])
def test_a_damaged_collection_is_refused(tmp_path: Path, name: str) -> None:
    """Every length that leads HDF5 back, behind the collection or to no other text ends the check."""
    layout = LAYOUTS[name]
    path = write_layout(tmp_path / "graph.nir", layout)
    with h5py.File(path, "a") as handle:
        handle[ONE] = "hello"
        handle.flush()
        reference = handle[ONE].id.get_offset()
    content = path.read_bytes()
    collection, size, parts = _collection(content, layout, reference)
    first, second, last = parts[0], parts[1], parts[-1]
    assert content[last : last + 2] == b"\0\0"

    def number(value: int) -> bytes:
        return (value % (1 << 8 * layout.length_bytes)).to_bytes(layout.length_bytes, "little")

    # HDF5 takes a rest that is too short for a head as the free part, if there is no other.
    path.write_bytes(
        replaced(content, (last, b"\xfe\xff"), (last + 8, number(size - last + collection - 24)))
    )
    np.testing.assert_array_equal(from_nir(path).nodes["w"].weight, np.full((2, 2), 0.5))
    for damage in (
        (last + 8, number(size - last + collection - 8)),
        (collection, b"gcol"),
        (collection + 4, b"\x02"),
        (collection + 8, number(0)),
        (collection + 8, number(size // 2)),
        (collection + 8, number(size + 8)),
        (collection + 8, number(len(content))),
        (first + 8, number(-16)),
        (first + 8, number(-1)),
        (first + 8, number(size)),
        (first, b"\0\0"),
        (second, content[first : first + 2]),
        (last + 8, number(0)),
        (last + 8, number(8)),
        (last + 8, number(size)),
    ):
        path.write_bytes(replaced(content, damage))
        with pytest.raises(NirRefusal, match=WITHOUT):
            from_nir(path)


@pytest.mark.parametrize("name", ["first", "short places", "user block", "newest"])
def test_a_reference_to_no_text_is_refused(tmp_path: Path, name: str) -> None:
    """The length, the place and the number of a text have to be those of its collection."""
    layout = LAYOUTS[name]
    path = _with_texts(tmp_path / "graph.nir", layout)
    content = path.read_bytes()
    with h5py.File(path, "r") as handle:
        at = handle[ONE].id.get_offset()
    place, number = at + 4, at + 4 + layout.place_bytes
    for damage in (
        (at, struct.pack("<I", 4)),
        (at, struct.pack("<I", 100)),
        (place, bytes(layout.place_bytes)),
        (place, b"\xff" * layout.place_bytes),
        (place, len(content).to_bytes(layout.place_bytes, "little")),
        (number, struct.pack("<I", 0)),
        (number, struct.pack("<I", 65535)),
        (number, struct.pack("<I", 1 << 16 | content[number])),
    ):
        path.write_bytes(replaced(content, damage))
        with pytest.raises(NirRefusal, match=f"'/node/metadata/one' {WITHOUT}"):
            from_nir(path)


def _message(content: bytes, header: int, kind: int) -> int:
    """Return where the content of a message stands in the first block of an old header."""
    at, end = header + 16, header + 16 + struct.unpack_from("<I", content, header + 8)[0]
    while at < end:
        found, length = struct.unpack_from("<HH", content, at)
        if found == kind:
            return at + 8
        at += 8 + length
    raise AssertionError(f"the header has no message {kind}")


@pytest.mark.parametrize("name", ["first", "short places", "second", "newest"])
def test_the_text_for_gaps_is_checked_before_hdf5_reads_it(tmp_path: Path, name: str) -> None:
    """HDF5 reads it when it is asked how the dataset is stored, not when a gap is read."""
    layout = LAYOUTS[name]
    path = _with_texts(tmp_path / "graph.nir", layout)
    content, header = path.read_bytes(), _place(path, FILLED)
    at = _reference(content, layout, header + layout.user_block, len("fill"))
    for damage, whole in (((at, struct.pack("<I", 4)), True), ((at, struct.pack("<I", 5)), False)):
        path.write_bytes(replaced(content, damage))
        with path.open("rb") as raw:
            indexes = FileIndexes(raw, layout.user_block)
            assert indexes.have_an_end(header)
            assert indexes.hold_fill_value(header) == whole
    if layout.oldest == FIRST:  # A newer header has a checksum, by which HDF5 refuses the change.
        with pytest.raises(NirRefusal, match=f"'/node/metadata/filled' {WITHOUT}"):
            from_nir(path)


def test_a_text_for_gaps_is_understood_in_its_old_forms(tmp_path: Path) -> None:
    """A text that the header does not hold itself, or not in full, cannot be checked."""
    path = _with_texts(tmp_path / "graph.nir", LAYOUTS["first"])
    content, header = path.read_bytes(), _place(path, FILLED)
    new, old = _message(content, header, 0x05), _message(content, header, 0x04)
    assert content[new] == 2
    path.write_bytes(replaced(content, (new, b"\x01"), (new + 3, b"\0")))
    admit_nir_file(path)
    without = (new + 3, b"\0"), (old - 8, b"\0\0")
    halves = (
        (new + 4, struct.pack("<I", 8)),
        (old, struct.pack("<I", 8) + content[old + 12 : old + 20]),
    )
    for changes, ends, held in (
        (without, True, True),
        (((new, b"\x01"), *without, (new + 4, b"\xff" * 4)), True, True),
        (((new + 3, b"\0"), (old + 4, struct.pack("<I", 9))), True, False),
        (((new + 8, struct.pack("<I", 9)),), True, False),
        (halves, True, False),
        (((new + 4, struct.pack("<I", 1 << 20)),), False, True),
    ):
        path.write_bytes(replaced(content, *changes))
        with path.open("rb") as raw:
            indexes = FileIndexes(raw, 0)
            assert indexes.have_an_end(header) == ends
            assert indexes.hold_fill_value(header) == held
            assert not indexes.share_fill_value(header)


def test_a_fill_value_in_a_table_for_the_whole_file_is_not_looked_for(tmp_path: Path) -> None:
    """h5py cannot ask HDF5 for such a table, but another program can."""
    path = tmp_path / "graph.nir"
    source, plan = write_graph(tmp_path / "source.nir"), h5py.h5p.create(h5py.h5p.FILE_CREATE)
    library, fill_values = ctypes.CDLL(h5py.h5p.__file__), 1 << 5
    number = ctypes.c_int64(plan.id)
    assert library.H5Pset_shared_mesg_nindexes(number, ctypes.c_uint(1)) >= 0
    assert (
        library.H5Pset_shared_mesg_index(
            number, ctypes.c_uint(0), ctypes.c_uint(fill_values), ctypes.c_uint(1)
        )
        >= 0
    )
    identifier = h5py.h5f.create(bytes(path), h5py.h5f.ACC_TRUNC, fcpl=plan)
    with h5py.File(source, "r") as old, h5py.File(identifier) as new:
        for name in old:
            old.copy(name, new)
    with pytest.raises(NirRefusal, match="keeps its fill value in a table for the whole file, "):
        from_nir(path)


def test_texts_behind_the_end_of_the_file_are_refused(tmp_path: Path) -> None:
    """HDF5 1.10 would read zeros there, and a zero is an empty text; HDF5 2.0 opens no such file."""
    path = write_graph(tmp_path / "graph.nir")
    with h5py.File(path, "a") as handle:
        handle["node/metadata/texts"] = np.array(["one", "two"], dtype=object)
    content, header = path.read_bytes(), _place(path, "node/metadata/texts")
    stated = _message(content, header, 0x08)
    assert content[stated : stated + 2] == b"\x03\x01"
    for place in (len(content) - 16, len(content) - 32 + 8):
        path.write_bytes(replaced(content, (stated + 2, struct.pack("<Q", place))))
        with pytest.raises(
            ValueError, match=f"'/node/metadata/texts' {WITHOUT}|^Failed to read NIR file"
        ):
            from_nir(path)


def test_a_block_that_ends_within_a_reference_holds_no_texts(tmp_path: Path) -> None:
    """Every reference has a length, a place and a number."""
    path = write_graph(tmp_path / "graph.nir")
    with h5py.File(path, "r") as handle:
        at = handle["version"].id.get_offset()
    reference = path.read_bytes()[at : at + 16]
    with path.open("rb") as raw:
        indexes = FileIndexes(raw, 0)
        assert indexes.hold(reference) and indexes.hold(reference * 3) and indexes.hold(b"")
        assert not indexes.hold(reference[:-1])
