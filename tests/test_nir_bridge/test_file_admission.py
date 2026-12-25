# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — which NIR files the bridge reads

"""Read real NIR files whose values lie elsewhere, are incomplete or are too many."""

from __future__ import annotations

import os
import struct
import tracemalloc
from pathlib import Path
from typing import Any

import h5py
import nir
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sc_neurocore.nir_bridge import from_nir
from sc_neurocore.nir_bridge.file_admission import admit_nir_file
from sc_neurocore.nir_bridge.interchange_notes import read_nir_file_version
from sc_neurocore.nir_bridge.refusals import NirRefusal
from tests import nir_file_support as files
from tests import nir_index_support as indexes
from tests.studio_seccomp_support import run_child

LIMIT = 64 * 1024 * 1024

ELSEWHERE = "a graph has to hold its own values"
TOO_LARGE = "above the limit of"

REFUSED = [
    (files.external_link, "'/node/nodes/w' in this NIR file holds the link 'weight'"),
    (files.external_version, "'/' in this NIR file holds the link 'version'"),
    (files.external_graph, "'/' in this NIR file holds the link 'node'"),
    (files.soft_link, "'/node/nodes/b' in this NIR file holds the link 'tau'"),
    (files.external_storage, "'/node/nodes/w/weight' in this NIR file lies in another file"),
    (files.virtual_weight, "'/node/nodes/w/weight' in this NIR file lies in another file"),
    (files.loop, "'/node/metadata/again' in this NIR file is a second name"),
    (files.root_again, "in this NIR file is a second name of another member"),
    (files.shared_group, "in this NIR file is a second name of another member"),
    (files.shared_values, "in this NIR file is a second name of another member"),
    (files.nested_graph_twice, "in this NIR file is a second name of another member"),
    (files.stated_values, TOO_LARGE),
    (files.wrapping_shape, TOO_LARGE),
    (files.tiny_chunks, TOO_LARGE),
    (files.oversized_chunk, TOO_LARGE),
    (files.wide_items, TOO_LARGE),
    (files.repeated_text, TOO_LARGE),
    (files.overlong_text, TOO_LARGE),
    (files.unwritten_values, "'/node/nodes/w/weight' in this NIR file is not stored in full"),
    (files.missing_chunk, "'/node/nodes/w/weight' in this NIR file is not stored in full"),
    (files.short_chunk, "'/node/nodes/w/weight' in this NIR file has a stored block"),
    (files.long_chunk, "'/node/nodes/w/weight' in this NIR file has a stored block"),
    (files.short_gzip, "'/node/nodes/w/weight' in this NIR file has a stored block"),
    (files.short_unfiltered, "'/node/nodes/w/weight' in this NIR file has a stored block"),
    (files.gzip_read_as_values, "'/node/nodes/w/weight' in this NIR file has a stored block"),
    (files.long_gzip, "'/node/nodes/w/weight' in this NIR file has a stored block"),
    (files.longer_gzip, "'/node/nodes/w/weight' in this NIR file has a stored block"),
    (files.long_gzip_with_checksum, "'/node/nodes/w/weight' in this NIR file has a stored block"),
    (files.cut_gzip, "'/node/nodes/w/weight' in this NIR file has a stored block"),
    (files.no_gzip, "'/node/nodes/w/weight' in this NIR file has a stored block"),
    (files.cut_gzip_read_as_values, "'/node/nodes/w/weight' in this NIR file has a stored block"),
    (files.filled_gzip_read_as_values, "/w/weight' in this NIR file has a stored block"),
    (files.double_gzip, "'/node/nodes/w/weight' in this NIR file is stored with a filter"),
    (files.lzf_chunk, "is stored with a filter that is not read here; write it with gzip"),
    (files.shuffled_texts, "'/node/metadata/texts' in this NIR file is stored with a filter"),
    (files.missing_texts, "'/node/metadata/texts' in this NIR file is not stored in full"),
    (files.compact_text, "'/node/metadata/texts' in this NIR file holds texts without a place"),
    (files.sequences, "'/node/metadata/sequences' in this NIR file holds values of no fixed size"),
    (files.long_name, "this NIR file holds a member whose path is longer than 4096 bytes"),
]


def _names(item: object) -> str:
    """Return the name that the module of the files gives to a change, for the report."""
    return next((name for name, value in vars(files).items() if value is item), "")


@pytest.mark.parametrize(("change", "reason"), REFUSED, ids=_names)
def test_a_file_that_does_not_hold_its_own_values_is_refused(
    tmp_path: Path, change: Any, reason: str
) -> None:
    """The refusal names the member and neither a file nor a value outside the graph."""
    path = files.changed_graph(tmp_path / "graph.nir", change)
    with pytest.raises(NirRefusal) as refusal:
        admit_nir_file(path, max_bytes=LIMIT)
    text = str(refusal.value)
    assert reason in text
    assert str(tmp_path) not in text
    assert "foreign" not in text


@pytest.mark.parametrize(
    "change",
    [change for change, reason in REFUSED if reason != TOO_LARGE],
    ids=_names,
)
def test_the_importer_refuses_the_file_before_it_reads_a_value(tmp_path: Path, change: Any) -> None:
    """``from_nir`` passes the refusal on instead of a fault of the reader."""
    path = files.changed_graph(tmp_path / "graph.nir", change)
    with pytest.raises(NirRefusal):
        from_nir(path)


@pytest.mark.parametrize("stated", [None, 2**62])
def test_the_memory_of_the_host_is_a_limit_in_any_case(tmp_path: Path, stated: int | None) -> None:
    """A caller can state a lower limit than the host has, but not a higher one."""
    path = files.changed_graph(tmp_path / "graph.nir", files.beyond_the_host)
    with pytest.raises(NirRefusal, match=TOO_LARGE):
        admit_nir_file(path, max_bytes=stated)
    with pytest.raises(NirRefusal, match=TOO_LARGE):
        from_nir(path)


def test_the_version_is_read_only_from_the_file_itself(tmp_path: Path) -> None:
    """The version of the file next to it does not become the version of the graph."""
    path = files.changed_graph(tmp_path / "graph.nir", files.external_version)
    with pytest.raises(NirRefusal, match="holds the link 'version'"):
        read_nir_file_version(path)


def test_only_the_members_that_are_read_are_looked_at(tmp_path: Path) -> None:
    """A link in the graph does not keep the version from being read."""
    path = files.changed_graph(tmp_path / "graph.nir", files.external_link)
    assert read_nir_file_version(path) == nir.version


def test_a_path_of_the_greatest_length_is_admitted(tmp_path: Path) -> None:
    """The bytes count and not the letters, in a nested group as in the graph itself."""
    path = files.write_graph(tmp_path / "graph.nir")
    prefix = "/node/metadata/inner/"
    with h5py.File(path, "a") as handle:
        handle[prefix + "ö" * ((4096 - len(prefix)) // 2)] = 1.0
        handle[prefix + "n" * (4096 - len(prefix))] = 1.0
    admit_nir_file(path)
    with h5py.File(path, "a") as handle:
        handle[prefix + "ö" * ((4098 - len(prefix)) // 2)] = 1.0
    with pytest.raises(NirRefusal, match="whose path is longer than 4096 bytes$"):
        admit_nir_file(path)


def test_names_that_share_their_place_in_the_file_are_refused(tmp_path: Path) -> None:
    """Every member of a group can point to the same long name, which the file holds once."""
    path = files.write_graph(tmp_path / "graph.nir")
    with h5py.File(path, "a") as handle:
        many = handle.create_group("node/metadata/many")
        for name in ("n" * 4000, *(f"m{index}" for index in range(100))):
            many[name] = 0.0
    assert path.stat().st_size < 100 * 4000
    admit_nir_file(path)
    files.share_one_name(path, "node/metadata/many", "n" * 4000, step=1)
    with pytest.raises(NirRefusal, match="^this NIR file states longer names than it has room"):
        from_nir(path)


def test_two_members_of_one_name_are_refused(tmp_path: Path) -> None:
    """HDF5 finds the same member under both, and never the other one."""
    path = files.write_graph(tmp_path / "graph.nir")
    with h5py.File(path, "a") as handle:
        handle["node/metadata/first"] = handle["node/metadata/other"] = 1.0
    files.share_one_name(path, "node/metadata", "first", step=0)
    with pytest.raises(NirRefusal, match="^this NIR file names two members of a group alike$"):
        from_nir(path)


@pytest.mark.parametrize(
    ("plain", "name"),
    [("XforeignXversion", "/foreign/version"), ("innerXvalue", "inner/value"), ("dot", ".\0\0")],
)
def test_a_name_that_is_a_path_is_refused(tmp_path: Path, plain: str, name: str) -> None:
    """HDF5 would follow such a name out of the group, and through a link out of the file."""
    path = files.changed_graph(tmp_path / "graph.nir", files.external_version)
    with h5py.File(path, "a") as handle:
        handle["foreign"] = h5py.ExternalLink(str(tmp_path / "foreign.h5"), "/")
        handle["node/metadata/inner/value"] = 1.0
        handle["node/metadata/" + plain] = 2.0
        del handle["version"]
        handle["version"] = nir.version
    admit_nir_file(path)
    files.replace_once(path, plain.encode() + b"\0", name.encode() + b"\0")
    with pytest.raises(NirRefusal, match="^this NIR file holds a member whose name is a path$"):
        from_nir(path)


def _admit_in_a_child(path: Path, *, spare_bytes: int) -> dict[str, object]:
    """Check a file in a process that may take so much more memory than after its start."""
    return run_child(
        "import json, resource, sys\n"
        "from sc_neurocore.nir_bridge.file_admission import admit_nir_file\n"
        "used = int(open('/proc/self/status').read().split('VmData:')[1].split()[0]) * 1024\n"
        "resource.setrlimit(resource.RLIMIT_DATA, (used + int(sys.argv[2]),) * 2)\n"
        "try:\n"
        "    admit_nir_file(sys.argv[1])\n"
        "    print(json.dumps({'admitted': True}))\n"
        "except (MemoryError, OSError, RuntimeError, ValueError) as error:\n"
        "    print(json.dumps({type(error).__name__: str(error)}))\n",
        arguments=(str(path), str(spare_bytes)),
    )


def test_long_names_are_not_collected_before_they_are_refused(tmp_path: Path) -> None:
    """The check of 30 MB of names needs the memory of one of them."""
    path = files.write_graph(tmp_path / "graph.nir")
    with h5py.File(path, "a", libver="latest") as handle:
        many = handle.create_group("node/metadata/many")
        for index in range(500):
            many[f"{index}" + "n" * 60_000] = h5py.SoftLink("/node")
    reason = "this NIR file holds a member whose path is longer than 4096 bytes"
    assert _admit_in_a_child(path, spare_bytes=15_000_000) == {"NirRefusal": reason}


@pytest.mark.parametrize(
    ("compression", "answer"),
    [
        (None, {"admitted": True}),
        (
            "gzip",
            {
                "NirRefusal": "this NIR file is longer than the memory that is left "
                "to check its chunks"
            },
        ),
    ],
)
def test_only_chunks_take_memory_of_the_length_of_the_file(
    tmp_path: Path, compression: str | None, answer: dict[str, object]
) -> None:
    """A long file whose values are short is read, or refused where its check has no room."""
    path = tmp_path / "graph.nir"
    nir.write(path, files.population_graph(), compression=compression)
    os.truncate(path, 4_000_000_000)
    assert _admit_in_a_child(path, spare_bytes=200_000_000) == answer


def _stated(path: Path) -> int:
    """Return the memory that the values take before their texts are measured."""
    with pytest.raises(NirRefusal, match=TOO_LARGE) as refusal:
        admit_nir_file(path, max_bytes=0)
    return int(str(refusal.value).split("at least ")[1].split()[0])


@pytest.mark.parametrize(
    ("values", "each"),
    [
        (np.zeros(1000, "u1"), 8),
        (np.zeros(1000, "f8"), 8),
        (np.zeros(1000, "c16"), 16),
        (["text"] * 1000, 64),
    ],
    ids=["byte", "double", "complex", "text"],
)
def test_a_value_counts_by_its_size_in_memory(tmp_path: Path, values: Any, each: int) -> None:
    """A small number becomes a double, and a text is an object besides its characters."""
    path = files.write_graph(tmp_path / "graph.nir")
    before = _stated(path)
    with h5py.File(path, "a") as handle:
        handle["node/metadata/values"] = values
    assert _stated(path) - before == 1000 * each


def test_the_limit_itself_is_admitted(tmp_path: Path) -> None:
    """One byte less than the values take is refused, the exact number is not."""
    path = files.write_graph(tmp_path / "graph.nir")
    stated = _stated(path)
    with pytest.raises(NirRefusal, match=TOO_LARGE) as refusal:
        admit_nir_file(path, max_bytes=stated)
    needed = int(str(refusal.value).split("at least ")[1].split()[0])
    assert needed > stated
    texts = b"".join(
        name.encode()
        for name in [
            *("Input", "LIF", "Linear", "LIF", "Output", "NIRGraph", nir.version),
            *(name for edge in files.population_graph().edges for name in edge),
        ]
    )
    admit_nir_file(path, max_bytes=stated + len(texts))
    with pytest.raises(NirRefusal, match=TOO_LARGE):
        admit_nir_file(path, max_bytes=stated + len(texts) - 1)


def test_chunks_outside_the_shape_are_not_read(tmp_path: Path) -> None:
    """A dataset that lost three of its four chunks to a smaller shape keeps the first."""
    path = files.write_graph(tmp_path / "graph.nir")
    with h5py.File(path, "a") as handle:
        handle.create_dataset("node/metadata/many", data=np.arange(48_611.0), chunks=(12_345,))
    files.replace_once(path, struct.pack("<QQ", 48_611, 48_611), struct.pack("<QQ", 12_345, 12_345))
    admit_nir_file(path)
    np.testing.assert_array_equal(nir.read(path).metadata["many"], np.arange(12_345.0))


@pytest.mark.parametrize("damage", ["one_chunk_named_four_times", "endless_chunk_index"])
def test_a_chunk_that_its_index_does_not_lead_to_is_refused(tmp_path: Path, damage: str) -> None:
    """The number of the entries of an index does not tell that every chunk is there."""
    path = getattr(indexes, damage)(tmp_path / "graph.nir")
    with pytest.raises(NirRefusal, match="/w/weight' in this NIR file is not stored in full"):
        from_nir(path)


def test_an_index_is_not_walked(tmp_path: Path) -> None:
    """Every chunk is looked up once, in an index that leads to each of them 64**5 times."""
    path = indexes.index_with_levels(tmp_path / "graph.nir", 5)
    np.testing.assert_array_equal(from_nir(path).nodes["w"].weight, np.full((2, 2), 0.5))


@pytest.mark.parametrize("compression", [None, "gzip"])
def test_one_block_for_every_chunk_is_refused(tmp_path: Path, compression: str | None) -> None:
    """A small file can state the same long block for all chunks of a dataset."""
    path = indexes.one_block_for_64_chunks(tmp_path / "graph.nir", compression=compression)
    with pytest.raises(NirRefusal, match="^this NIR file states more stored bytes than it has$"):
        from_nir(path)


@pytest.mark.parametrize("compression", [None, "gzip"])
def test_a_file_is_longer_than_its_stored_blocks(tmp_path: Path, compression: str | None) -> None:
    """Blocks that are together as long as the file leave no room for its head."""
    path = indexes.one_block_for_64_chunks(tmp_path / "graph.nir", compression=compression)
    sizes: list[int] = []

    def measure(_name: str, member: h5py.Group | h5py.Dataset) -> None:
        if isinstance(member, h5py.Dataset) and member.chunks is not None:
            sizes.append(member.id.get_storage_size())

    with h5py.File(path) as handle:
        handle["node"].visititems(measure)
    os.truncate(path, sum(sizes))
    with pytest.raises(NirRefusal, match="^this NIR file states more stored bytes than it has$"):
        admit_nir_file(path)
    os.truncate(path, sum(sizes) + 1)
    admit_nir_file(path)


def test_one_block_for_many_datasets_is_refused(tmp_path: Path) -> None:
    """The stored bytes are counted for the whole file and not for each dataset."""
    path = indexes.one_block_for_64_datasets(tmp_path / "graph.nir")
    with h5py.File(path) as handle:
        values = {handle[f"node/metadata/part{number}"][()].tobytes() for number in range(64)}
    assert len(values) == 1
    with pytest.raises(NirRefusal, match="^this NIR file states more stored bytes than it has$"):
        from_nir(path)


def test_a_block_is_not_inflated_beyond_its_chunk(tmp_path: Path) -> None:
    """Fifty million zeros in a short block take no memory before the file is refused."""
    path = files.changed_graph(tmp_path / "graph.nir", files.long_gzip)
    tracemalloc.start()
    try:
        with pytest.raises(NirRefusal, match="has a stored block that does not fill its chunk$"):
            from_nir(path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 10_000_000


@pytest.mark.parametrize("compression", [None, "gzip"])
def test_a_block_longer_than_the_file_is_refused(tmp_path: Path, compression: str | None) -> None:
    """HDF5 would take memory for the stated length, or write that much into less memory."""
    path = files.write_graph(tmp_path / "graph.nir")
    with h5py.File(path, "a") as handle:
        long = handle.create_dataset(
            "node/metadata/long", data=np.arange(4.0), chunks=(4,), compression=compression
        )
        chunk = long.id.get_chunk_info(0)
    # The index of the chunks holds the length, the filter mask, the corner and the place.
    stated = [
        struct.pack("<IIQQQ", length, 0, 0, 0, chunk.byte_offset)
        for length in (chunk.size, 2**32 - 8)
    ]
    files.replace_once(path, *stated)
    with pytest.raises(NirRefusal, match="/long' in this NIR file is not stored in full"):
        from_nir(path)


@pytest.mark.parametrize("filters", [("gzip",), ("checksum", "gzip"), ("gzip", "checksum")])
@pytest.mark.parametrize("shape", [(5, 7), (4, 7), (4, 8)])
@pytest.mark.parametrize("cut_unfiltered", [False, True])
def test_a_chunk_that_the_shape_cuts_is_read_in_both_forms(
    tmp_path: Path, cut_unfiltered: bool, shape: tuple[int, int], filters: tuple[str, ...]
) -> None:
    """HDF5 can store such a chunk with its filters or without; both hold the values."""
    weight = np.random.default_rng(5).normal(size=shape).astype("f4")
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array(shape[1:])}),
            "w": nir.Linear(weight=weight),
            "output": nir.Output(output_type={"output": np.array(shape[:1])}),
        },
        edges=[("input", "w"), ("w", "output")],
    )
    path = tmp_path / "graph.nir"
    nir.write(path, graph)
    texts = ["one", "two", "three", "four", "five"][: shape[0]]
    with h5py.File(path, "a", libver="latest") as handle:
        del handle[files.WEIGHT]
        handle.create_group("node/metadata")
        for name, values, chunks, order in (
            (files.WEIGHT, weight, (2, 4), filters),
            ("node/metadata/texts", texts, (3,), ("gzip",)),
        ):
            files.chunked_values(
                handle, name, values, chunks, *order, cut_unfiltered=cut_unfiltered
            )
    np.testing.assert_array_equal(from_nir(path).nodes["w"].weight, weight)


def test_members_that_hold_no_values_do_not_matter(tmp_path: Path) -> None:
    """An empty dataset and a stored datatype are no reason to refuse a graph."""
    path = files.write_graph(tmp_path / "graph.nir")
    with h5py.File(path, "a") as handle:
        metadata = handle.create_group("node/metadata")
        metadata["nothing"] = h5py.Empty("f4")
        metadata["none"] = np.zeros((0, 2), dtype=h5py.string_dtype())
        metadata.create_dataset(
            "no rows", (0, 7), "f8", maxshape=(None, 7), chunks=(2, 3), compression="gzip"
        )
        metadata["kind"] = np.dtype("f4")
    assert set(from_nir(path).nodes) == set(files.population_graph().nodes)


def _write_weight(
    path: Path, weight: Any, first_block: bytes | None, *, userblock: int, **storage: Any
) -> None:
    """Write a graph of one weight whose first chunk is, if given, a block without filters."""
    with h5py.File(path, "w", userblock_size=userblock) as handle:
        handle["version"] = nir.version
        node = handle.create_group("node")
        node["type"] = "NIRGraph"
        node["edges"] = [["input", "w"], ["w", "output"]]
        for name, kind, axis in (("input", "Input", 1), ("output", "Output", 0)):
            node[f"nodes/{name}/type"] = kind
            node[f"nodes/{name}/shape"] = np.array([weight.shape[axis]])
        node["nodes/w/type"] = "Linear"
        stored = node.create_dataset("nodes/w/weight", data=weight, **storage)
        if first_block is not None:
            all_filters = (1 << stored.id.get_create_plist().get_nfilters()) - 1
            stored.id.write_direct_chunk((0, 0), first_block, filter_mask=all_filters)


@settings(max_examples=60, deadline=None)
@given(
    shape=st.tuples(st.integers(1, 9), st.integers(1, 9)),
    chunk=st.tuples(st.integers(1, 9), st.integers(1, 9)),
    gzip=st.none() | st.integers(0, 9),
    shuffle=st.booleans(),
    fletcher32=st.booleans(),
    userblock=st.sampled_from([0, 512]),
    seed=st.integers(0, 2**32 - 1),
    lost=st.integers(1, 7),
)
def test_every_ordinary_form_is_read_and_a_shorter_block_never(
    tmp_path_factory: pytest.TempPathFactory,
    shape: tuple[int, int],
    chunk: tuple[int, int],
    gzip: int | None,
    shuffle: bool,
    fletcher32: bool,
    userblock: int,
    seed: int,
    lost: int,
) -> None:
    """The weights arrive as they were stored, with their filters or without."""
    weight = np.random.default_rng(seed).normal(size=shape)
    chunks = (min(shape[0], chunk[0]), min(shape[1], chunk[1]))
    storage: dict[str, Any] = {"chunks": chunks, "shuffle": shuffle, "fletcher32": fletcher32}
    if gzip is not None:
        storage |= {"compression": "gzip", "compression_opts": gzip}
    path = tmp_path_factory.mktemp("forms") / "graph.nir"
    _write_weight(path, weight, None, userblock=userblock, **storage)
    np.testing.assert_array_equal(from_nir(path).nodes["w"].weight, weight)

    zeros = np.zeros(chunks).tobytes()
    _write_weight(path, weight, zeros, userblock=userblock, **storage)
    weight[: chunks[0], : chunks[1]] = 0.0
    np.testing.assert_array_equal(from_nir(path).nodes["w"].weight, weight)

    _write_weight(path, weight, zeros[:-lost], userblock=userblock, **storage)
    with pytest.raises(NirRefusal, match="has a stored block that does not fill its chunk"):
        from_nir(path)
