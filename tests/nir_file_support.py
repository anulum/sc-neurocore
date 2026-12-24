# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — NIR files that do not hold their own values, for tests

"""Write real NIR files and change how HDF5 stores a part of them."""

from __future__ import annotations

import ctypes
import struct
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import h5py
import nir
import numpy as np

#: Weights of the file next to the graph. No answer about the graph may hold them.
FOREIGN = np.array([[41.5, 42.25], [43.75, 44.125]], dtype=np.float32)
WEIGHT = "node/nodes/w/weight"


def population_graph() -> nir.NIRGraph:
    """Return two populations of two neurons that a weight of one value joins.

    Returns
    -------
    nir.NIRGraph
        A graph that both the Studio importer and the compiler accept.
    """
    width = np.array([2])
    neuron = {
        "tau": np.full(2, 20.0),
        "r": np.ones(2),
        "v_leak": np.zeros(2),
        "v_threshold": np.ones(2),
        "v_reset": np.zeros(2),
    }
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": width}),
            "a": nir.LIF(**neuron),
            "w": nir.Linear(weight=np.full((2, 2), 0.5, dtype=np.float32)),
            "b": nir.LIF(**neuron),
            "output": nir.Output(output_type={"output": width}),
        },
        edges=[("input", "a"), ("a", "w"), ("w", "b"), ("b", "output")],
    )


def write_graph(path: Path) -> Path:
    """Write :func:`population_graph` as NIR writes it.

    Parameters
    ----------
    path : Path
        File to write.

    Returns
    -------
    Path
        The same path.
    """
    nir.write(path, population_graph())
    return path


def wide_graph(kind: str) -> nir.NIRGraph:
    """Return a small graph whose one operator is large as a matrix.

    Parameters
    ----------
    kind : str
        ``Conv1d``, ``Conv2d``, ``SumPool2d`` or ``AvgPool2d``.

    Returns
    -------
    nir.NIRGraph
        Input, the operator, one population and output. The matrix of the operator has
        more than the 1,048,576 weights that one weight ROM may hold.
    """
    window = {"kernel_size": np.array([20, 20]), "stride": np.array([1, 1])}
    window["padding"] = np.array([0, 0])
    plain: dict[str, Any] = {"stride": 1, "padding": 0, "dilation": 1, "groups": 1}
    plain["bias"] = np.zeros(1)
    operator: nir.NIRNode
    source: tuple[int, ...]
    target: tuple[int, ...]
    if kind == "Conv1d":
        operator = nir.Conv1d(input_shape=2000, weight=np.ones((1, 1, 1000)), **plain)
        source, target = (1, 2000), (1, 1001)
    elif kind == "Conv2d":
        operator = nir.Conv2d(input_shape=(40, 40), weight=np.ones((1, 1, 10, 10)), **plain)
        source, target = (1, 40, 40), (1, 31, 31)
    else:
        operator = {"SumPool2d": nir.SumPool2d, "AvgPool2d": nir.AvgPool2d}[kind](**window)
        source, target = (1, 60, 60), (1, 41, 41)
    neuron = {name: np.ones(target) for name in ("tau", "r", "v_threshold")}
    neuron |= {name: np.zeros(target) for name in ("v_leak", "v_reset")}
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array(source)}),
            "wide": operator,
            "lif": nir.LIF(**neuron),
            "output": nir.Output(output_type={"output": np.array(target)}),
        },
        edges=[("input", "wide"), ("wide", "lif"), ("lif", "output")],
    )


def _foreign_file(path: Path) -> Path:
    """Write the file next to the graph, whose values the graph must not reach."""
    foreign = path.with_name("foreign.h5")
    with h5py.File(foreign, "w") as handle:
        handle["weight"] = FOREIGN
        handle["version"] = "foreign-version"
        nir_graph = handle.create_group("node")
        nir_graph["type"] = "Linear"
        nir_graph["weight"] = FOREIGN
    path.with_name("foreign.bin").write_bytes(FOREIGN.tobytes())
    return foreign


def external_link(handle: h5py.File, path: Path) -> None:
    """Replace the weight by a link to the weight of another file."""
    del handle[WEIGHT]
    handle[WEIGHT] = h5py.ExternalLink(str(_foreign_file(path)), "/weight")


def external_version(handle: h5py.File, path: Path) -> None:
    """Replace the version by a link to the version of another file."""
    del handle["version"]
    handle["version"] = h5py.ExternalLink(str(_foreign_file(path)), "/version")


def external_graph(handle: h5py.File, path: Path) -> None:
    """Replace the whole graph by a link to a node of another file."""
    del handle["node"]
    handle["node"] = h5py.ExternalLink(str(_foreign_file(path)), "/node")


def external_storage(handle: h5py.File, path: Path) -> None:
    """Keep the shape of the weight here and its bytes in another file."""
    _foreign_file(path)
    del handle[WEIGHT]
    handle.create_dataset(
        WEIGHT,
        shape=(2, 2),
        dtype="f4",
        external=[(str(path.with_name("foreign.bin")), 0, FOREIGN.nbytes)],
    )


def virtual_weight(handle: h5py.File, path: Path) -> None:
    """Compose the weight of the dataset of another file."""
    layout = h5py.VirtualLayout(shape=(2, 2), dtype="f4")
    layout[...] = h5py.VirtualSource(str(_foreign_file(path)), "weight", shape=(2, 2))
    del handle[WEIGHT]
    handle.create_virtual_dataset(WEIGHT, layout)


def soft_link(handle: h5py.File, _path: Path) -> None:
    """Name a parameter of one population as the parameter of the other."""
    del handle["node/nodes/b/tau"]
    handle["node/nodes/b/tau"] = h5py.SoftLink("/node/nodes/a/tau")


def loop(handle: h5py.File, _path: Path) -> None:
    """Hang the graph below itself."""
    handle["node/metadata/again"] = handle["node"]


def root_again(handle: h5py.File, _path: Path) -> None:
    """Hang the whole file below its graph."""
    handle["node/metadata/again"] = handle["/"]


def shared_group(handle: h5py.File, _path: Path) -> None:
    """Give one group two names, on two levels."""
    inner = handle.create_group("node/metadata/inner")
    inner["value"] = 1.0
    outer = handle.create_group("node/metadata/outer")
    outer["left"] = inner


def shared_values(handle: h5py.File, _path: Path) -> None:
    """Give one parameter a second name, under which it would be read again."""
    handle["node/metadata/tau"] = handle["node/nodes/a/tau"]


def nested_graph_twice(handle: h5py.File, _path: Path) -> None:
    """Name one nested graph as two nodes."""
    handle.copy("node", handle["node/nodes"], name="first")
    handle["node/nodes/second"] = handle["node/nodes/first"]


def stated_values(handle: h5py.File, _path: Path) -> None:
    """State a weight of 10,000 by 10,000 values and store none of them."""
    del handle[WEIGHT]
    handle.create_dataset(WEIGHT, shape=(10_000, 10_000), dtype="f4", chunks=(1000, 1000))


def unwritten_values(handle: h5py.File, _path: Path) -> None:
    """State the four values of the weight and store none of them."""
    del handle[WEIGHT]
    handle.create_dataset(WEIGHT, shape=(2, 2), dtype="f4")


def missing_chunk(handle: h5py.File, _path: Path) -> None:
    """Store one of the two chunks of the weight."""
    del handle[WEIGHT]
    weight = handle.create_dataset(WEIGHT, shape=(2, 2), dtype="f4", chunks=(1, 2))
    weight[0] = 0.5


def wrapping_shape(handle: h5py.File, _path: Path) -> None:
    """State so many values that their number is 0 in 64 bits."""
    del handle[WEIGHT]
    handle.create_dataset(WEIGHT, shape=(2**32, 2**32), dtype="f4", chunks=(2**15, 2**15))


def beyond_the_host(handle: h5py.File, _path: Path) -> None:
    """State 2**50 numbers, more than any host holds and fewer than 64 bits can count."""
    del handle[WEIGHT]
    handle.create_dataset(WEIGHT, shape=(2**25, 2**25), dtype="f4", chunks=(2**15, 2**15))


def tiny_chunks(handle: h5py.File, _path: Path) -> None:
    """State a small weight that is cut into 100,000 chunks."""
    del handle[WEIGHT]
    handle.create_dataset(WEIGHT, shape=(100_000,), dtype="u1", chunks=(1,))


def oversized_chunk(handle: h5py.File, _path: Path) -> None:
    """Keep the four values of the weight in a chunk with room for 100 million."""
    del handle[WEIGHT]
    handle.create_dataset(
        WEIGHT, shape=(2, 2), maxshape=(None, None), dtype="f4", chunks=(10_000, 10_000)
    )


def wide_items(handle: h5py.File, _path: Path) -> None:
    """State ten values, each of them an array of two million numbers."""
    dtype = np.dtype(("f8", (2_000_000,)))
    handle.create_dataset("node/metadata/wide", shape=(10,), dtype=dtype, chunks=(1,))


def _raw_chunk(content: bytes, *, skipped: int = 0, **storage: object) -> Callable[..., None]:
    def change(handle: h5py.File, _path: Path) -> None:
        del handle[WEIGHT]
        weight = handle.create_dataset(WEIGHT, shape=(2, 2), dtype="f4", chunks=(2, 2), **storage)
        weight.id.write_direct_chunk((0, 0), content, filter_mask=skipped)

    return change


#: One value where the shape of the weight has room for four.
SHORT = np.float32(0.5).tobytes()
FULL = np.full(4, 0.5, dtype=np.float32).tobytes()

short_chunk = _raw_chunk(SHORT)
long_chunk = _raw_chunk(FULL + SHORT)
short_gzip = _raw_chunk(zlib.compress(SHORT), compression="gzip")
short_unfiltered = _raw_chunk(SHORT, skipped=1, compression="gzip")
gzip_read_as_values = _raw_chunk(zlib.compress(FULL, 0), skipped=1, compression="gzip")
long_gzip = _raw_chunk(zlib.compress(FULL + bytes(50_000_000), 9), compression="gzip")
longer_gzip = _raw_chunk(zlib.compress(FULL + bytes(1)), compression="gzip")
cut_gzip = _raw_chunk(zlib.compress(FULL)[:6], compression="gzip")
no_gzip = _raw_chunk(b"not a gzip block", compression="gzip")
lzf_chunk = _raw_chunk(b"\x0f" + FULL, compression="lzf")


def _plan(chunks: tuple[int, ...], *filters: str) -> h5py.h5p.PropDCID:
    """Return a plan of storage with filters in an order that h5py does not offer."""
    plan = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    plan.set_chunk(chunks)
    for name in filters:
        if name == "gzip":
            plan.set_deflate(9)
        else:
            plan.set_fletcher32()
    return plan


def _packed_chunk(content: bytes, *filters: str) -> Callable[..., None]:
    def change(handle: h5py.File, _path: Path) -> None:
        del handle[WEIGHT]
        kind, space = h5py.h5t.NATIVE_FLOAT, h5py.h5s.create_simple((2, 2))
        parent = handle["node/nodes/w"].id
        weight = h5py.h5d.create(parent, b"weight", kind, space, _plan((2, 2), *filters))
        weight.write_direct_chunk((0, 0), content)

    return change


#: A small gzip block and fifty million zeros behind it, packed into another one.
double_gzip = _packed_chunk(
    zlib.compress(zlib.compress(FULL) + bytes(50_000_000), 9), "gzip", "gzip"
)
#: The room of the checksum does not hide what follows it.
long_gzip_with_checksum = _packed_chunk(
    zlib.compress(FULL + bytes(50_000_000), 9), "checksum", "gzip"
)


def chunked_values(
    handle: h5py.File,
    name: str,
    values: Any,
    chunks: tuple[int, ...],
    *filters: str,
    cut_unfiltered: bool = False,
    fill: float = 0.0,
) -> h5py.Dataset:
    """Write values in filtered chunks by the newest layout of HDF5.

    Parameters
    ----------
    handle : h5py.File
        File to write to.
    name : str
        Full name of the dataset, whose group exists.
    values : Any
        Numbers or texts of any shape.
    chunks : tuple[int, ...]
        Shape of a chunk.
    *filters : str
        ``gzip`` and ``checksum``, in the order in which HDF5 applies them.
    cut_unfiltered : bool, default=False
        Whether the chunks that the shape cuts are stored without the filters. h5py has
        no call for this setting of HDF5.
    fill : float, default=0.0
        Number that HDF5 puts where a number is not stored.

    Returns
    -------
    h5py.Dataset
        The written dataset.
    """
    values = np.asarray(values)
    text = values.dtype.kind in "OU"
    plan = _plan(chunks, *filters)
    if cut_unfiltered:
        hdf5 = ctypes.CDLL(h5py.h5p.__file__)
        assert hdf5.H5Pset_chunk_opts(ctypes.c_int64(plan.id), ctypes.c_uint(2)) == 0
    if fill:
        plan.set_fill_value(np.array(fill, dtype=values.dtype))
    parent, _, last = name.rpartition("/")
    dataset = h5py.Dataset(
        h5py.h5d.create(
            handle[parent].id,
            last.encode(),
            h5py.h5t.py_create(h5py.string_dtype() if text else values.dtype, logical=True),
            h5py.h5s.create_simple(values.shape, (h5py.h5s.UNLIMITED,) * values.ndim),
            plan,
        )
    )
    dataset[...] = values.astype(object) if text else values
    return dataset


def _gzip_in_a_cut_chunk(fill: float) -> Callable[..., None]:
    def change(handle: h5py.File, _path: Path) -> None:
        del handle[WEIGHT]
        ones = np.ones((2, 2), "f4")
        weight = chunked_values(
            handle, WEIGHT, ones, (3, 3), "gzip", cut_unfiltered=True, fill=fill
        )
        weight.id.write_direct_chunk((0, 0), zlib.compress(np.ones(9, "f4").tobytes()))

    return change


#: Good gzip blocks where the file says that there is no gzip.
cut_gzip_read_as_values = _gzip_in_a_cut_chunk(0.0)
filled_gzip_read_as_values = _gzip_in_a_cut_chunk(7.0)


def _metadata_texts(handle: h5py.File, count: int, **storage: object) -> h5py.Dataset:
    handle.require_group("node/metadata")
    return handle.create_dataset(
        "node/metadata/texts", shape=(count,), dtype=h5py.string_dtype(), chunks=(count,), **storage
    )


def repeated_text(handle: h5py.File, _path: Path) -> None:
    """Refer 400 times to one stored text of half a million characters."""
    texts = _metadata_texts(handle, 400, compression="gzip")
    texts[0] = "x" * 500_000
    stored = zlib.decompress(texts.id.read_direct_chunk((0,))[1])
    texts.id.write_direct_chunk((0,), zlib.compress(stored[:16] * 400))


def overlong_text(handle: h5py.File, _path: Path) -> None:
    """State four thousand million characters for a text of three."""
    texts = _metadata_texts(handle, 1)
    texts[0] = "abc"
    stored = texts.id.read_direct_chunk((0,))[1]
    texts.id.write_direct_chunk((0,), (2**32 - 16).to_bytes(4, "little") + stored[4:])


def missing_texts(handle: h5py.File, _path: Path) -> None:
    """Leave a chunk of texts out, which HDF5 replaces by its fill value."""
    _metadata_texts(handle, 4)


def shuffled_texts(handle: h5py.File, _path: Path) -> None:
    """Store texts through a filter that is made for numbers."""
    _metadata_texts(handle, 2, shuffle=True)[...] = ["ab", "c"]


def compact_text(handle: h5py.File, _path: Path) -> None:
    """Store texts inside the description of their dataset."""
    plan = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    plan.set_layout(h5py.h5d.COMPACT)
    kind = h5py.h5t.py_create(h5py.string_dtype(), logical=True)
    parent = handle.require_group("node/metadata")
    space = h5py.h5s.create_simple((2,))
    texts = h5py.Dataset(h5py.h5d.create(parent.id, b"texts", kind, space, plan))
    texts[...] = ["ab", "c"]


def sequences(handle: h5py.File, _path: Path) -> None:
    """Store sequences of numbers, which have no fixed size."""
    handle.require_group("node/metadata")
    values = handle.create_dataset(
        "node/metadata/sequences", shape=(1,), dtype=h5py.vlen_dtype(np.float64)
    )
    values[0] = np.ones(3)


def long_name(handle: h5py.File, _path: Path) -> None:
    """Give a member a path of 4,097 bytes."""
    handle["node/metadata/" + "n" * (4097 - len("/node/metadata/"))] = 1.0


def changed_graph(path: Path, change: Callable[[h5py.File, Path], None]) -> Path:
    """Write :func:`population_graph` and change how a part of it is stored.

    Parameters
    ----------
    path : Path
        File to write.
    change : Callable[[h5py.File, Path], None]
        One of the changes of this module; it receives the open file and its path.

    Returns
    -------
    Path
        The same path.
    """
    write_graph(path)
    # Only the newest layout of HDF5 can store a cut chunk without its filters.
    newest = change in (cut_gzip_read_as_values, filled_gzip_read_as_values)
    with h5py.File(path, "a", libver="latest" if newest else "earliest") as handle:
        handle.require_group("node/metadata")
        change(handle, path)
    return path


def replace_once(path: Path, old: bytes, new: bytes) -> None:
    """Replace bytes that occur once in a file.

    Parameters
    ----------
    path : Path
        File to change.
    old : bytes
        Bytes to look for.
    new : bytes
        Bytes of the same length to write in their place.

    Raises
    ------
    ValueError
        If the bytes do not occur exactly once.
    """
    content = path.read_bytes()
    if content.count(old) != 1 or len(old) != len(new):
        raise ValueError(f"{content.count(old)} places for {len(old)} and {len(new)} bytes")
    path.write_bytes(content.replace(old, new))


def share_one_name(path: Path, group: str, name: str, *, step: int) -> None:
    """Let every member of a group point into the place where one of their names is stored.

    Parameters
    ----------
    path : Path
        File in the earliest layout of HDF5.
    group : str
        Group whose members lose their own names.
    name : str
        Name of the member whose name the others get.
    step : int
        How many more letters of the name each further member leaves out.
    """
    with h5py.File(path, "r") as handle:
        members = handle[group]
        places = {key: h5py.h5o.get_info(member.id).addr for key, member in members.items()}
    content = bytearray(path.read_bytes())
    # Groups list their members in nodes of entries: the place of the name, then of the member.
    found: dict[int, int] = {}
    node = content.find(b"SNOD")
    while node >= 0:
        (count,) = struct.unpack_from("<H", content, node + 6)
        for entry in range(node + 8, node + 8 + 40 * count, 40):
            found[struct.unpack_from("<Q", content, entry + 8)[0]] = entry
        node = content.find(b"SNOD", node + 1)
    (shared,) = struct.unpack_from("<Q", content, found[places[name]])
    for number, place in enumerate(places.values()):
        struct.pack_into("<Q", content, found[place], shared + number * step)
    path.write_bytes(content)
