# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — HDF5 members of the wrong kind are refused by name

"""Read real HDF5 files whose names lead to a dataset, a group or a stored datatype."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore._hdf5 import hdf5_dataset, hdf5_group, hdf5_int64
from sc_neurocore.accel.shd_recordings import read_shd_recording
from sc_neurocore.adapters.sonata import import_sonata_nodes
from sc_neurocore.datasets import load_shd
from sc_neurocore.datasets.manifest import build_manifest
from sc_neurocore.nir_bridge.interchange_notes import read_nir_file_version


@pytest.fixture
def stored(tmp_path: Path) -> Path:
    """Write a file with one member of each kind."""
    path = tmp_path / "members.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("spikes/times", data=np.arange(3.0))
        handle["kind"] = np.dtype("f8")
    return path


def test_a_member_of_the_asked_kind_is_returned(stored: Path) -> None:
    """A path reaches through groups, from the file or from a group in it."""
    with h5py.File(stored, "r") as handle:
        np.testing.assert_array_equal(hdf5_dataset(handle, "spikes/times")[:], [0.0, 1.0, 2.0])
        spikes = hdf5_group(handle, "spikes")
        assert hdf5_dataset(spikes, "times").shape == (3,)


@pytest.mark.parametrize("name", ["spikes", "kind"])
def test_a_group_or_a_datatype_is_not_a_dataset(stored: Path, name: str) -> None:
    """The refusal names the file and the member."""
    refusal = rf"members\.h5: /{name} is not an HDF5 dataset"
    with h5py.File(stored, "r") as handle, pytest.raises(ValueError, match=refusal):
        hdf5_dataset(handle, name)


@pytest.mark.parametrize("name", ["spikes/times", "kind"])
def test_a_dataset_or_a_datatype_is_not_a_group(stored: Path, name: str) -> None:
    """The refusal names the full path of the member."""
    refusal = rf"members\.h5: /{name} is not an HDF5 group"
    with h5py.File(stored, "r") as handle, pytest.raises(ValueError, match=refusal):
        hdf5_group(handle, name)


def test_a_missing_member_stays_a_key_error(stored: Path) -> None:
    """Absence and a wrong kind are different faults."""
    with h5py.File(stored, "r") as handle:
        with pytest.raises(KeyError):
            hdf5_dataset(handle, "spikes/units")
        with pytest.raises(KeyError):
            hdf5_group(handle, "extra")


@pytest.fixture
def grouped_labels(tmp_path: Path) -> Path:
    """Write a recording file of the SHD layout whose labels are a group."""
    path = tmp_path / "shd_train.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("spikes/times", data=np.zeros(1))
        handle.create_dataset("spikes/units", data=np.zeros(1))
        handle.create_dataset("extra/speaker", data=np.zeros(1))
        handle.create_group("labels")
    return path


def test_the_shd_readers_refuse_a_group_in_place_of_the_labels(grouped_labels: Path) -> None:
    """Each reader reports the malformed file, not an error about Python objects."""
    refusal = r"shd_train\.h5: /labels is not an HDF5 dataset"
    with pytest.raises(ValueError, match=refusal):
        load_shd(grouped_labels.parent)
    with pytest.raises(ValueError, match=refusal):
        build_manifest("shd", grouped_labels.parent, version="1")
    with pytest.raises(ValueError, match=refusal):
        read_shd_recording(grouped_labels, 0, backend="numpy")


def _write_labels(path: Path, labels: npt.NDArray[np.generic]) -> Path:
    """Write a recording file of the SHD layout with one spike for each label."""
    with h5py.File(path, "w") as handle:
        for name, dtype in (("times", np.dtype(np.float32)), ("units", np.dtype(np.int32))):
            rows = handle.create_dataset(
                f"spikes/{name}", labels.shape, dtype=h5py.vlen_dtype(dtype)
            )
            for index in range(len(labels)):
                rows[index] = np.zeros(1, dtype=dtype)
        handle["labels"] = labels
    return path


@pytest.mark.parametrize(
    ("labels", "fault"),
    [
        pytest.param(np.array([4.0, np.nan]), "does not hold integers", id="nan"),
        pytest.param(np.array([4.0, 1e19]), "does not hold integers", id="large-float"),
        pytest.param(np.array([4.0, 5.0]), "does not hold integers", id="whole-float"),
        pytest.param(np.array([True, False]), "does not hold integers", id="flag"),
        pytest.param(
            np.array([4, 2**63], dtype=np.uint64),
            "holds 9223372036854775808, which is above int64",
            id="first-above",
        ),
        pytest.param(
            np.array([4, 2**64 - 1], dtype=np.uint64),
            "holds 18446744073709551615, which is above int64",
            id="last-above",
        ),
    ],
)
def test_the_shd_readers_refuse_labels_that_int64_cannot_hold(
    tmp_path: Path, labels: npt.NDArray[np.generic], fault: str
) -> None:
    """Both readers name the file; no recording gets a class that the file does not state."""
    path = _write_labels(tmp_path / "shd_train.h5", labels)
    refusal = rf"shd_train\.h5: /labels {fault}"
    with pytest.raises(ValueError, match=refusal):
        load_shd(tmp_path)
    with pytest.raises(ValueError, match=refusal):
        read_shd_recording(path, 1, backend="numpy")


@pytest.mark.parametrize(
    "stored",
    [
        np.array([-(2**63), 2**63 - 1], dtype=np.int64),
        np.array([0, 2**63 - 1], dtype=np.uint64),
        np.array([-128, 127], dtype=np.int8),
        np.array([0, 65535], dtype=">u2"),
        np.array([], dtype=np.uint16),
    ],
    ids=lambda stored: str(stored.dtype),
)
def test_integers_of_every_width_are_read_as_int64(
    tmp_path: Path, stored: npt.NDArray[np.integer]
) -> None:
    """Each value keeps its size, and only the rows that are asked for are read."""
    path = _write_labels(tmp_path / "shd_train.h5", stored)
    with h5py.File(path, "r") as handle:
        labels = hdf5_dataset(handle, "labels")
        every, last = hdf5_int64(labels, slice(None)), hdf5_int64(labels, slice(1, 2))
    assert every.dtype == np.dtype(np.int64)
    assert (every.tolist(), last.tolist()) == (stored.tolist(), stored.tolist()[1:])


def test_the_nir_reader_refuses_a_group_in_place_of_the_version(tmp_path: Path) -> None:
    """A file whose version is a group states no version that could be read."""
    path = tmp_path / "graph.nir"
    with h5py.File(path, "w") as handle:
        handle.create_group("version")
    with pytest.raises(ValueError, match=r"graph\.nir: /version is not an HDF5 dataset"):
        read_nir_file_version(path)


def test_the_sonata_reader_refuses_a_group_in_place_of_the_node_types(tmp_path: Path) -> None:
    """The refusal names the population that holds the wrong member."""
    path = tmp_path / "nodes.h5"
    with h5py.File(path, "w") as handle:
        handle.attrs["magic"] = np.uint32(0x0A7A)
        handle.attrs["version"] = np.array([0, 1], dtype=np.uint32)
        handle.create_group("nodes/cells/node_type_id")
        handle.create_dataset("nodes/cells/node_group_id", data=np.zeros(1, dtype=np.uint32))
        handle.create_dataset("nodes/cells/node_group_index", data=np.zeros(1, dtype=np.uint64))
        handle.create_group("nodes/cells/0")
    refusal = r"nodes\.h5: /nodes/cells/node_type_id is not an HDF5 dataset"
    with pytest.raises(ValueError, match=refusal):
        import_sonata_nodes(path)
