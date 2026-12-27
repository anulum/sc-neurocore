# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Loading of SHD recordings from real HDF5 files

"""Load SHD files in the published layout: times in seconds, one ragged array per sample."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import pytest

from sc_neurocore.datasets.loaders import load_shd


def write_split(
    path: Path, samples: Sequence[tuple[Sequence[float], Sequence[int]]], labels: Sequence[int]
) -> None:
    """Write one split of SHD as its publisher does.

    Parameters
    ----------
    path : Path
        The file to write.
    samples : Sequence[tuple[Sequence[float], Sequence[int]]]
        Spike times in seconds and unit numbers of each sample.
    labels : Sequence[int]
        The class of each sample.
    """
    with h5py.File(path, "w") as handle:
        count = (len(samples),)
        times = handle.create_dataset("spikes/times", count, dtype=h5py.vlen_dtype(np.float32))
        units = handle.create_dataset("spikes/units", count, dtype=h5py.vlen_dtype(np.int32))
        for index, (seconds, channels) in enumerate(samples):
            times[index] = np.array(seconds, dtype=np.float32)
            units[index] = np.array(channels, dtype=np.int32)
        handle.create_dataset("labels", data=np.array(labels, dtype=np.uint16))


def events(sample: np.ndarray) -> list[tuple[int, int]]:
    """Return the set bins of a sample as pairs of time step and channel."""
    return [(int(step), int(channel)) for step, channel in np.argwhere(sample)]


@pytest.mark.parametrize(("train", "name"), [(True, "shd_train.h5"), (False, "shd_test.h5")])
def test_each_split_loads_its_own_file(tmp_path: Path, train: bool, name: str) -> None:
    """Each sample ends after its last spike; one without spikes fills the window with silence."""
    recorded = [([0.001, 0.0035], [10, 699]), ([], []), ([0.0], [0])]
    write_split(tmp_path / name, recorded, [4, 19, 0])

    samples, labels = load_shd(root=tmp_path, train=train, dt_ms=1.0, T=6)

    assert (labels.tolist(), labels.dtype) == ([4, 19, 0], np.dtype(np.int64))
    assert [sample.shape for sample in samples] == [(5, 700), (6, 700), (1, 700)]
    assert [events(sample) for sample in samples] == [[(1, 10), (3, 699)], [], [(0, 0)]]


def test_spikes_after_the_window_are_dropped_instead_of_piled_up(tmp_path: Path) -> None:
    """Of spikes at 1, 3, 9 and 20 ms, a window of five bins of 1 ms keeps two."""
    write_split(tmp_path / "shd_train.h5", [([0.001, 0.003, 0.009, 0.020], [10, 11, 12, 13])], [4])

    (sample,), _ = load_shd(root=tmp_path, train=True, dt_ms=1.0, T=5)

    assert sample.shape == (5, 700)
    assert events(sample) == [(1, 10), (3, 11)]


@pytest.mark.parametrize("late", [9.3e15, 3e38])
def test_a_spike_later_than_any_step_number_is_dropped(tmp_path: Path, late: float) -> None:
    """The step of 9.3e15 s is above the largest 64-bit integer and after the window, like 125 ms."""
    write_split(tmp_path / "shd_train.h5", [([0.0625, 0.125, late], [10, 11, 12])], [4])

    (sample,), _ = load_shd(root=tmp_path, train=True, dt_ms=1.0, T=125)

    assert sample.shape == (125, 700)
    assert events(sample) == [(62, 10)]


@pytest.mark.filterwarnings("ignore:overflow encountered in divide:RuntimeWarning")
def test_a_spike_without_a_finite_step_is_refused(tmp_path: Path) -> None:
    """A step so short that the quotient overflows leaves the spike no place in a raster."""
    write_split(tmp_path / "shd_train.h5", [([0.001, 3e38], [10, 11])], [4])
    with pytest.raises(
        ValueError, match="has a spike time that is negative or not finite in steps of dt_ms"
    ):
        load_shd(root=tmp_path, dt_ms=1e-300, T=5)


@pytest.mark.parametrize(
    ("recording", "fault"),
    [
        pytest.param(([0.001, 0.002], [3, 700]), "a unit outside 0 to 699", id="unit-too-high"),
        pytest.param(([0.001], [-1]), "a unit outside 0 to 699", id="negative-unit"),
        pytest.param(([-0.001], [3]), "a spike time that is negative", id="negative-time"),
        pytest.param(([float("nan")], [3]), "a spike time that is negative or not", id="no-time"),
        pytest.param(([0.001, 0.002], [3]), "2 spike times for 1 units", id="a-unit-missing"),
    ],
)
def test_a_recording_that_fits_no_raster_is_refused(
    tmp_path: Path, recording: tuple[list[float], list[int]], fault: str
) -> None:
    """Name the file, the recording and its fault instead of moving a spike to another place."""
    write_split(tmp_path / "shd_train.h5", [([0.0], [0]), recording], [0, 1])
    with pytest.raises(ValueError, match=rf"shd_train\.h5: recording 1 has {fault}"):
        load_shd(root=tmp_path)


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    """The refusal names the file of the split that was asked for."""
    write_split(tmp_path / "shd_train.h5", [([0.0], [0])], [0])
    with pytest.raises(FileNotFoundError, match=r"shd_test\.h5 not found"):
        load_shd(root=tmp_path, train=False, synthetic=False)
