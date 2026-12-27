# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Neuromorphic dataset loaders with synthetic fallbacks

"""Neuromorphic dataset loaders with explicit synthetic fixtures.

Supports N-MNIST, Spiking Heidelberg Digits (SHD), and DVS-CIFAR10.
Explicit synthetic mode generates reproducible spike patterns for pipeline
testing. Missing real data refuses without synthetic substitution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sc_neurocore.accel.dvs_recordings import read_dvs_recording

from .encoding import poisson_encode

# N-MNIST resolution and download source
_NMNIST_RES = 34
_NMNIST_URL = "https://www.garrickorchard.com/datasets/n-mnist"

# SHD channel count and download source
_SHD_CHANNELS = 700
_SHD_URL = "https://zenkelab.org/datasets/"

# DVS-CIFAR10 resolution and download source
_DVS_CIFAR10_RES = 128
_DVS_CIFAR10_URL = "https://figshare.com/articles/dataset/CIFAR10-DVS/4724671"


def _synthetic_event_dataset(
    n_samples: int,
    spatial_size: int,
    n_classes: int,
    T: int,
    dt_ms: float,
    seed: int,
) -> tuple[list[np.ndarray[Any, Any]], np.ndarray[Any, Any]]:
    """Generate synthetic Poisson-encoded event samples.

    Each class gets a distinct random rate template. Events are returned
    as (N_events, 4) arrays with columns [x, y, polarity, timestamp_ms].
    """
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, n_classes, size=n_samples)
    templates = rng.uniform(0.0, 0.3, size=(n_classes, spatial_size, spatial_size))

    samples: list[np.ndarray[Any, Any]] = []
    for i in range(n_samples):
        rates = templates[labels[i]].ravel()
        spike_train = poisson_encode(rates, T, dt_ms=dt_ms, seed=seed + i + 1)
        timesteps, neuron_ids = np.nonzero(spike_train)
        y_coords, x_coords = np.divmod(neuron_ids, spatial_size)
        polarities = rng.integers(0, 2, size=len(timesteps))
        events = np.column_stack(
            [
                x_coords,
                y_coords,
                polarities,
                timesteps * dt_ms,
            ]
        ).astype(np.float32)
        samples.append(events)

    return samples, labels


def _check_root(root: str | Path, dataset_name: str, url: str) -> Path:
    """Raise FileNotFoundError if *root* does not exist."""
    p = Path(root)
    if p.exists():
        return p
    raise FileNotFoundError(f"{dataset_name}: download from {url} into {p}")


def load_nmnist(
    root: str | Path = "data/nmnist",
    train: bool = True,
    dt_ms: float = 1.0,
    T: int = 300,
    synthetic: bool = False,
    n_samples: int = 100,
    seed: int = 42,
) -> tuple[list[np.ndarray[Any, Any]], np.ndarray[Any, Any]]:
    """Load N-MNIST spiking vision dataset.

    Neuromorphic-MNIST: 34x34 DVS recordings of MNIST digits moved on
    an ATIS sensor via saccadic eye movements. 10 classes.

    Orchard et al., "Converting Static Image Datasets to Spiking
    Neuromorphic Datasets Using Saccades", Front. Neurosci. 2015.

    Parameters
    ----------
    root : str | Path, default='data/nmnist'
        Directory containing the extracted dataset.
    train : bool, default=True
        Load training split if True, test split otherwise.
    dt_ms : float, default=1.0
        Width of one step of the synthetic data in milliseconds.
    T : int, default=300
        Number of steps of the synthetic data.
    synthetic : bool, default=False
        Generate synthetic data instead of reading files.
    n_samples : int, default=100
        Number of synthetic samples to generate.
    seed : int, default=42
        RNG seed for reproducible synthetic data.

    Returns
    -------
    tuple[list[np.ndarray[Any, Any]], np.ndarray[Any, Any]]
        One event array per recording and the class label of each. Real
        recordings use float64 columns [x, y, polarity, timestamp_ms] to avoid
        float32 timestamp rounding before temporal binning.

    Raises
    ------
    FileNotFoundError
        The directory or the one of the split is missing.
    """
    if synthetic:
        return _synthetic_event_dataset(
            n_samples,
            _NMNIST_RES,
            10,
            T,
            dt_ms,
            seed,
        )
    _check_root(root, "N-MNIST", _NMNIST_URL)
    split_dir = Path(root) / ("Train" if train else "Test")
    if not split_dir.exists():
        raise FileNotFoundError(
            f"Expected split directory {split_dir.resolve()}. Download from {_NMNIST_URL}"
        )
    # Real loader: N-MNIST uses .bin files, one per sample, grouped by class
    samples: list[np.ndarray[Any, Any]] = []
    label_list: list[int] = []
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        class_label = int(class_dir.name)
        for bin_file in sorted(class_dir.glob("*.bin")):
            events = _parse_nmnist_bin(bin_file)
            samples.append(events)
            label_list.append(class_label)
    return samples, np.array(label_list, dtype=np.int64)


def _parse_nmnist_bin(path: Path) -> np.ndarray[Any, Any]:
    """Parse a single N-MNIST .bin file into an (N, 4) event array.

    Each event is 40 bits, as published with the dataset (Orchard et al.
    2015): byte 0 is the x address, byte 1 the y address, the top bit of
    byte 2 the polarity, and the remaining 23 bits the timestamp in
    microseconds, most significant first. The 34 x 34 sensor needs six
    address bits per axis, so the addresses are whole bytes. A file that ends
    with an incomplete event raises ``ValueError``.

    Parameters
    ----------
    path : Path
        The recording.

    Returns
    -------
    np.ndarray[Any, Any]
        Columns ``[x, y, polarity, timestamp_ms]``; the timestamp is the
        recorded microseconds divided by 1000, retained in float64 so a
        float32 conversion cannot shift temporal bins or window boundaries.
    """
    from sc_neurocore.accel.event_recordings import decode_nmnist_recording

    return decode_nmnist_recording(path.read_bytes())


def load_shd(
    root: str | Path = "data/shd",
    train: bool = True,
    dt_ms: float = 1.0,
    T: int = 1000,
    synthetic: bool = False,
    n_samples: int = 100,
    seed: int = 42,
) -> tuple[list[np.ndarray[Any, Any]], np.ndarray[Any, Any]]:
    """Load Spiking Heidelberg Digits (SHD) dataset.

    Audio digits 0-9 in English and German, spike-encoded through an
    artificial cochlea model. 700 input channels, 20 classes.

    Cramer et al., "The Heidelberg Spiking Data Sets for the Systematic
    Evaluation of Spiking Neural Networks", IEEE TNNLS 2022.

    Parameters
    ----------
    root : str | Path, default='data/shd'
        Directory containing shd_train.h5 / shd_test.h5.
    train : bool, default=True
        Load training split if True, test split otherwise.
    dt_ms : float, default=1.0
        Width of one step in milliseconds.
    T : int, default=1000
        Largest number of steps of a raster; later spikes are dropped.
    synthetic : bool, default=False
        Generate synthetic data instead of reading files.
    n_samples : int, default=100
        Number of synthetic samples to generate.
    seed : int, default=42
        RNG seed for reproducible synthetic data.

    Returns
    -------
    tuple[list[np.ndarray[Any, Any]], np.ndarray[Any, Any]]
        One boolean raster (steps, channels) per recording and the class label
        of each.

    Raises
    ------
    FileNotFoundError
        The directory or the file of the split is missing.
    ValueError
        A recording cannot be placed in a raster: its times and units differ in number,
        a time is negative or not finite in steps of ``dt_ms``, or a unit is outside the
        700 channels. Or the labels are not integers that ``int64`` can hold.

    Notes
    -----
    A member of the file that should be a dataset and is something else is refused with
    ``ValueError``, which names the file and the member.
    """
    if synthetic:
        return _synthetic_shd(n_samples, T, dt_ms, seed)

    _check_root(root, "SHD", _SHD_URL)
    fname = "shd_train.h5" if train else "shd_test.h5"
    h5_path = Path(root) / fname
    if not h5_path.exists():
        raise FileNotFoundError(f"{h5_path.resolve()} not found. Download from {_SHD_URL}")
    import h5py

    from sc_neurocore._hdf5 import hdf5_dataset, hdf5_int64

    samples: list[np.ndarray[Any, Any]] = []
    with h5py.File(h5_path, "r") as f:
        spike_times = hdf5_dataset(f, "spikes/times")
        spike_units = hdf5_dataset(f, "spikes/units")
        labels = hdf5_int64(hdf5_dataset(f, "labels"), slice(None))
        for i in range(len(labels)):
            steps = np.asarray(spike_times[i], dtype=np.float64) * 1000.0 / dt_ms
            units = np.asarray(spike_units[i])
            fault = _recording_fault(steps, units)
            if fault is not None:
                raise ValueError(f"{h5_path}: recording {i} has {fault}")
            if len(steps) > 0:
                n_bins = min(int(np.ceil(steps.max())) + 1, T)
            else:
                n_bins = T
            train_arr = np.zeros((n_bins, _SHD_CHANNELS), dtype=bool)
            if len(steps) > 0:
                # A spike after the T-step window is dropped: merging it into the
                # last bin would invent a burst at the end of every long sample.
                # A step above the largest integer has no index, so compare first.
                inside = steps < n_bins
                train_arr[steps[inside].astype(int), units[inside].astype(int)] = True
            samples.append(train_arr)

    return samples, labels


def _recording_fault(steps: np.ndarray[Any, Any], units: np.ndarray[Any, Any]) -> str | None:
    """Return what keeps a recording of SHD out of a raster, or None."""
    if steps.shape != units.shape:
        return f"{steps.size} spike times for {units.size} units"
    if not (np.isfinite(steps) & (steps >= 0)).all():
        return "a spike time that is negative or not finite in steps of dt_ms"
    if not ((units >= 0) & (units < _SHD_CHANNELS)).all():
        return f"a unit outside 0 to {_SHD_CHANNELS - 1}"
    return None


def _synthetic_shd(
    n_samples: int,
    T: int,
    dt_ms: float,
    seed: int,
) -> tuple[list[np.ndarray[Any, Any]], np.ndarray[Any, Any]]:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 20, size=n_samples)
    templates = rng.uniform(0.0, 0.1, size=(20, _SHD_CHANNELS))
    samples: list[np.ndarray[Any, Any]] = []
    for i in range(n_samples):
        spike_train = poisson_encode(
            templates[labels[i]],
            T,
            dt_ms=dt_ms,
            seed=seed + i + 1,
        )
        samples.append(spike_train)
    return samples, labels


def load_dvs_cifar10(
    root: str | Path = "data/dvs_cifar10",
    train: bool = True,
    dt_ms: float = 1.0,
    T: int = 300,
    synthetic: bool = False,
    n_samples: int = 100,
    seed: int = 42,
) -> tuple[list[np.ndarray[Any, Any]], np.ndarray[Any, Any]]:
    """Load DVS-CIFAR10 event-camera dataset.

    CIFAR-10 images displayed on a monitor and recorded by a DVS camera
    at 128x128 resolution. 10 classes.

    Li et al., "CIFAR10-DVS: An Event-Stream Dataset for Object
    Classification", Front. Neurosci. 2017.

    Parameters
    ----------
    root : str | Path, default='data/dvs_cifar10'
        Directory containing the extracted dataset.
    train : bool, default=True
        Load training split if True, test split otherwise.
    dt_ms : float, default=1.0
        Width of one step of the synthetic data in milliseconds.
    T : int, default=300
        Number of steps of the synthetic data.
    synthetic : bool, default=False
        Generate synthetic data instead of reading files.
    n_samples : int, default=100
        Number of synthetic samples to generate.
    seed : int, default=42
        RNG seed for reproducible synthetic data.

    Returns
    -------
    tuple[list[np.ndarray[Any, Any]], np.ndarray[Any, Any]]
        One event array per recording and the class label of each. Real
        recordings use float64 columns [x, y, polarity, timestamp_ms] to avoid
        float32 timestamp rounding before temporal binning.

    Raises
    ------
    FileNotFoundError
        The directory or the one of the split is missing, or the split holds no
        ``.npy`` recording.
    """
    if synthetic:
        return _synthetic_event_dataset(
            n_samples,
            _DVS_CIFAR10_RES,
            10,
            T,
            dt_ms,
            seed,
        )
    _check_root(root, "DVS-CIFAR10", _DVS_CIFAR10_URL)
    split_dir = Path(root) / ("train" if train else "test")
    if not split_dir.exists():
        raise FileNotFoundError(
            f"Expected split directory {split_dir.resolve()}. Download from {_DVS_CIFAR10_URL}"
        )
    # User-converted .npy recordings are grouped by class.
    samples: list[np.ndarray[Any, Any]] = []
    label_list: list[int] = []
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        class_label = int(class_dir.name)
        for event_file in sorted(class_dir.glob("*.npy")):
            events = _parse_dvs_npy(event_file)
            samples.append(events)
            label_list.append(class_label)
    if not samples:
        raise FileNotFoundError(
            f"No .npy event files found in {split_dir.resolve()}. "
            f"Convert raw data to .npy arrays with columns [x, y, pol, ts_ms]."
        )
    return samples, np.array(label_list, dtype=np.int64)


def _parse_dvs_npy(path: Path) -> np.ndarray[Any, Any]:
    """Read a converted camera recording without narrowing its timestamps.

    Parameters
    ----------
    path : Path
        A NumPy file with columns ``x, y, polarity, timestamp_ms``.

    Returns
    -------
    np.ndarray[Any, Any]
        An ``(N, 4)`` float64 array retaining the recorded millisecond times.

    Notes
    -----
    An invalid NPY header, a datatype that is not real, incompatible columns, an
    oversized event result, truncation and additional file content are refused with
    ``ValueError``. A recording that cannot be read is an ``OSError``.
    """
    return read_dvs_recording(path)
