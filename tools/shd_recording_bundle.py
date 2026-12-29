# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reader of the recording bundles for the SHD cosimulations
"""Read the ``.npz`` bundle of recordings that the SHD cosimulation commands take.

A bundle holds the spike counts of all recordings one after another in ``frames``, the number
of time steps of each recording in ``lengths`` and its class in ``labels``. The three arrays
have to fit together: a bundle that is cut short, or whose lengths leave time steps over,
would otherwise be simulated on other data than its author meant.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import numpy.typing as npt

from tools import shd_int_reference as ref

BUNDLE_ARRAYS = ("frames", "lengths", "labels")


def _read_arrays(path: Path) -> dict[str, npt.NDArray[np.generic]]:
    """Return the three arrays of the bundle, or refuse a file that does not hold them."""
    try:
        data = np.load(path)
        if not isinstance(data, np.lib.npyio.NpzFile):
            raise ValueError(f"{path.name} holds one array, not a bundle of recordings")
        with data:
            missing = [name for name in BUNDLE_ARRAYS if name not in data.files]
            if missing:
                raise ValueError(f"{path.name} has no array named {', '.join(missing)}")
            return {name: np.asarray(data[name]) for name in BUNDLE_ARRAYS}
    except (BadZipFile, EOFError, zlib.error) as error:
        raise ValueError(f"{path.name} is damaged: {error}") from error


def _check_arrays(arrays: dict[str, npt.NDArray[np.generic]]) -> None:
    """Refuse arrays of another kind or shape than a bundle has."""
    frames, lengths, labels = (arrays[name] for name in BUNDLE_ARRAYS)
    if frames.dtype.kind not in "iub" or frames.ndim != 2 or frames.shape[1] != ref.N_INPUT:
        raise ValueError(
            f"frames must be whole numbers of shape (time steps, {ref.N_INPUT}), "
            f"got {frames.dtype} {frames.shape}"
        )
    for name, values in (("lengths", lengths), ("labels", labels)):
        if values.dtype.kind not in "iu" or values.ndim != 1:
            raise ValueError(
                f"{name} must be a list of whole numbers, got {values.dtype} {values.shape}"
            )
    if lengths.size == 0:
        raise ValueError("the bundle holds no recording")
    if lengths.size != labels.size:
        raise ValueError(f"{lengths.size} lengths do not fit {labels.size} labels")


def load_recording_bundle(
    path: Path,
) -> tuple[list[npt.NDArray[np.int64]], npt.NDArray[np.int64]]:
    """Read every recording of a bundle and refuse a bundle whose arrays do not fit together.

    Parameters
    ----------
    path : Path
        ``.npz`` file with the arrays ``frames``, ``lengths`` and ``labels``.

    Returns
    -------
    tuple[list[npt.NDArray[np.int64]], npt.NDArray[np.int64]]
        The recordings, each of shape ``(time steps, 140)``, and the class of each. A label is
        only compared with the answer of the network, so its value is not checked here.

    Raises
    ------
    ValueError
        If the file is damaged; if an array is missing, has another kind or shape, or is empty;
        if a length is outside the 1 to 1024 time steps that the core accepts; or if the lengths
        do not add up to the time steps that ``frames`` holds.
    """
    arrays = _read_arrays(path)
    _check_arrays(arrays)
    lengths = [int(value) for value in arrays["lengths"].tolist()]
    for index, length in enumerate(lengths):
        if not 1 <= length <= ref.T_MAX:
            raise ValueError(f"recording {index} has length {length}, outside 1..{ref.T_MAX}")
    steps = arrays["frames"].shape[0]
    if sum(lengths) != steps:
        raise ValueError(f"the lengths add up to {sum(lengths)} time steps, frames holds {steps}")
    recordings = np.split(arrays["frames"].astype(np.int64), np.cumsum(lengths)[:-1])
    return recordings, arrays["labels"].astype(np.int64)
