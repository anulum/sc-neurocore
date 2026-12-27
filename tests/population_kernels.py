# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — compiled kernels of the population models for tests

"""What the tests of the population-rate models share: valid arguments and the kernels as plain C functions."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import sc_neurocore.accel
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel

#: Scalar arguments of each batch function, in its own order.
PARAMETERS: dict[str, tuple[float, ...]] = {
    "wilson_cowan": (0.1, 0.05, 10.0, 6.0, 10.0, 1.0, 1.0, 2.0, 1.2, 2.8, 0.1),
    "jansen_rit": (*[0.0] * 6, 3.25, 22.0, 100.0, 50.0, 135.0, 2.5, 6.0, 0.56, 1e-4),
    "wong_wang": (0.1, 0.1, 0.0, 0.0, 0.1, 0.002, 0.641, 0.2609, 0.0497, 0.3255, 0.02, 1e-4),
    "ermentrout_kopell_pop": (0.13, -1.7, 1.3, 0.8, -4.2, 12.5, 0.004),
}

#: Input traces of four steps for each of them.
TRACES: dict[str, tuple[list[float], ...]] = {
    "wilson_cowan": ([3.0] * 4,),
    "jansen_rit": ([220.0] * 4,),
    "wong_wang": ([0.02] * 4, [0.01] * 4, [0.1] * 8),
    "ermentrout_kopell_pop": ([1.5] * 4,),
}

_ADDRESSES = {"wilson_cowan": 5, "jansen_rit": 14, "wong_wang": 13, "ermentrout_kopell_pop": 5}


def population_kernel(lane: str, model: str) -> Any:
    """Open the C function of a built library with the signature that its source declares.

    A test passes it what no wrapper lets through: a wrong count, an address of nothing, a refused parameter.

    Parameters
    ----------
    lane : str
        ``"go"`` or ``"mojo"``.
    model : str
        One of the models in :data:`PARAMETERS`.

    Returns
    -------
    Any
        The function. It takes the count, the scalars and the addresses, and returns the status.
    """
    folder = Path(sc_neurocore.accel.__file__).parent / lane / model
    wide = lane == "mojo" and model != "ermentrout_kopell_pop"
    count = ctypes.c_int64 if wide else ctypes.c_int32
    return open_native_kernel(
        folder / f"lib{model}.so",
        f"{model}_simulate_c",
        [
            count,
            *[ctypes.c_double] * len(PARAMETERS[model]),
            *[ctypes.c_void_p] * _ADDRESSES[model],
        ],
        build="python tools/build_accel_backends.py",
        load=load_mojo_library if lane == "mojo" else ctypes.CDLL,
        restype=count,
    ).require()


__all__ = ["PARAMETERS", "TRACES", "population_kernel"]
