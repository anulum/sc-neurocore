# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — valid batches of the energy, working-memory and field models for their tests

"""Batches of the energy-based, working-memory and neural-field models, and how to run them."""

from __future__ import annotations

import ctypes
import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sc_neurocore.accel
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from tests.engine_requirement import require_engine
from tests.julia_requirement import require_julia
from tests.native_lane_requirement import require_native_lane

#: Every lane of these models.
LANES = ("python", "rust", "julia", "go", "mojo")


@dataclass(frozen=True)
class ModelBatch:
    """One valid batch of a model and the changes with which its lanes refuse it.

    Attributes
    ----------
    title : str
        How the refusals name the model.
    arguments : dict[str, Any]
        Arguments of the batch function by name, in the order of the Go and Mojo wrappers.
    rows : tuple[str, ...]
        Names of the arguments that have one entry for each step.
    refused : dict[str, Any]
        A changed argument that the model refuses.
    beyond : dict[str, Any]
        Changed arguments that the model accepts and with which a computed state leaves its range.
    statuses : tuple[str, str]
        What the Go and Mojo wrappers say to the two; ``{lane}`` stands for the language.
    """

    title: str
    arguments: dict[str, Any]
    rows: tuple[str, ...]
    refused: dict[str, Any]
    beyond: dict[str, Any]
    statuses: tuple[str, str]

    def of(self, steps: int) -> dict[str, Any]:
        """Return the arguments of a batch that repeats the first step.

        Parameters
        ----------
        steps : int
            Number of steps.

        Returns
        -------
        dict[str, Any]
            The arguments by name.
        """
        return self.arguments | {row: self.arguments[row][:1] * steps for row in self.rows}


BATCHES = {
    "energy_lif": ModelBatch(
        "EnergyLIF",
        {
            "v": -58.8,
            "epsilon": 0.35,
            "capacitance": 110.0,
            "g_leak": 8.5,
            "e_0": -63.0,
            "e_u": -58.0,
            "e_d": -42.0,
            "e_f": -61.5,
            "v_threshold": -58.9,
            "v_reset": -62.2,
            "alpha": 0.9,
            "epsilon_0": 0.55,
            "epsilon_c": 0.2,
            "delta": 0.012,
            "tau_e": 220.0,
            "dt": 0.05,
            "currents": [80.0, 0.0, 120.0, 20.0],
        },
        ("currents",),
        {"tau_e": 0.0},
        {"currents": [80.0, 1.0e308]},
        ("{lane} EnergyLIF batch failed with status 2",) * 2,
    ),
    "sc_normalized_energy_lif": ModelBatch(
        "SC normalized EnergyLIF",
        {
            "v": -66.0,
            "epsilon": 0.9,
            "v_rest": -69.0,
            "v_reset": -71.0,
            "v_threshold": -51.0,
            "tau_m": 9.0,
            "tau_e": 450.0,
            "alpha": 0.12,
            "epsilon_0": 1.1,
            "resistance": 1.2,
            "dt": 0.8,
            "currents": [150.0, 0.0, 50.0, 10.0],
        },
        ("currents",),
        {"tau_m": 0.0},
        {"currents": [30.0, 1.0e308]},
        ("{lane} SC normalized EnergyLIF batch failed with status 2",) * 2,
    ),
    "brunel_wang": ModelBatch(
        "Brunel-Wang",
        {
            "v": -52.0,
            "ref_remaining": 0.0,
            "v_rest": -69.0,
            "v_reset": -56.0,
            "v_threshold": -51.0,
            "tau_m": 19.0,
            "tau_ref": 0.15,
            "g_ampa_ext": 2.1,
            "g_ampa_rec": 0.11,
            "g_nmda": 0.33,
            "g_gaba": 1.3,
            "v_ampa": 1.0,
            "v_nmda": 2.0,
            "v_gaba": -72.0,
            "c_m": 0.6,
            "mg_conc": 1.1,
            "dt": 0.09,
            "i_ampa_ext": [200.0, 100.0, 300.0, 200.0, 100.0, 0.0],
            "s_ampa_rec": [300.0, 200.0, 100.0, 0.0, 200.0, 100.0],
            "s_nmda_rec": [100.0, 400.0, 200.0, 300.0, 0.0, 200.0],
            "s_gaba": [50.0, 0.0, 200.0, 100.0, 300.0, 400.0],
        },
        ("i_ampa_ext", "s_ampa_rec", "s_nmda_rec", "s_gaba"),
        {"tau_m": 0.0},
        {"v": -60.0, "i_ampa_ext": [200.0, 1.0e308, 0.0, 0.0, 0.0, 0.0]},
        (
            "brunel_wang_simulate_c rejected configuration",
            "brunel_wang_simulate_c rejected candidate",
        ),
    ),
    "compte_wm": ModelBatch(
        "Compte",
        {
            "v": -52.0,
            "s_ampa": 0.2,
            "s_nmda": 0.1,
            "x_nmda": 0.3,
            "s_gaba": 0.4,
            "ref_remaining": 0.0,
            "g_l": 0.026,
            "g_ampa": 0.0032,
            "g_nmda": 0.0004,
            "g_gaba": 0.0014,
            "e_l": -69.0,
            "e_exc": 1.0,
            "e_inh": -71.0,
            "c_m": 0.6,
            "mg": 1.1,
            "tau_ampa": 2.1,
            "tau_nmda": 95.0,
            "tau_x": 1.9,
            "tau_gaba": 9.0,
            "alpha_nmda": 0.6,
            "v_threshold": -51.0,
            "v_reset": -59.0,
            "tau_ref": 0.15,
            "dt": 0.1,
            "currents": [12.0, 1.0, 0.5, 2.0, 0.0, 1.0],
            "recurrent_events": [0, 1, 0, 0, 1, 1],
            "external_events": [1, 0, 1, 0, 0, 1],
            "inhibitory_events": [0, 0, 1, 1, 0, 1],
        },
        ("currents", "recurrent_events", "external_events", "inhibitory_events"),
        {"tau_x": 0.0},
        {"v": -60.0, "currents": [0.5, 1.0e6, 0.0, 0.0, 0.0, 0.0]},
        (
            "compte_wm_simulate_c rejected configuration",
            "compte_wm_simulate_c rejected candidate",
        ),
    ),
    "amari_field": ModelBatch(
        "Amari field",
        {
            "u_init": [-0.2, 0.1, 0.3, -0.1, 0.05],
            "tau": 9.0,
            "a_exc": 1.6,
            "a_width": 2.1,
            "b_inh": 0.8,
            "b_width": 0.9,
            "dx": 0.6,
            "dt": 0.4,
            "currents": [[0.1, -0.2, 0.3, 0.0, 0.2], [0.4, 0.1, -0.3, 0.2, -0.1]],
        },
        ("currents",),
        {"tau": 0.0},
        {"tau": 1.0e-3, "currents": [[1.0e308] * 5] * 2},
        (
            "{lane} Amari field batch failed with status 2",
            "{lane} Amari field batch failed with status 5",
        ),
    ),
}


def dispatcher_batch(model: str) -> Callable[..., dict[str, Any]]:
    """Return the public batch function of a model.

    Parameters
    ----------
    model : str
        One of the models in :data:`BATCHES`.

    Returns
    -------
    Callable[..., dict[str, Any]]
        The function; it takes the arguments by name and ``backend``.
    """
    dispatcher = importlib.import_module(f"sc_neurocore.accel.{model}")
    function: Callable[..., dict[str, Any]] = getattr(dispatcher, f"simulate_{model}")
    return function


def wrapper_batch(lane: str, model: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Run a batch on the wrapper of one lane, past the checks of the dispatcher.

    Parameters
    ----------
    lane : str
        ``"go"``, ``"mojo"`` or ``"julia"``.
    model : str
        One of the models in :data:`BATCHES`.
    arguments : dict[str, Any]
        Its arguments, in the order of :attr:`ModelBatch.arguments`.

    Returns
    -------
    dict[str, Any]
        What the wrapper returns.
    """
    where = "julia.neurons" if lane == "julia" else f"{lane}.{model}"
    wrapper = importlib.import_module(f"sc_neurocore.accel.{where}")
    function: Callable[..., dict[str, Any]] = getattr(wrapper, f"simulate_{model}")
    if lane == "julia" and "energy_lif" in model:  # these two take their parameters by name
        return function(**arguments)
    return function(*arguments.values())


def model_kernel(lane: str, model: str, addresses: int) -> Callable[..., int]:
    """Open the C function of a built library with the signature that its source declares.

    A test passes it what no wrapper lets through.

    Parameters
    ----------
    lane : str
        ``"go"`` or ``"mojo"``.
    model : str
        One of the models in :data:`BATCHES`.
    addresses : int
        Number of buffers that the function takes.

    Returns
    -------
    Callable[..., int]
        The function. It takes the count, the scalars and the addresses, and returns the status.
    """
    count = ctypes.c_int64 if lane == "mojo" else ctypes.c_int32
    scalars = sum(isinstance(value, float) for value in BATCHES[model].arguments.values())
    return open_native_kernel(
        Path(sc_neurocore.accel.__file__).parent / lane / model / f"lib{model}.so",
        f"{model}_simulate_c",
        [count, *[ctypes.c_double] * scalars, *[ctypes.c_void_p] * addresses],
        build="python tools/build_accel_backends.py",
        load=load_mojo_library if lane == "mojo" else ctypes.CDLL,
        restype=count,
    ).require()


def require_lane(model: str, lane: str) -> None:
    """Skip the test without the runtime or the library of a lane, unless the host must have it.

    Parameters
    ----------
    model : str
        One of the models in :data:`BATCHES`.
    lane : str
        One of :data:`LANES`.
    """
    if lane == "rust":
        require_engine()
    elif lane == "julia":
        require_julia()
    else:
        require_native_lane(
            importlib.import_module(f"sc_neurocore.accel.{model}"), lane, subject=model
        )


__all__ = [
    "BATCHES",
    "LANES",
    "ModelBatch",
    "dispatcher_batch",
    "model_kernel",
    "require_lane",
    "wrapper_batch",
]
