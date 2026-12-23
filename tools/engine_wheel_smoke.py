# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Short check of an installed engine wheel

"""Load the installed engine and let it compute, in the container that built its wheel.

A wheel can carry the right platform tag and still fail to load, for example because a symbol is
newer than the system's C library. cibuildwheel therefore runs this in the build container, which
has the oldest C library that the wheel promises to work with::

    python tools/engine_wheel_smoke.py

The engine must report the version of ``pyproject.toml``, and a fixed-point neuron must fire at the
steps that its equation gives. The full acceptance of the wheels runs in later jobs.
"""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
import sys
import tomllib

import sc_neurocore_engine

ROOT = Path(__file__).resolve().parents[1]
#: With a leak of 20/256 and an input of 64, the potential takes the values 64, 123, 177 and 227 and
#: passes the threshold of 256 in the fifth step. Two refractory steps follow, so the period is seven.
EXPECTED_SPIKES = [4, 11, 18]


def spike_steps(leak: int, gain: int, current: int, steps: int) -> list[int]:
    """Return the steps at which the engine's fixed-point neuron fires under a constant current.

    Parameters
    ----------
    leak : int
        Leak factor in 1/256.
    gain : int
        Input gain in 1/256.
    current : int
        Input current in 1/256.
    steps : int
        Number of steps.

    Returns
    -------
    list[int]
        The steps with a spike, counted from zero.
    """
    neuron = sc_neurocore_engine.FixedPointLif()
    return [step for step in range(steps) if neuron.step(leak, gain, current)[0]]


def problem(expected: str, spikes: list[int]) -> str | None:
    """Tell what is wrong with the installed engine.

    Parameters
    ----------
    expected : str
        The version it must have, as module and as distribution.
    spikes : list[int]
        The steps at which its neuron fired, from :func:`spike_steps`.

    Returns
    -------
    str | None
        The fault, or ``None`` for a good engine.
    """
    found = {sc_neurocore_engine.__version__, importlib.metadata.version("sc-neurocore-engine")}
    if found != {expected}:
        return f"{sorted(found)} is installed, not {expected}"
    if spikes != EXPECTED_SPIKES:
        return f"spikes at {spikes}, not at {EXPECTED_SPIKES}"
    return None


def main(root: Path = ROOT) -> int:
    """Check the installed engine and return the exit status.

    Parameters
    ----------
    root : Path, default=ROOT
        Checkout whose ``pyproject.toml`` names the version.

    Returns
    -------
    int
        0 when the engine has this version and computes, 1 otherwise.
    """
    expected = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    fault = problem(expected, spike_steps(leak=20, gain=256, current=64, steps=20))
    if fault is not None:
        print(f"engine-wheel-smoke: {fault}", file=sys.stderr)
        return 1
    print(f"engine-wheel-smoke: {expected} computes with {sc_neurocore_engine.simd_tier()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
