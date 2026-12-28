# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Which of its two loops a network runs in

"""Run a network and tell from outside whether Python or the engine computed it."""

from __future__ import annotations

import contextlib
import io

from sc_neurocore.network import Network


def loop_of_a_run(
    network: Network, steps: int = 5, *, backend: str = "auto", spike_gating: bool = False
) -> str:
    """Run a network and return which loop did it.

    ``progress=True`` makes the Python loop print how far it is; the engine computes all steps in
    one call and prints nothing.

    Parameters
    ----------
    network : Network
        The network.
    steps : int, default=5
        Number of steps of 1 ms.
    backend : str, default="auto"
        Backend of the run.
    spike_gating : bool, default=False
        Whether the run asks for spike gating.

    Returns
    -------
    str
        ``"python"`` or ``"native"``.
    """
    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        network.run(
            steps * 0.001, dt=0.001, progress=True, backend=backend, spike_gating=spike_gating
        )
    return "python" if shown.getvalue() else "native"


__all__ = ["loop_of_a_run"]
