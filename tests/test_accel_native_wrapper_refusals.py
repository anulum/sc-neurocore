# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native kernel wrappers refuse what their kernels refuse

"""The Go and Mojo wrappers turn a kernel's refusal into an error, never a trace.

Each native kernel returns a negative count when its simulation contract is
broken — here by a non-finite drive — and the Python wrapper must raise rather
than hand back the untouched output buffer as if it were a run.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from sc_neurocore.accel import lapicque, quadratic_if, theta

NAN = math.nan


def _loaded(loader: Callable[[], bool], name: str) -> None:
    """Skip the test where the library of a lane is not built."""
    if not loader():
        pytest.skip(f"{name} backend is not built in this environment")


LAPICQUE = (0.0, 0.0, 0.0, 1.0, 20.0, 1.0, 1.0)
LAPICQUE_SOURCE = (1.1, 1.0, 1.0, False, False)


@pytest.mark.parametrize(
    ("language", "call"),
    [
        ("go", lambda: lapicque.simulate_go(*LAPICQUE, 3, NAN)),
        ("mojo", lambda: lapicque.simulate_mojo(*LAPICQUE, 3, NAN)),
        ("go", lambda: lapicque.simulate_go_complete(*LAPICQUE, *LAPICQUE_SOURCE, 3, NAN)),
        ("mojo", lambda: lapicque.simulate_mojo_complete(*LAPICQUE, *LAPICQUE_SOURCE, 3, NAN)),
    ],
    ids=["go", "mojo", "go-complete", "mojo-complete"],
)
def test_lapicque_wrappers_raise_on_a_kernel_refusal(
    language: str, call: Callable[[], object]
) -> None:
    """A drive that is no number is refused by both functions of a Lapicque library."""
    loader = lapicque.ensure_go_loaded if language == "go" else lapicque.ensure_mojo_loaded
    _loaded(loader, f"{language} Lapicque")
    with pytest.raises(
        FloatingPointError, match="Lapicque kernel rejected the simulation contract"
    ):
        call()


@pytest.mark.parametrize(
    ("module", "language", "label"),
    [
        (theta, "go", "Theta"),
        (theta, "mojo", "Theta"),
        (quadratic_if, "go", "Quadratic IF"),
        (quadratic_if, "mojo", "Quadratic IF"),
    ],
)
def test_single_trace_wrappers_raise_on_a_kernel_refusal(
    module: Any, language: str, label: str
) -> None:
    """A drive that is no number is refused by the trace function of a library."""
    loader = module.ensure_go_loaded if language == "go" else module.ensure_mojo_loaded
    _loaded(loader, f"{language} {label}")
    simulate = module.simulate_go if language == "go" else module.simulate_mojo
    arguments = (0.0, 0.1) if module is theta else (0.0, -1.0, 1.0, 0.1)
    with pytest.raises(
        FloatingPointError, match=f"{label} kernel rejected the simulation contract"
    ):
        simulate(*arguments, 3, NAN)
